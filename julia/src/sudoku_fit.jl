"""
Sudoku-Extreme: data, the general pairwise energy, its pseudolikelihood fit and the inference-ready model.
(Port of `experiments/sudoku.py` `train`/`prepare` and `cram/cram_sudoku_general.py`; read that docstring for the
method.)

Dimension names: b boards, n = 81 cells, m = 81 cells, a and c digits (9), p = 3,240 unordered cell pairs.

Energy of a board y (one digit per cell):  E(y) = 1/2 sum_(i != j) S[i, j, y_i, y_j] + sum_i B[i, y_i],
S[j, i] = S[i, j]^T.  The parameters are one free 9 x 9 table W_p per unordered pair p = (i < j) and one cost B[i, a]
per cell and digit.

Storage. The fit keeps S as ONE symmetric 729 x 729 matrix `Sm` with the (digit, cell) index  r = (a - 1) * 81 + i:

    Sm[(a, i), (c, m)] = S[i, m, a, c]      (zero for i == m).

Then the local energies of every board are one matrix product, L = Y * Sm  (Y is the one-hot board, b x 729), and
the gradient of the pseudolikelihood loss is another, M = R' * Y. Symmetry makes the proximal momentum SGD act
entrywise on the full matrix with the same result as on the 3,240 W_p. `export_W` / `Sm_from_W` convert to and from the
(p, 9, 9) layout of the Python checkpoints (pairs in row-major order of i < j).
"""

const N = 81  # cells
const V = 9   # digits

"The settings of one fit. The defaults are the paper's recipe (`FullConfig` in experiments/sudoku.py)."
Base.@kwdef struct SudokuFit
    aug::Bool = true            # fresh digit relabeling of every puzzle at every update
    lam::Float32 = 3f-3 / 9     # L1 weight per entry, applied as a proximal soft threshold
    lr::Float32 = 540f0         # initial SGD learning rate (cosine decay to 0)
    momentum::Float32 = 0.5f0   # heavy-ball momentum
    updates::Int = 32           # full-batch updates
    seed::Int = 0               # seed of the relabeling draws
end

# ------------------------------------------------------------------------------------------ data
"""
    load_sudoku(path) -> (sol, free)

Read a split file of `scripts/prepare_data.py sudoku` (an `.npz` with `solutions` and `clue_mask`). `sol` is
`(81, q)` `Int32` digits 1-9 (row-major cells), `free` is `(81, q)` `Bool`, true where the cell is not a clue.
`rows` selects puzzles (default all).
"""
function load_sudoku(path::AbstractString; rows=:)
    d = NPZ.npzread(path)
    sol = as_cells_by_items(d["solutions"], N)
    clue = as_cells_by_items(d["clue_mask"], N)
    sol = Int32.(sol[:, rows])
    free = .!(clue[:, rows] .!= 0)
    return sol, free
end

# ------------------------------------------------------------------------------------------ layout conversions
"""
    export_W(Sm) -> Array{Float32,3} of size (3240, 9, 9)

W[p, a, c] = S[i, j, a, c] for the unordered pairs i < j in row-major order (torch.triu_indices order).
"""
function export_W(Sm::AbstractMatrix)
    S = Array(Sm)
    W = zeros(Float32, N * (N - 1) ÷ 2, V, V)
    p = 0
    for i in 1:N-1, j in i+1:N
        p += 1
        for c in 1:V, a in 1:V
            W[p, a, c] = S[(a - 1) * N + i, (c - 1) * N + j]
        end
    end
    return W
end

"The symmetric 729 x 729 matrix of a (3240, 9, 9) array `W` (inverse of `export_W`)."
function Sm_from_W(W::AbstractArray{<:Real,3})
    S = zeros(Float32, N * V, N * V)
    p = 0
    for i in 1:N-1, j in i+1:N
        p += 1
        for c in 1:V, a in 1:V
            S[(a - 1) * N + i, (c - 1) * N + j] = W[p, a, c]
            S[(c - 1) * N + j, (a - 1) * N + i] = W[p, a, c]
        end
    end
    return S
end

# ------------------------------------------------------------------------------------------ kernels
@kernel function onehot_kernel!(Y, @Const(sol))
    b, i = @index(Global, NTuple)
    d = sol[b, i]
    for a in 1:V
        Y[b, i, a] = ifelse(a == d, 1.0f0, 0.0f0)
    end
end

# R = free * (onehot(y) - softmax(-L)) / F, with L = (Y Sm) + B; nll[b, i] = -log softmax(-L)[y].
@kernel function resid_kernel!(R, nll, @Const(L), @Const(Bc), @Const(sol), @Const(free), invF)
    b, i = @index(Global, NTuple)
    y = sol[b, i]
    mn = typemax(Float32)
    for a in 1:V
        mn = min(mn, L[b, i, a] + Bc[i, a])
    end
    z = 0.0f0
    for a in 1:V
        z += exp(-(L[b, i, a] + Bc[i, a] - mn))
    end
    f = free[b, i] ? 1.0f0 : 0.0f0
    for a in 1:V
        la = L[b, i, a] + Bc[i, a]
        p = exp(-(la - mn)) / z
        R[b, i, a] = f * (ifelse(a == y, 1.0f0, 0.0f0) - p) * invF
    end
    ly = L[b, i, y] + Bc[i, y]
    nll[b, i] = f * (ly - mn + log(z))
end

# ------------------------------------------------------------------------------------------ the fit
"Soft threshold: shrink every entry toward 0 by `t`."
@inline softthr(x, t) = sign(x) * max(abs(x) - t, zero(x))

"""
    fit_sudoku(cfg, sol, free; backend=CPU(), verbose=false) -> (Sm, B, info)

Fit the energy on solved puzzles `sol` (81, q) digits 1-9 with free-cell masks `free` (81, q). W and B start at zero.
Each update: relabel the digits of every puzzle (`cfg.aug`), take the gradient of the pseudolikelihood loss over the
whole set, one SGD step with momentum and the cosine rate lr_k = lr * (1 + cos(pi k / updates)) / 2, then the proximal
L1 step (soft threshold at lr_k * lam). Returns the symmetric matrix `Sm` (729 x 729) and `B` (81 x 9) on the backend,
and `info` (seconds of the update loop, loss per update).

Pseudolikelihood loss = -mean over free cells i of log softmax_a(-(sum_m S[i, m, a, y_m] + B[i, a]))[y_i].
"""
function fit_sudoku(cfg::SudokuFit, sol::AbstractMatrix{<:Integer}, free::AbstractMatrix{Bool}; backend=CPU(), verbose=false)
    q = size(sol, 2)
    rng = Xoshiro(cfg.seed)
    sol_host = Int32.(permutedims(sol))
    soldev = todevice(backend, sol_host)                   # (b, n)
    freedev = todevice(backend, permutedims(free))
    invF = 1.0f0 / Float32(count(free))
    offdiag = todevice(backend, Float32[(r - 1) % N != (s - 1) % N for r in 1:N*V, s in 1:N*V])
    Sm = KA.zeros(backend, Float32, N * V, N * V)
    B = KA.zeros(backend, Float32, N, V)
    bufS = KA.zeros(backend, Float32, N * V, N * V)
    bufB = KA.zeros(backend, Float32, N, V)
    Y = KA.allocate(backend, Float32, q, N, V)
    R = KA.allocate(backend, Float32, q, N, V)
    nll = KA.allocate(backend, Float32, q, N)
    losses = Float64[]
    s_host = Array{Int32}(undef, q, N)
    KA.synchronize(backend)
    t0 = time()
    for k in 0:cfg.updates-1
        s = soldev
        if cfg.aug
            # a fresh permutation of 1..9 for each puzzle, applied to its digits: label a -> perm[a]
            perm = Array{Int32}(undef, q, V)
            for b in 1:q
                perm[b, :] = sortperm(rand(rng, V))
            end
            @inbounds for b in 1:q, i in 1:N
                s_host[b, i] = perm[b, sol_host[b, i]]
            end
            s = todevice(backend, s_host)
        end
        onehot_kernel!(backend)(Y, s; ndrange=(q, N))
        Y2 = reshape(Y, q, N * V)
        L = reshape(Y2 * Sm, q, N, V)                       # sum_m S[i, m, a, y_m]
        resid_kernel!(backend)(R, nll, L, B, s, freedev, invF; ndrange=(q, N))
        R2 = reshape(R, q, N * V)
        M = transpose(R2) * Y2                              # M[(a, i), (c, m)] = sum_b R[b, i, a] Y[b, m, c]
        gS = (M .+ transpose(M)) .* offdiag                 # dloss / dSm for the symmetric parametrization
        gB = reshape(sum(R; dims=1), N, V)
        lr = cfg.lr * 0.5f0 * (1 + cos(Float32(pi) * k / cfg.updates))
        t = lr * cfg.lam
        @. bufS = cfg.momentum * bufS + gS
        @. Sm = softthr(Sm - lr * bufS, t)
        @. bufB = cfg.momentum * bufB + gB
        @. B = softthr(B - lr * bufB, t)
        push!(losses, Float64(sum(nll)) * invF)
        verbose && println("update $(k + 1)/$(cfg.updates)  loss $(losses[end])")
    end
    KA.synchronize(backend)
    return Sm, B, (; loop_s=time() - t0, loss=losses)
end

# ------------------------------------------------------------------------------------------ inference-ready model
"""
    neighbour_blocks(Sm) -> (nbr, R, D)

nbr[k, i] (D x 81, Int32): the cells coupled to cell i (a pair is coupled when any entry of its 9 x 9 block is
nonzero), padded with i itself. R[a, c, k, i] = S[nbr[k, i], i, a, c], the block that moves the fields of the k-th
neighbour when cell i changes digit (zero on padded slots). D is the largest number of coupled cells.
"""
function neighbour_blocks(Sm::AbstractMatrix)
    S = Array(Sm)
    coupled = falses(N, N)
    for m in 1:N, i in 1:N
        i == m && continue
        blk = view(S, i:N:N*V, m:N:N*V)
        coupled[i, m] = any(!iszero, blk)
    end
    D = max(1, maximum(count(coupled[i, :]) for i in 1:N))
    nbr = repeat(Int32.(1:N)', D, 1)
    R = zeros(Float32, V, V, D, N)
    for i in 1:N
        js = findall(coupled[i, :])
        for (k, j) in enumerate(js)
            nbr[k, i] = j
            for c in 1:V, a in 1:V
                R[a, c, k, i] = S[(a - 1) * N + j, (c - 1) * N + i]
            end
        end
    end
    return nbr, R, D
end

"Local energies L[b, i, a] = sum_m S[i, m, a, y_m] + B[i, a] and the board energies E[b] for solutions `sol` (b, n)."
function local_energies(Sm, B, sol_bn, backend)
    q = size(sol_bn, 1)
    Sm, B = todevice(backend, Array(Sm)), todevice(backend, Array(B))   # accept host or device arrays
    Y = KA.allocate(backend, Float32, q, N, V)
    onehot_kernel!(backend)(Y, sol_bn; ndrange=(q, N))
    Y2 = reshape(Y, q, N * V)
    G = Y2 * Sm
    E = 0.5f0 .* vec(sum(Y2 .* G; dims=2)) .+ Y2 * vec(B)   # column (a - 1) * 81 + i of Y2 matches vec(B)[i, a]
    L = reshape(G, q, N, V) .+ reshape(B, 1, N, V)
    return L, E
end

"""
    prepare_sudoku(Sm, B, sol; backend=CPU(), W=export_W(Sm)) -> NamedTuple

The inference-ready model from the fitted matrix and the training solutions `sol` (81, q): `g` = 9 / |lambda_min(S)|,
the neighbour blocks `nbr`, `R` and `D`, `tau_train` (the highest energy of a training solution: the fitted stopping
threshold), `ebar` (the mean own-digit local energy of a training solution: the focus reference) and `hbar` (the mean
positive entry of W: the unit of the search temperatures).
"""
function prepare_sudoku(Sm, B, sol::AbstractMatrix{<:Integer}; backend=CPU(), W=export_W(Sm))
    lam = eigmin(Symmetric(Float64.(Array(Sm))))
    g = V / abs(lam)
    nbr, R, D = neighbour_blocks(Sm)
    sol_bn = todevice(backend, Int32.(permutedims(sol)))
    L, E = local_energies(Sm, B, sol_bn, backend)
    Lh, Eh, solh = Array(L), Array(E), Array(sol_bn)
    own = [Lh[b, i, solh[b, i]] for b in axes(solh, 1), i in 1:N]
    pos = filter(>(0), vec(W))
    return (; Sm, B, g, nbr, R, D, tau_train=Float64(maximum(Eh)), ebar=Float64(mean(own)),
            hbar=isempty(pos) ? 0.0 : Float64(mean(pos)))
end
