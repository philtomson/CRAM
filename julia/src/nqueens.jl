"""
N-Queens with the offset-shared Ising energy (the learned N-Queens row of the paper's Table 3): data, the fit, the focused
heat-bath search and GRAM's metrics. (Port of `experiments/nqueens_offset.py` arm `ising`, `cram/cram_nqueens.py` `ready`
/ `solve` and `cram/nqueens_data.py`; read the docstrings there for the method.)

Energy of a board x (x_i = 1 where cell i holds a queen), c = n^2 cells in row-major order:
    E(x) = sum_(i < j) J_d(i, j) x_i x_j + h sum_i x_i,
with one coupling J_d per OFFSET d = (dr, dc) between two cells (dr >= 0, dc > 0 when dr = 0: 2 n (n - 1) offsets) and
one unary cost h. Nothing says which offsets attack; no rows, columns, diagonals or queen count enter the fit or the
search (`nq_valid` and `nq_completions` know the rules, for scoring only). The paper's recipe: pseudolikelihood of the
free (non-given) cells at every training solution, zero start, 4,000 full-batch SGD steps (momentum 0.5, cosine rate,
lr 30), the step of J_d divided by its pair count over the mean pair count ("preconditioning"), no L1.

Storage. The couplings live in one symmetric c x c matrix `M` (M[i, j] = J_d(i, j), zero diagonal), so the fields of a set
of boards are one matrix product, f1 = h + Y M, and the gradient another, G = R' Y. The loss depends on a training row
only through its labeled solution and which cells are free, so the fit runs on the distinct solutions with weights (the
same objective, as in `cram_nqueens.fit`).

Dimension names: r rows, u distinct training solutions, b chains, c cells, d offsets, p unordered cell pairs.
"""

"The settings of one fit. The defaults are the paper's recipe (recipes/nqueens-offset-n10.json)."
Base.@kwdef struct NQueensFit
    updates::Int = 4000
    lr::Float32 = 30f0
    momentum::Float32 = 0.5f0
    precond::Bool = true
end

"The settings of one search (the paper's: stop `local`, T = 1, cap 20,000, 20 chains)."
Base.@kwdef struct NQueensSearch
    chains::Int = 20
    temperature::Float64 = 1.0     # in units of the model's `unit`
    cap::Int = 20000               # moves per chain
    stop::Symbol = :local          # :local or :energy
    margin::Float64 = 1e-3
    seed::Int = 0
    block::Int = 1 << 16           # chains per kernel launch
end

# ------------------------------------------------------------------------------------------ data
"""
    load_nqueens(n, split; dir) -> (given, label, num_solutions)

GRAM's N-Queens sets as written by `scripts/prepare_data.py multi-solution` (`dir` is `<data>/gram`). `given` and
`label` are (c, r) Bool matrices (a column is one row of the data set: the given queens and the row's solution).
"""
function load_nqueens(n::Int, split::AbstractString; dir::AbstractString)
    d = joinpath(dir, "nqueens-$n", split)
    c = n * n
    x = as_cells_by_items(NPZ.npzread(joinpath(d, "all__inputs.npy")), c)
    y = as_cells_by_items(NPZ.npzread(joinpath(d, "all__labels.npy")), c)
    all(t -> t == 1 || t == 2, x) && all(t -> t == 1 || t == 2, y) || error("unexpected GRAM N-Queens encoding (1 empty, 2 queen)")
    ns = vec(NPZ.npzread(joinpath(d, "all__num_solutions.npy")))
    return Matrix{Bool}(x .== 2), Matrix{Bool}(y .== 2), Int.(ns)
end

# ------------------------------------------------------------------------------------------ offsets
"""
    nq_offsets(n) -> (offsets, off, ptr, pa, pb)

`offsets` (d, 2): the (dr, dc) of every offset in ascending order of dr (2n - 1) + dc + n - 1. `off` (c, c) Int32: the
offset index of the cell pair (i, j) (symmetric, 0 on the diagonal). `ptr`, `pa`, `pb`: the pairs i < j grouped by offset
(the pairs of offset d are k = ptr[d]:ptr[d+1]-1).
"""
function nq_offsets(n::Int)
    c = n * n
    code(i, j) = (r1 = (i - 1) ÷ n; c1 = (i - 1) % n; r2 = (j - 1) ÷ n; c2 = (j - 1) % n; (r2 - r1) * (2n - 1) + (c2 - c1) + n - 1)
    codes = sort!(unique([code(i, j) for i in 1:c-1 for j in i+1:c]))
    index = Dict(cd => k for (k, cd) in enumerate(codes))
    offsets = [(cd ÷ (2n - 1), cd % (2n - 1) - n + 1) for cd in codes]
    off = zeros(Int32, c, c)
    groups = [Tuple{Int,Int}[] for _ in codes]
    for i in 1:c-1, j in i+1:c
        k = index[code(i, j)]
        off[i, j] = off[j, i] = k
        push!(groups[k], (i, j))
    end
    ptr = Int32[1]
    pa = Int32[]; pb = Int32[]
    for g in groups
        for (i, j) in g
            push!(pa, i); push!(pb, j)
        end
        push!(ptr, length(pa) + 1)
    end
    return Matrix(reduce(hcat, [[o[1], o[2]] for o in offsets])'), off, ptr, pa, pb
end

# ------------------------------------------------------------------------------------------ kernels
@kernel function nq_build_kernel!(M, @Const(J), @Const(off))
    i, j = @index(Global, NTuple)
    k = off[i, j]
    M[i, j] = k == 0 ? 0.0f0 : J[k]
end

# z = h + Y M; the loss weights W (u, c) are the free-cell counts over their total; R = W (y - sigma), sigma = P(x_i = 1).
@kernel function nq_resid_kernel!(R, nll, @Const(Z), @Const(Y), @Const(Wt))
    u, i = @index(Global, NTuple)
    z = Z[u, i]
    y = Y[u, i]
    zz = (2.0f0 * y - 1.0f0) * z
    sigma = 1.0f0 / (1.0f0 + exp(z))
    R[u, i] = Wt[u, i] * (y - sigma)
    nll[u, i] = Wt[u, i] * (max(zz, 0.0f0) + log1p(exp(-abs(zz))))
end

# gJ[d] = sum over the pairs (i < j) of offset d of G[i, j]; G = R'Y + (R'Y)'.
@kernel function nq_gradj_kernel!(gJ, @Const(G), @Const(ptr), @Const(pa), @Const(pb))
    d = @index(Global)
    acc = 0.0f0
    for k in ptr[d]:ptr[d+1]-1
        acc += G[pa[k], pb[k]]
    end
    gJ[d] = acc
end

# ------------------------------------------------------------------------------------------ the fit
"A fitted N-Queens model: offset couplings `J`, unary cost `h`, the matrix `M`, and the stopping/temperature statistics."
struct NQueensModel
    n::Int
    offsets::Matrix{Int}
    J::Vector{Float32}
    h::Float32
    M::Matrix{Float32}
    tau::Float64          # highest energy of a training solution
    unit::Float64         # temperature unit: mean |field difference| over the cells of the training rows' solutions
    delta::Float64        # smallest local margin of a training cell
end

"M (c, c) from the offset couplings of a model (host)."
function nq_matrix(n::Int, J::AbstractVector)
    _, off, _, _, _ = nq_offsets(n)
    return Float32[off[i, j] == 0 ? 0f0 : J[off[i, j]] for i in axes(off, 1), j in axes(off, 2)]
end

"""
    fit_nqueens(cfg, given, label, n; backend=CPU(), verbose=false) -> (model, info)

The offset-shared Ising fit (see the module docstring) on rows given by `given` and `label` ((c, r) Bool). `info` holds
the seconds of the update loop and the loss per update.
"""
function fit_nqueens(cfg::NQueensFit, given::AbstractMatrix{Bool}, label::AbstractMatrix{Bool}, n::Int; backend=CPU(), verbose=false)
    c = n * n
    # distinct solutions and the number of rows (and free-cell counts) of each
    index = Dict{Vector{Bool},Int}()
    sols = Vector{Bool}[]
    rows_of = Int[]
    freecount = Vector{Vector{Float32}}()
    for r in 1:size(label, 2)
        key = label[:, r]
        u = get!(index, key) do
            push!(sols, key); push!(rows_of, 0); push!(freecount, zeros(Float32, c))
            length(sols)
        end
        rows_of[u] += 1
        freecount[u] .+= .!given[:, r]
    end
    u = length(sols)
    Yh = Float32.(reduce(hcat, sols)')                       # (u, c)
    Wh = reduce(hcat, freecount)'
    Wh = Float32.(Wh ./ sum(Wh))                              # free cells over all free cells
    offsets, off, ptr, pa, pb = nq_offsets(n)
    D = size(offsets, 1)
    cnt = Float32.(diff(ptr))
    pre = cfg.precond ? cnt ./ (sum(cnt) / D) : ones(Float32, D)
    Y, Wt = todevice(backend, Yh), todevice(backend, Wh)
    offd, ptrd, pad, pbd = (todevice(backend, x) for x in (off, ptr, pa, pb))
    pred = todevice(backend, pre)
    J = KA.zeros(backend, Float32, D); h = KA.zeros(backend, Float32, 1)
    bJ, bh = zero(J), zero(h)
    M = KA.zeros(backend, Float32, c, c)
    R = KA.allocate(backend, Float32, u, c); nll = KA.allocate(backend, Float32, u, c)
    gJ = KA.allocate(backend, Float32, D)
    losses = Float64[]
    KA.synchronize(backend)
    t0 = time()
    for k in 0:cfg.updates-1
        nq_build_kernel!(backend)(M, J, offd; ndrange=(c, c))
        Z = Y * M
        Z .+= reshape(h, 1, 1)
        nq_resid_kernel!(backend)(R, nll, Z, Y, Wt; ndrange=(u, c))
        gM = transpose(R) * Y
        G = gM .+ transpose(gM)
        nq_gradj_kernel!(backend)(gJ, G, ptrd, pad, pbd; ndrange=D)
        gh = sum(R)
        lr = cfg.lr * 0.5f0 * (1 + cos(Float32(π) * k / cfg.updates))
        @. gJ = gJ / pred
        @. bJ = cfg.momentum * bJ + gJ
        @. J = J - lr * bJ
        @. bh = cfg.momentum * bh + gh
        @. h = h - lr * bh
        push!(losses, Float64(sum(nll)))
        verbose && k % 500 == 0 && println("update $(k + 1)/$(cfg.updates)  loss $(losses[end])")
    end
    KA.synchronize(backend)
    secs = time() - t0
    Jh, hh = Array(J), Array(h)[1]
    model = nq_ready(n, offsets, Jh, hh, Yh, Float32.(rows_of))
    return model, (; loop_s=secs, loss=losses)
end

"""
The inference-ready model: tau (highest energy of a training solution), unit (mean |field difference| over the cells of
the training rows' solutions) and delta (smallest margin by which a training cell's field favors its own state).
`Y` holds the distinct solutions (u, c) and `rows_of` the number of training rows of each.
"""
function nq_ready(n, offsets, J, h, Y, rows_of)
    M = nq_matrix(n, J)
    g1 = Y * M .+ h                                          # field of "queen"; the field of "empty" is 0
    own = Y .* g1
    E = 0.5f0 .* sum(own; dims=2) .+ 0.5f0 * h .* sum(Y; dims=2)
    tau = Float64(maximum(E))
    unit = sum(vec(sum(abs.(g1); dims=2)) ./ size(Y, 2) .* rows_of) / sum(rows_of)
    # margin of cell i at its own state: x = 1: (field "empty" 0) - g1; x = 0: g1 - 0
    margin = ifelse.(Y .== 1, -g1, g1)
    delta = Float64(minimum(margin))
    return NQueensModel(n, offsets, J, h, M, tau, Float64(unit), delta)
end

# ------------------------------------------------------------------------------------------ operation counts
"flop per move: c focus differences, 2 x 6 for the two Gumbel logits, 2 x 2c field update, 2 energy update."
nq_move_flop(c) = 5c + 14
"flop of the start of a chain: initial fields 2c^2 (dense) and the energy 2c + 1."
nq_init_flop(c) = 2c * c + 2c + 1

# ------------------------------------------------------------------------------------------ the search
@kernel function nq_search_kernel!(x, g, bx, out_e, out_stop, out_moves, @Const(M), @Const(given), n_cells, chains, h, T,
                                   tau_t, delta_t, use_energy, cap, seed, rowoff)
    r = @index(Global)
    row = (r - 1) ÷ chains + 1 + rowoff
    c = n_cells
    # start: the board holding only the given queens
    for i in 1:c
        x[r, i] = given[i, row] ? 1 : 0
    end
    for i in 1:c
        acc = h
        for j in 1:c
            acc += M[i, j] * x[r, j]
        end
        g[r, i] = acc
    end
    e = 0.0f0
    for i in 1:c
        e += 0.5f0 * (x[r, i] == 1 ? g[r, i] : 0.0f0) + 0.5f0 * (x[r, i] == 1 ? h : 0.0f0)
        bx[r, i] = x[r, i]
    end
    best_e = e
    moves = 0
    stopped = false
    step = 0
    while true
        # the stopping test
        ok = true
        if use_energy
            ok = e <= tau_t
        else
            for i in 1:c
                given[i, row] && continue
                mi = x[r, i] == 1 ? -g[r, i] : g[r, i]
                mi >= delta_t || (ok = false; break)
            end
        end
        if ok
            stopped = true
            break
        end
        step == cap && break
        # a free cell whose flip lowers the energy (uniformly), or any free cell when there is none
        cnt = 0
        nfree = 0
        for i in 1:c
            given[i, row] && continue
            nfree += 1
            unhappy = x[r, i] == 1 ? g[r, i] > 0.0f0 : g[r, i] < 0.0f0
            unhappy && (cnt += 1)
        end
        pool_all = cnt == 0
        total = pool_all ? nfree : cnt
        k = min(floor(Int, urand(seed, r, step + 1, 0) * total) + 1, total)
        v = 1
        seen = 0
        for i in 1:c
            given[i, row] && continue
            unhappy = x[r, i] == 1 ? g[r, i] > 0.0f0 : g[r, i] < 0.0f0
            if pool_all || unhappy
                seen += 1
                if seen == k
                    v = i
                    break
                end
            end
        end
        l1 = g[r, v]
        g0 = -log(-log(urand(seed, r, step + 1, 1)))
        g1 = -log(-log(urand(seed, r, step + 1, 2)))
        new = (-l1 / T + g1) > (0.0f0 + g0) ? 1 : 0
        old = x[r, v]
        e += (new == 1 ? l1 : 0.0f0) - (old == 1 ? l1 : 0.0f0)
        dlt = Float32(new - old)
        if dlt != 0.0f0
            for i in 1:c
                g[r, i] += M[i, v] * dlt
            end
        end
        x[r, v] = new
        moves += 1
        step += 1
        if e < best_e
            best_e = e
            for i in 1:c
                bx[r, i] = x[r, i]
            end
        end
    end
    if !stopped
        for i in 1:c
            x[r, i] = bx[r, i]
        end
        e = best_e
    end
    out_e[r] = e
    out_stop[r] = stopped
    out_moves[r] = moves
end

"""
    solve_nqueens(model, cfg, given; backend=CPU()) -> NamedTuple

`cfg.chains` independent chains per row of `given` ((c, r) Bool). A chain starts from the board that holds only the given
queens (given cells never move). Each move picks a free cell uniformly among those whose flip lowers the energy (among
all free cells when there is none), then draws the cell's state from exp(-field / T), T = temperature * unit. Stopping
test: `:energy`, E <= tau + margin; `:local`, every free cell holds the state of the lower field by at least
delta - margin. A chain that reaches `cap` moves returns the lowest-energy board it visited. Returns `boards`
(c, chains, r) Bool, `stopped`, `energy`, `moves` (chains, r) and `flop` (chains, r) (see `nq_move_flop`).
"""
function solve_nqueens(model::NQueensModel, cfg::NQueensSearch, given::AbstractMatrix{Bool}; backend=CPU())
    c = model.n^2
    rows = size(given, 2)
    cfg.stop in (:energy, :local) || error("stop must be :energy or :local")
    Md = todevice(backend, model.M)
    gd = todevice(backend, given)
    T = Float32(cfg.temperature * model.unit)
    tau_t = Float32(model.tau + cfg.margin)
    delta_t = Float32(model.delta - cfg.margin)
    per = max(1, cfg.block ÷ cfg.chains)
    boards = Array{Bool}(undef, c, cfg.chains, rows)
    stopped = Array{Bool}(undef, cfg.chains, rows)
    energy = Array{Float32}(undef, cfg.chains, rows)
    moves = Array{Int}(undef, cfg.chains, rows)
    for lo in 0:per:rows-1
        nr = min(per, rows - lo)
        R = nr * cfg.chains
        x = KA.zeros(backend, Int8, R, c); bx = KA.zeros(backend, Int8, R, c)
        g = KA.zeros(backend, Float32, R, c)
        oe = KA.zeros(backend, Float32, R); os = KA.zeros(backend, Bool, R); om = KA.zeros(backend, Int, R)
        nq_search_kernel!(backend)(x, g, bx, oe, os, om, Md, gd, c, cfg.chains, model.h, T, tau_t, delta_t,
                                   cfg.stop == :energy, cfg.cap, UInt64(cfg.seed), lo; ndrange=R)
        KA.synchronize(backend)
        xh = Array(x)
        for k in 1:nr, ch in 1:cfg.chains
            boards[:, ch, lo + k] = xh[(k - 1) * cfg.chains + ch, :] .== 1
        end
        rr = lo+1:lo+nr
        stopped[:, rr] = reshape(Array(os), cfg.chains, nr)
        energy[:, rr] = reshape(Array(oe), cfg.chains, nr)
        moves[:, rr] = reshape(Array(om), cfg.chains, nr)
    end
    flop = Float64(nq_init_flop(c)) .+ Float64.(moves) .* nq_move_flop(c)
    return (; boards, stopped, energy, moves, flop)
end

# ------------------------------------------------------------------------------------------ the rule checker and GRAM's metrics
"GRAM's verify_nqueens on a board (c,) Bool: one queen per row and column, at most one per diagonal and anti-diagonal."
function nq_valid(board::AbstractVector{Bool}, n::Int)
    q = reshape(board, n, n)'                                # q[r, col], row-major cells
    all(sum(q; dims=2) .== 1) && all(sum(q; dims=1) .== 1) || return false
    d1 = zeros(Int, 2n - 1); d2 = zeros(Int, 2n - 1)
    for r in 1:n, col in 1:n
        if q[r, col]
            d1[r - col + n] += 1
            d2[r + col - 1] += 1
        end
    end
    return all(<=(1), d1) && all(<=(1), d2)
end

"Every valid board holding the given queens ((c,) Bool), in GRAM's find_all_solutions order (free rows ascending, columns ascending)."
function nq_completions(given::AbstractVector{Bool}, n::Int; limit=nothing)
    queens = [((i - 1) ÷ n + 1, (i - 1) % n + 1) for i in findall(given)]
    cols = Set(q[2] for q in queens); d1 = Set(q[1] - q[2] for q in queens); d2 = Set(q[1] + q[2] for q in queens)
    todo = [r for r in 1:n if r ∉ Set(q[1] for q in queens)]
    found = Vector{Vector{Bool}}()
    placed = Tuple{Int,Int}[]
    function back(k)
        limit !== nothing && length(found) >= limit && return
        if k > length(todo)
            b = zeros(Bool, n * n)
            for (r, col) in queens; b[(r - 1) * n + col] = true; end
            for (r, col) in placed; b[(r - 1) * n + col] = true; end
            push!(found, b)
            return
        end
        r = todo[k]
        for col in 1:n
            (col in cols || (r - col) in d1 || (r + col) in d2) && continue
            push!(cols, col); push!(d1, r - col); push!(d2, r + col); push!(placed, (r, col))
            back(k + 1)
            pop!(placed); delete!(cols, col); delete!(d1, r - col); delete!(d2, r + col)
        end
    end
    back(1)
    return found
end

"""
    score_nqueens(given, label, res, n; ks) -> Dict

The scoring of `score` in experiments/nqueens_free.py with GRAM's metrics (`gram_metrics`): acc_n1 (the first chain's
board is valid), first_stop_valid, label_match_n1, chains_stopped, wrong_stops, budget_failures, unstopped_valid,
flop_n1, flop_all_chains, moves_n1_mean, and with at least 20 chains acc_majority20 (the most frequent board of the
chains, ties to the lower mean energy, valid), pass20, cov20 (distinct valid completions among the first 20 of the row's
completions in GRAM's order, over their number), cov20_group_mean (cov20 averaged within groups of equal completion
count capped at 20, then over groups) and cov_all20 (over all completions).
"""
function score_nqueens(given::AbstractMatrix{Bool}, label::AbstractMatrix{Bool}, res, n::Int)
    c, chains, rows = size(res.boards)
    ok = [nq_valid(view(res.boards, :, k, r), n) for k in 1:chains, r in 1:rows]
    contains = [all(res.boards[:, k, r] .>= given[:, r]) for k in 1:chains, r in 1:rows]
    out = Dict{String,Any}("rows" => rows, "chains" => chains,
        "acc_n1" => mean(ok[1, :]),
        "first_stop_valid" => mean(res.stopped[1, :] .& ok[1, :] .& contains[1, :]),
        "label_match_n1" => mean([res.boards[:, 1, r] == label[:, r] for r in 1:rows]),
        "chains_stopped" => mean(res.stopped), "wrong_stops" => count(res.stopped .& .!ok),
        "budget_failures" => count(.!res.stopped), "unstopped_valid" => count(.!res.stopped .& ok),
        "flop_n1" => mean(res.flop[1, :]), "flop_all_chains" => mean(sum(res.flop; dims=1)),
        "moves_n1_mean" => mean(res.moves[1, :]))
    if chains >= 20
        maj = falses(rows); pass20 = falses(rows)
        cov20 = zeros(rows); covall = zeros(rows); nsol = zeros(Int, rows)
        cache = Dict{Vector{Bool},Tuple{Set{Vector{Bool}},Int}}()
        for r in 1:rows
            boards = [Vector{Bool}(res.boards[:, k, r]) for k in 1:chains]
            groups = Dict{Vector{Bool},Vector{Int}}()
            order = Vector{Vector{Bool}}()
            for (k, b) in enumerate(boards)
                haskey(groups, b) || (groups[b] = Int[]; push!(order, b))
                push!(groups[b], k)
            end
            top = nothing
            for b in order                                   # ties keep the earliest group, as Python's max
                js = groups[b]
                key = (length(js), mean(-res.energy[js, r]))
                (top === nothing || key > top[1]) && (top = (key, js[1]))
            end
            maj[r] = ok[top[2], r]
            pass20[r] = any(ok[1:20, r])
            gk = Vector{Bool}(given[:, r])
            if !haskey(cache, gk)
                every = nq_completions(gk, n)
                cache[gk] = (Set(every[1:min(20, length(every))]), length(every))
            end
            first20, total = cache[gk]
            found = Set(boards[k] for k in 1:chains if ok[k, r] && contains[k, r])
            cov20[r] = length(intersect(found, first20)) / length(first20)
            covall[r] = length(found) / total
            nsol[r] = total
        end
        groups = min.(nsol, 20)
        out["acc_majority20"] = mean(maj)
        out["pass20"] = mean(pass20)
        out["cov20"] = mean(cov20)
        out["cov20_group_mean"] = mean([mean(cov20[groups .== k]) for k in unique(groups)])
        out["cov_all20"] = mean(covall)
    end
    return out
end
