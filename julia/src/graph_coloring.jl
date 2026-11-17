"""
Graph coloring (the `full` arm of the paper): data, the energy, its pseudolikelihood fit, the focused heat-bath search
and GRAM's metrics. (Port of `cram/cram_graph_coloring.py`, `cram/graph_coloring_data.py` and the `fit` / `test`
stages of `experiments/graph_coloring.py`; read the docstring of the Python module for the method.)

Dimension names: b graphs, n vertices, P = n (n - 1) / 2 vertex pairs p = (i < j) in row-major order (GRAM's token
order), c and d colors (1..3), t tokens (one per pair), r search chains.

Energy of a coloring y of a graph with edge indicators a (one per pair):
    E(y) = sum_i B[i, y_i] + sum_(p = (i, j)) K_p(a)[y_i, y_j],     K_p(a) = W0_p + sum_t a_t D_(p, t)
(a 3 x 3 table per pair; `full`: every pair reads every token). Nothing says that adjacent vertices must differ.

Storage. K of every graph is one row of a (b, 9P) matrix with the flat index q = ((p - 1) * 3 + c - 1) * 3 + d, so that
    K = W0' + a * Dm          (Dm is P x 9P, Dm[t, q] = D[p, t, c, d]),
and the gradient of the loss is `gD = a' * gK`, two dense matrix products (rocBLAS on the GPU).
"""

const GC_C = 3  # colors

"The settings of one fit. The defaults are the paper's n = 8 recipe (recipes/graph-coloring.json)."
Base.@kwdef struct GraphColoringFit
    updates::Int = 1024
    lr::Float32 = 10f0
    lam::Float32 = 1f-4
    momentum::Float32 = 0.5f0
end

"The settings of one search (the paper's: stop `terms`, 20 chains, cap 10,000; T = 2 at n = 8, 3 at n = 10)."
Base.@kwdef struct GraphColoringSearch
    samples::Int = 20
    temperature::Float64 = 2.0     # heat-bath temperature in units of hbar
    cap::Int = 10000               # moves per chain
    stop::Symbol = :terms          # :terms or :tau
    seed::Int = 0
end

# ------------------------------------------------------------------------------------------ data
"The vertex pairs i < j of n vertices in row-major order: vectors (I, J) and the matrix pidx[i, j] = p for i < j."
function gc_pairs(n::Int)
    I = Int32[]; J = Int32[]
    pidx = zeros(Int32, n, n)
    for i in 1:n-1, j in i+1:n
        push!(I, i); push!(J, j)
        pidx[i, j] = length(I)
    end
    return I, J, pidx
end

"Positions of the P off-diagonal tokens in GRAM's n (n + 1) / 2 upper-triangle sequence (1-based)."
function gc_offdiag_positions(n::Int)
    pos = Int[]
    k = 0
    for i in 1:n, j in i:n
        k += 1
        i < j && push!(pos, k)
    end
    return pos
end

"""
    load_graph_coloring(n, split; dir) -> (a, y)

GRAM's graph-coloring-n sets as written by `scripts/prepare_data.py multi-solution` (`dir` is `<data>/gram`).
`a` is (b, P) Float32 edge indicators, `y` is (b, n) Int32 colors 1..3. Tokens: inputs 1 no edge / 2 edge on the upper
triangle with its diagonal; labels hold the n colors 3, 4, 5, then padding.
"""
function load_graph_coloring(n::Int, split::AbstractString; dir::AbstractString)
    d = joinpath(dir, "graph-coloring-$n", split)
    L = n * (n + 1) ÷ 2
    x = as_cells_by_items(NPZ.npzread(joinpath(d, "all__inputs.npy")), L)
    lab = as_cells_by_items(NPZ.npzread(joinpath(d, "all__labels.npy")), L)
    tok = x[gc_offdiag_positions(n), :]
    all(t -> t == 1 || t == 2, tok) || error("off-diagonal tokens must be 1 (no edge) or 2 (edge)")
    col = Int32.(lab[1:n, :]) .- Int32(2)          # 3, 4, 5 -> 1, 2, 3
    all(c -> 1 <= c <= GC_C, col) || error("colors outside 3..5")
    return Float32.(permutedims(tok .== 2)), Int32.(permutedims(col))
end

"""
    validation_rows(a; frac=0.1, seed) -> (train_mask, held_rows)

A seeded fraction of the distinct training graphs held out. (Julia's generator draws a different set than the Python
code's; the paper's final fit uses all training rows and does not need it.)
"""
function validation_rows(a::AbstractMatrix; frac=0.1, seed=20261106)
    keys = [Tuple(a[r, :]) for r in 1:size(a, 1)]
    uniq = sort!(collect(Set(keys)))
    rng = Xoshiro(seed)
    held = Set(uniq[randperm(rng, length(uniq))[1:round(Int, frac * length(uniq))]])
    isheld = [k in held for k in keys]
    first = Dict{Any,Int}()
    for (r, k) in enumerate(keys)
        k in held && !haskey(first, k) && (first[k] = r)
    end
    return .!isheld, sort!(collect(values(first)))
end

# ------------------------------------------------------------------------------------------ kernels
# f[b, i, c] = B[i, c] + sum_(j != i) S[i, j][c, y_j], with S[i, j] = K_p for i < j and K_p' for i > j (p = pair (min, max)).
@kernel function gc_fields_kernel!(f, @Const(K), @Const(B), @Const(y), @Const(pidx), n)
    b, i = @index(Global, NTuple)
    for c in 1:GC_C
        acc = B[i, c]
        for j in 1:n
            j == i && continue
            yj = y[b, j]
            if i < j
                acc += K[b, ((pidx[i, j] - 1) * GC_C + (c - 1)) * GC_C + yj]
            else
                acc += K[b, ((pidx[j, i] - 1) * GC_C + (yj - 1)) * GC_C + c]
            end
        end
        f[b, i, c] = acc
    end
end

# r = (onehot(y) - softmax(-f)) / (b n)  (the derivative of the mean cross-entropy w.r.t. f); nll = -log softmax(-f)[y].
@kernel function gc_resid_kernel!(R, nll, @Const(f), @Const(y), inv)
    b, i = @index(Global, NTuple)
    yy = y[b, i]
    mn = typemax(Float32)
    for c in 1:GC_C
        mn = min(mn, f[b, i, c])
    end
    z = 0.0f0
    for c in 1:GC_C
        z += exp(-(f[b, i, c] - mn))
    end
    for c in 1:GC_C
        p = exp(-(f[b, i, c] - mn)) / z
        R[b, i, c] = (ifelse(c == yy, 1.0f0, 0.0f0) - p) * inv
    end
    nll[b, i] = f[b, i, yy] - mn + log(z)
end

# gK[b, (p, c, d)] = r[b, i, c] [d == y_j] + r[b, j, d] [c == y_i] for the pair p = (i, j).
@kernel function gc_gradk_kernel!(gK, @Const(R), @Const(y), @Const(I), @Const(J))
    b, p = @index(Global, NTuple)
    i = I[p]; j = J[p]
    for c in 1:GC_C, d in 1:GC_C
        gK[b, ((p - 1) * GC_C + (c - 1)) * GC_C + d] =
            R[b, i, c] * ifelse(d == y[b, j], 1.0f0, 0.0f0) + R[b, j, d] * ifelse(c == y[b, i], 1.0f0, 0.0f0)
    end
end

"""
    gc_loss_grad(backend, W0, Dm, B, a, y, n) -> (loss, gW0, gDm, gB)

The pseudolikelihood loss (mean over graphs and vertices of -log softmax_c(-f[i, c])[y_i]) and its hand-written
gradient. Arrays live on `backend`: `W0` (9P,), `Dm` (P, 9P), `B` (n, 3), `a` (b, P), `y` (b, n) Int32.
"""
function gc_loss_grad(backend, W0, Dm, B, a, y, n)
    b = size(a, 1); P = size(a, 2)
    I, J, pidx = gc_pairs(n)
    Id, Jd, pd = todevice(backend, I), todevice(backend, J), todevice(backend, pidx)
    K = a * Dm
    K .+= reshape(W0, 1, :)
    f = KA.allocate(backend, Float32, b, n, GC_C)
    gc_fields_kernel!(backend)(f, K, B, y, pd, n; ndrange=(b, n))
    R = KA.allocate(backend, Float32, b, n, GC_C)
    nll = KA.allocate(backend, Float32, b, n)
    gc_resid_kernel!(backend)(R, nll, f, y, 1.0f0 / (b * n); ndrange=(b, n))
    gK = KA.allocate(backend, Float32, b, P * GC_C * GC_C)
    gc_gradk_kernel!(backend)(gK, R, y, Id, Jd; ndrange=(b, P))
    gW0 = vec(sum(gK; dims=1))
    gD = transpose(a) * gK
    gB = reshape(sum(R; dims=1), n, GC_C)
    return Float64(sum(nll)) / (b * n), gW0, gD, gB
end

# ------------------------------------------------------------------------------------------ the fit and the model
"A fitted graph-coloring model (host arrays) with its inference statistics."
struct GraphColoringModel
    n::Int
    W0::Vector{Float32}          # 9P
    Dm::Matrix{Float32}          # P x 9P
    B::Matrix{Float32}           # n x 3
    tpair::Matrix{Float32}       # P x 2   (own-token state 0, 1)
    tvert::Vector{Float32}       # n
    theta::Float64
    tau::Float64
    ebar::Float64
    hbar::Float64
    final_pl::Float64
end

"K (b, 9P) Float64 of the graphs `a` (b, P) for a model: the pair tables of every graph."
gc_assemble(m::GraphColoringModel, a::AbstractMatrix) =
    Float64.(a) * Float64.(m.Dm) .+ reshape(Float64.(m.W0), 1, :)

"""
    fit_graph_coloring(cfg, a, y, n; backend=CPU(), theta=0.45, verbose=false) -> (model, info)

Full-batch SGD with momentum and the cosine rate lr_k = lr (1 + cos(pi k / updates)) / 2 on the pseudolikelihood loss,
the L1 term as the proximal soft threshold at lr_k lam after each update, from a zero start (the `full` arm). Then the
inference statistics of the training colorings: tau (highest energy), ebar (mean own field), hbar (mean positive entry
of K) and the term thresholds `tpair` / `tvert` (see `gc_term_thresholds`). `info` holds the seconds of the update loop
and the losses.
"""
function fit_graph_coloring(cfg::GraphColoringFit, a::AbstractMatrix, y::AbstractMatrix, n::Int;
                            backend=CPU(), theta=0.45, verbose=false)
    b, P = size(a)
    ad = todevice(backend, Float32.(a)); yd = todevice(backend, Int32.(y))
    W0 = KA.zeros(backend, Float32, P * GC_C^2)
    Dm = KA.zeros(backend, Float32, P, P * GC_C^2)
    B = KA.zeros(backend, Float32, n, GC_C)
    bW0, bDm, bB = zero(W0), zero(Dm), zero(B)
    losses = Float64[]
    KA.synchronize(backend)
    t0 = time()
    for k in 0:cfg.updates-1
        loss, gW0, gD, gB = gc_loss_grad(backend, W0, Dm, B, ad, yd, n)
        lr = cfg.lr * 0.5f0 * (1 + cos(Float32(pi) * k / cfg.updates))
        t = lr * cfg.lam
        @. bW0 = cfg.momentum * bW0 + gW0
        @. W0 = softthr(W0 - lr * bW0, t)
        @. bDm = cfg.momentum * bDm + gD
        @. Dm = softthr(Dm - lr * bDm, t)
        @. bB = cfg.momentum * bB + gB
        @. B = softthr(B - lr * bB, t)
        push!(losses, loss)
        verbose && k % 64 == 0 && println("update $(k + 1)/$(cfg.updates)  loss $loss")
    end
    KA.synchronize(backend)
    secs = time() - t0
    W0h, Dmh, Bh = Array(W0), Array(Dm), Array(B)
    final_pl = cfg.updates > 0 ? Float64(gc_loss_grad(backend, W0, Dm, B, ad, yd, n)[1]) : log(GC_C)
    model = gc_statistics(n, W0h, Dmh, Bh, Array(a), Array(y), theta, final_pl)
    return model, (; loop_s=secs, loss=losses)
end

"""
    gc_term_thresholds(K, B, a, y, n; shared=false) -> (tpair, tvert)

The term test's thresholds from the training colorings: for each pair p and own-token state s (no edge, edge) the highest
K_p[y_i, y_j] on a training coloring whose graph has a_p = s; for each vertex the highest B[i, y_i]. A state that never
occurs for a pair takes the highest value of that state over all pairs.
"""
function gc_term_thresholds(K::AbstractMatrix, B::AbstractMatrix, a::AbstractMatrix, y::AbstractMatrix, n::Int)
    b, P = size(a)
    I, J, _ = gc_pairs(n)
    held = Matrix{Float64}(undef, b, P)
    for r in 1:b, p in 1:P
        held[r, p] = K[r, ((p - 1) * GC_C + (y[r, I[p]] - 1)) * GC_C + y[r, J[p]]]
    end
    tp = Matrix{Float64}(undef, P, 2)
    for (s, state) in enumerate((0, 1))
        v = fill(-Inf, P)
        for r in 1:b, p in 1:P
            (a[r, p] > 0) == (state == 1) && (v[p] = max(v[p], held[r, p]))
        end
        top = maximum(v)
        tp[:, s] .= ifelse.(isinf.(v), top, v)
    end
    tv = [maximum(B[i, y[r, i]] for r in 1:b) for i in 1:n]
    return tp, tv
end

function gc_statistics(n, W0, Dm, B, a, y, theta, final_pl)
    b, P = size(a)
    I, J, pidx = gc_pairs(n)
    K = Float32.(a) * Dm
    K .+= reshape(W0, 1, :)
    f = Array{Float32}(undef, b, n, GC_C)
    gc_fields_kernel!(CPU())(f, K, B, Int32.(y), pidx, n; ndrange=(b, n))
    own = [f[r, i, y[r, i]] for r in 1:b, i in 1:n]
    E = [0.5 * sum(own[r, i] + B[i, y[r, i]] for i in 1:n) for r in 1:b]
    pos = filter(>(0), vec(K))
    tpair, tvert = gc_term_thresholds(K, B, a, y, n)
    return GraphColoringModel(n, W0, Dm, B, Float32.(tpair), Float32.(tvert), theta, maximum(E), sum(own) / length(own),
                              isempty(pos) ? NaN : sum(pos) / length(pos), final_pl)
end

# ------------------------------------------------------------------------------------------ operation counts
"Pair-table assembly per graph (dense, multiply-add as 2): the `full` arm."
gc_assembly_flop(n) = (P = n * (n - 1) ÷ 2; 2 * P * P * 9 + P * 9)
"flop of one move: focus offsets (n), heat-bath logits (6 per color), field update 2 (n - 1) C, energy update 2."
gc_move_flop(n) = n + 6 * GC_C + 2 * (n - 1) * GC_C + 2
"flop of the start of one chain: initial fields (n (n - 1) C + n C additions) and energy (2 n)."
gc_init_flop(n) = n * (n - 1) * GC_C + n * GC_C + 2 * n

# ------------------------------------------------------------------------------------------ the search
# One work-item per chain. Scratch: y (r, n), fields g (r, n, 3), best coloring (r, n). Float64 throughout (the Python
# search is NumPy float64 on the Float32 parameters).
@inline function gc_pairterm(K, gi, i, j, c, d, pidx)   # S[i, j][c, d]
    if i < j
        return K[gi, ((pidx[i, j] - 1) * GC_C + (c - 1)) * GC_C + d]
    else
        return K[gi, ((pidx[j, i] - 1) * GC_C + (d - 1)) * GC_C + c]
    end
end

@kernel function gc_search_kernel!(y, g, best, out_e, out_stop, out_moves, @Const(K), @Const(B), @Const(a), @Const(tpair),
                                   @Const(tvert), @Const(I), @Const(J), @Const(pidx), n, P, samples, T, focus_at, tau,
                                   use_terms, cap, seed)
    r = @index(Global)
    gi = (r - 1) ÷ samples + 1
    for i in 1:n
        y[r, i] = Int32(min(floor(Int, urand(seed, r, 0, i) * GC_C) + 1, GC_C))
    end
    # initial fields and energy
    E = 0.0
    for i in 1:n, c in 1:GC_C
        acc = Float64(B[i, c])
        for j in 1:n
            j == i && continue
            acc += gc_pairterm(K, gi, i, j, c, y[r, j], pidx)
        end
        g[r, i, c] = acc
    end
    for i in 1:n
        E += 0.5 * (g[r, i, y[r, i]] + B[i, y[r, i]])
        best[r, i] = y[r, i]
    end
    bestE = E
    stopped = false
    moves = 0
    # the stopping test
    for m in 0:cap
        ok = false
        if use_terms
            ok = true
            for p in 1:P
                pt = K[gi, ((p - 1) * GC_C + (y[r, I[p]] - 1)) * GC_C + y[r, J[p]]]
                st = a[gi, p] > 0 ? 2 : 1
                pt <= tpair[p, st] + 1e-6 || (ok = false; break)
            end
            if ok
                for i in 1:n
                    B[i, y[r, i]] <= tvert[i] + 1e-6 || (ok = false; break)
                end
            end
        else
            ok = E <= tau + 1e-3
        end
        if ok
            stopped = true
            break
        end
        m == cap && break
        # one move: a vertex among those whose own-color field exceeds ebar + theta hbar (all when none)
        cnt = 0
        for i in 1:n
            g[r, i, y[r, i]] > focus_at && (cnt += 1)
        end
        pool_all = cnt == 0
        total = pool_all ? n : cnt
        k = min(floor(Int, urand(seed, r, m + 1, 0) * total) + 1, total)
        v = 1
        seen = 0
        for i in 1:n
            if pool_all || g[r, i, y[r, i]] > focus_at
                seen += 1
                if seen == k
                    v = i
                    break
                end
            end
        end
        old = Int(y[r, v])
        bestc = 1
        bests = -Inf
        for c in 1:GC_C
            u = Float64(urand(seed, r, m + 1, c))
            s = -g[r, v, c] / T - log(-log(u))
            if s > bests
                bests = s
                bestc = c
            end
        end
        new = bestc
        E += g[r, v, new] - g[r, v, old]
        for i in 1:n
            i == v && continue
            for c in 1:GC_C
                g[r, i, c] += gc_pairterm(K, gi, i, v, c, new, pidx) - gc_pairterm(K, gi, i, v, c, old, pidx)
            end
        end
        y[r, v] = Int32(new)
        moves += 1
        if E < bestE
            bestE = E
            for i in 1:n
                best[r, i] = y[r, i]
            end
        end
    end
    if !stopped
        for i in 1:n
            y[r, i] = best[r, i]
        end
        E = bestE
    end
    out_e[r] = E
    out_stop[r] = stopped
    out_moves[r] = moves
end

"""
    solve_graph_coloring(model, cfg, a; backend=CPU()) -> NamedTuple

`cfg.samples` independent chains per graph (`a` (b, P) edge indicators). A chain starts from a random coloring and stops
at its first coloring that passes the stopping test: `:terms` (every pair term and every vertex cost at most its fitted
threshold) or `:tau` (E <= tau + 1e-3). A move picks a vertex uniformly among those whose own-color field exceeds
ebar + theta hbar (among all when there is none) and draws its color from softmax(-field / T), T = temperature hbar.
A chain that reaches `cap` moves returns its lowest-energy coloring. Returns `boards` (b, samples, n), `energy`,
`stopped`, `moves` (b, samples), `chain_flop` and `assembly_flop`.
"""
function solve_graph_coloring(model::GraphColoringModel, cfg::GraphColoringSearch, a::AbstractMatrix; backend=CPU())
    n = model.n
    b, P = size(a)
    R = b * cfg.samples
    I, J, pidx = gc_pairs(n)
    Kd = todevice(backend, gc_assemble(model, a))
    Bd = todevice(backend, Float64.(model.B))
    ad = todevice(backend, Float32.(a))
    tp = todevice(backend, Float64.(model.tpair)); tv = todevice(backend, Float64.(model.tvert))
    Id, Jd, pd = todevice(backend, I), todevice(backend, J), todevice(backend, pidx)
    y = KA.zeros(backend, Int32, R, n)
    g = KA.zeros(backend, Float64, R, n, GC_C)
    best = KA.zeros(backend, Int32, R, n)
    oe = KA.zeros(backend, Float64, R); os = KA.zeros(backend, Bool, R); om = KA.zeros(backend, Int, R)
    T = cfg.temperature * model.hbar
    focus_at = model.ebar + model.theta * model.hbar
    gc_search_kernel!(backend)(y, g, best, oe, os, om, Kd, Bd, ad, tp, tv, Id, Jd, pd, n, P, cfg.samples, T, focus_at,
                               model.tau, cfg.stop == :terms, cfg.cap, UInt64(cfg.seed); ndrange=R)
    KA.synchronize(backend)
    moves = reshape(Array(om), cfg.samples, b)
    boards = permutedims(reshape(Array(y), cfg.samples, b, n), (2, 1, 3))
    chain_flop = gc_init_flop(n) .+ permutedims(moves) .* gc_move_flop(n)
    return (; boards=Int.(boards), energy=permutedims(reshape(Array(oe), cfg.samples, b)),
            stopped=permutedims(reshape(Array(os), cfg.samples, b)), moves=permutedims(moves),
            chain_flop=Float64.(chain_flop), assembly_flop=Float64(gc_assembly_flop(n)))
end

# ------------------------------------------------------------------------------------------ the rule checker and GRAM's metrics
"Adjacency matrices (n, n, b) Bool from edge indicators a (b, P)."
function gc_adjacency(a::AbstractMatrix, n::Int)
    I, J, _ = gc_pairs(n)
    A = falses(n, n, size(a, 1))
    for r in 1:size(a, 1), p in eachindex(I)
        if a[r, p] > 0
            A[I[p], J[p], r] = true
            A[J[p], I[p], r] = true
        end
    end
    return A
end

"Edges whose two vertices share a color: `board` (n,) colors, adjacency A (n, n)."
function gc_conflicts(A::AbstractMatrix, board)
    n = length(board)
    c = 0
    for i in 1:n-1, j in i+1:n
        A[i, j] && board[i] == board[j] && (c += 1)
    end
    return c
end

"Relabel colors by first appearance (GRAM's normalize_coloring)."
function gc_canonical(board)
    m = Dict{Int,Int}()
    return [get!(m, Int(v), length(m) + 1) for v in board]
end
gc_is_canonical(board) = gc_canonical(board) == collect(Int, board)

"Every canonical coloring of n vertices (3 colors): the candidate set of `gc_proper_canonical_set`."
function gc_canonical_colorings(n::Int)
    out = Vector{Vector{Int}}()
    cur = zeros(Int, n)
    function rec(k, used)
        if k > n
            push!(out, copy(cur))
            return
        end
        for c in 1:min(used + 1, GC_C)
            cur[k] = c
            rec(k + 1, max(used, c))
        end
    end
    rec(1, 0)
    return out
end

"The set of proper canonical colorings of the graph with adjacency A (GRAM's generate_all_valid_colorings)."
function gc_proper_canonical_set(A::AbstractMatrix, candidates)
    return Set(filter(c -> gc_conflicts(A, c) == 0, candidates))
end

"""
    score_graph_coloring(a, res; ks=(1, 20)) -> Dict

GRAM's Table-1 metrics on the chains of `solve_graph_coloring`, as `score` in cram/cram_graph_coloring.py: proper_1,
proper_canonical_1, conflicts_1, wrong_stops_1, budget_failures_1, flop_1, and per k in `ks`: coverage_k (distinct proper
canonical colorings found by the first k chains over all that exist), coverage_canonicalized_k, conflicts_majority_k
(the majority output: most frequent board, ties to the lower mean energy), proper_any_k, flop_k; and wrong_stops_all,
budget_failures_all, moves_mean, moves_max.
"""
function score_graph_coloring(a::AbstractMatrix, res; ks=(1, 20))
    b, ns, n = size(res.boards)
    A = gc_adjacency(a, n)
    candidates = gc_canonical_colorings(n)
    sets = [gc_proper_canonical_set(view(A, :, :, g), candidates) for g in 1:b]
    total = sum(length, sets)
    conf = [gc_conflicts(view(A, :, :, g), view(res.boards, g, s, :)) for g in 1:b, s in 1:ns]
    proper = conf .== 0
    canon = [gc_is_canonical(view(res.boards, g, s, :)) for g in 1:b, s in 1:ns]
    out = Dict{String,Any}("graphs" => b, "samples" => ns, "solutions_total" => total,
        "proper_1" => mean(proper[:, 1]), "proper_canonical_1" => mean(proper[:, 1] .& canon[:, 1]),
        "conflicts_1" => sum(conf[:, 1]), "wrong_stops_1" => count(res.stopped[:, 1] .& .!proper[:, 1]),
        "budget_failures_1" => count(.!res.stopped[:, 1]),
        "flop_1" => res.assembly_flop + mean(res.chain_flop[:, 1]))
    for k in ks
        k > ns && continue
        found = found_c = maj_conf = 0
        for g in 1:b
            bs = [collect(Int, res.boards[g, s, :]) for s in 1:k]
            found += length(Set(bs[s] for s in 1:k if proper[g, s] && canon[g, s]))
            found_c += length(Set(gc_canonical(bs[s]) for s in 1:k if proper[g, s]))
            stats = Dict{Vector{Int},Tuple{Int,Float64,Int}}()
            for s in 1:k
                cnt, tot, first = get(stats, bs[s], (0, 0.0, s))
                stats[bs[s]] = (cnt + 1, tot + res.energy[g, s], first)
            end
            # frequency, then lower mean energy, then the earliest sample
            best = nothing
            for (_, (cnt, tot, first)) in stats
                key = (cnt, -tot / cnt, -first)
                (best === nothing || key > best[1]) && (best = (key, first))
            end
            maj_conf += conf[g, best[2]]
        end
        out["coverage_$k"] = found / total
        out["coverage_canonicalized_$k"] = found_c / total
        out["conflicts_majority_$k"] = maj_conf
        out["proper_any_$k"] = mean(any(proper[:, 1:k]; dims=2))
        out["flop_$k"] = res.assembly_flop + mean(sum(res.chain_flop[:, 1:k]; dims=2))
    end
    out["wrong_stops_all"] = count(res.stopped .& .!proper)
    out["budget_failures_all"] = count(.!res.stopped)
    out["moves_mean"] = mean(res.moves)
    out["moves_max"] = maximum(res.moves)
    return out
end

# ------------------------------------------------------------------------------------------ model files
"""
    graph_coloring_model(n, W0, D, B, tpair, tvert; theta, tau, ebar, hbar, final_pl) -> GraphColoringModel

Build a model from the arrays of the Python checkpoints (`checkpoints/graph-coloring-*/model/model.npz`): W0 (P, 3, 3),
D (P, P, 3, 3) = D[p, t, c, d], B (n, 3), tpair (P, 2), tvert (n,), in numpy's index order. NPZ.jl returns such an array
with its dimensions reversed; both orders are accepted.
"""
function graph_coloring_model(n::Int, W0, D, B, tpair, tvert; theta, tau, ebar, hbar, final_pl=NaN)
    P = n * (n - 1) ÷ 2
    size(W0) == (3, 3, P) && (W0 = permutedims(W0, (3, 2, 1)))
    size(D) == (3, 3, P, P) && (D = permutedims(D, (4, 3, 2, 1)))
    size(B) == (GC_C, n) && (B = permutedims(B))
    size(tpair) == (2, P) && (tpair = permutedims(tpair))
    size(W0) == (P, 3, 3) && size(D) == (P, P, 3, 3) || error("unexpected array sizes $(size(W0)) $(size(D))")
    w = Vector{Float32}(undef, 9P)
    dm = Matrix{Float32}(undef, P, 9P)
    for p in 1:P, c in 1:3, d in 1:3
        q = ((p - 1) * 3 + c - 1) * 3 + d
        w[q] = W0[p, c, d]
        for t in 1:P
            dm[t, q] = D[p, t, c, d]
        end
    end
    return GraphColoringModel(n, w, dm, Float32.(B), Float32.(tpair), Float32.(tvert), theta, tau, ebar, hbar, final_pl)
end

"The arrays of a model in the Python checkpoint layout (W0 (P, 3, 3), D (P, P, 3, 3), B, tpair, tvert)."
function export_graph_coloring(m::GraphColoringModel)
    P = m.n * (m.n - 1) ÷ 2
    W0 = zeros(Float32, P, 3, 3); D = zeros(Float32, P, P, 3, 3)
    for p in 1:P, c in 1:3, d in 1:3
        q = ((p - 1) * 3 + c - 1) * 3 + d
        W0[p, c, d] = m.W0[q]
        D[p, :, c, d] = m.Dm[:, q]
    end
    return Dict("W0" => W0, "D" => D, "B" => m.B, "tpair" => m.tpair, "tvert" => m.tvert)
end
