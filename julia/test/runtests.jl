using Test
using Random
using LinearAlgebra
using CRAM
using KernelAbstractions

# These tests run on the CPU backend only. They never load AMDGPU. Set CRAM_TEST_BACKEND=amdgpu to run them on the GPU.
const BACKEND = backend_from_name(get(ENV, "CRAM_TEST_BACKEND", "cpu"))

# ---------------------------------------------------------------- synthetic Sudoku data
"A random valid Sudoku solution (81,), digits 1-9: the base grid under band/stack/row/column/digit permutations."
function random_grid(rng)
    band = randperm(rng, 3); stack = randperm(rng, 3)
    rows = [3 * (band[b] - 1) + r for b in 1:3 for r in randperm(rng, 3)]
    cols = [3 * (stack[s] - 1) + c for s in 1:3 for c in randperm(rng, 3)]
    dig = randperm(rng, 9)
    g = zeros(Int32, 81)
    for (ri, r) in enumerate(rows), (ci, c) in enumerate(cols)
        g[(ri - 1) * 9 + ci] = dig[(3 * ((r - 1) % 3) + (r - 1) ÷ 3 + (c - 1)) % 9 + 1]
    end
    return g
end

function sudoku_set(rng, q; clues=32)
    sol = reduce(hcat, [random_grid(rng) for _ in 1:q])
    free = trues(81, q)
    for j in 1:q
        free[randperm(rng, 81)[1:clues], j] .= false
    end
    return sol, free
end

peers(i, m) = i != m && (div(i - 1, 9) == div(m - 1, 9) || (i - 1) % 9 == (m - 1) % 9 ||
                         (div(i - 1, 27) == div(m - 1, 27) && div((i - 1) % 9, 3) == div((m - 1) % 9, 3)))

"The rule-based energy: cost h for the same digit in two peer cells. Returns the 729 x 729 matrix."
function hand_set(h)
    Sm = zeros(Float32, 729, 729)
    for i in 1:81, m in 1:81, a in 1:9
        peers(i, m) && (Sm[(a - 1) * 81 + i, (a - 1) * 81 + m] = h)
    end
    return Sm
end

@testset "random grids are valid Sudokus" begin
    rng = Xoshiro(1)
    for _ in 1:20
        g = random_grid(rng)
        for i in 1:81, m in 1:81
            peers(i, m) && @test g[i] != g[m]
        end
    end
end

@testset "W <-> Sm layout" begin
    rng = Xoshiro(2)
    W = randn(rng, Float32, 3240, 9, 9)
    Sm = CRAM.Sm_from_W(W)
    @test Sm == Sm'
    @test CRAM.export_W(Sm) == W
    # S[j, i] = S[i, j]^T: the entry for pair 1 = (cell 1, cell 2)
    @test Sm[(3 - 1) * 81 + 1, (5 - 1) * 81 + 2] == W[1, 3, 5]
    @test Sm[(5 - 1) * 81 + 2, (3 - 1) * 81 + 1] == W[1, 3, 5]
    @test all(iszero, Sm[(1-1)*81+1:(1-1)*81+1, (4-1)*81+1:(4-1)*81+1])  # no self coupling
end

@testset "sudoku: one update against a plain-loop gradient" begin
    rng = Xoshiro(3)
    sol, free = sudoku_set(rng, 6)
    cfg = SudokuFit(aug=false, lam=0f0, lr=0.7f0, momentum=0.5f0, updates=1)
    Sm, B, info = fit_sudoku(cfg, sol, free; backend=BACKEND)
    Sm, B = Array(Sm), Array(B)
    F = count(free)
    @test info.loss[1] ≈ log(9) atol = 1e-5          # zero start: uniform
    # at the zero start p = 1/9, so R[b, i, a] = free * ([y == a] - 1/9) / F
    r(b, i, a) = free[i, b] * ((sol[i, b] == a) - 1 / 9) / F
    gB = [sum(r(b, i, a) for b in 1:6) for i in 1:81, a in 1:9]
    @test B ≈ -0.7 .* gB atol = 1e-6
    for (i, m, a, c) in [(1, 2, 3, 4), (5, 40, 1, 1), (10, 11, 9, 2), (7, 7, 2, 2), (30, 81, 5, 5)]
        M(i, m, a, c) = sum(r(b, i, a) * (sol[m, b] == c) for b in 1:6)
        g = i == m ? 0.0 : M(i, m, a, c) + M(m, i, c, a)
        @test Sm[(a - 1) * 81 + i, (c - 1) * 81 + m] ≈ -0.7 * g atol = 1e-6
    end
end

@testset "sudoku: the fit recovers the rules, stays symmetric and zero on the diagonal" begin
    rng = Xoshiro(4)
    sol, free = sudoku_set(rng, 600; clues=34)
    Sm, B, info = fit_sudoku(SudokuFit(), sol, free; backend=BACKEND)
    Sm = Array(Sm)
    @test Sm ≈ Sm' atol = 1e-4
    @test all(iszero, Sm[(a - 1) * 81 + i, (c - 1) * 81 + i] for i in 1:81, a in 1:9, c in 1:9)
    @test info.loss[end] < 0.5 * info.loss[1]
    # the fit has found which cells interact: its largest positive entries are same-digit costs of peer cells
    pos = [(Sm[(a - 1) * 81 + i, (c - 1) * 81 + m], peers(i, m) && a == c) for i in 1:81, m in 1:81, a in 1:9, c in 1:9 if i < m]
    big = filter(t -> t[1] > 0, pos)
    @test length(big) > 0
    @test count(t -> t[2], big) / length(big) > 0.9
end

@testset "sudoku: search with the rule-based energy solves the puzzles" begin
    rng = Xoshiro(5)
    sol, free = sudoku_set(rng, 24; clues=34)
    Sm = hand_set(1f0)
    B = zeros(Float32, 81, 9)
    model = CRAM.prepare_sudoku(Sm, B, sol; backend=BACKEND)
    @test model.D == 20                      # a Sudoku cell has 20 peers
    @test model.tau_train ≈ 0 atol = 1e-6    # a solution has no conflict
    @test model.hbar ≈ 1.0
    cfg = SudokuSearch(C=2, check=256, period=4096, cap=2e9, hi=0.40, lo=0.31, theta=0.45, seed=1)
    st = CRAM.SudokuState(model, cfg, sol, free; backend=BACKEND)
    res = CRAM.run_search!(st)
    sm = summarize_search(res)
    @test sm.n == 24
    @test sm.stopped == 24
    # a puzzle with a few clues can have several solutions, so judge the board, not the stored solution
    for j in 1:24
        bd = res.boards[:, j]
        @test all(bd[i] == sol[i, j] for i in 1:81 if !free[i, j])                 # the clues are kept
        @test !any(bd[i] == bd[m] && peers(i, m) for i in 1:81, m in 1:81)         # a valid Sudoku
    end
end

@testset "sudoku: fit, then search held-out puzzles" begin
    rng = Xoshiro(6)
    sol, free = sudoku_set(rng, 400; clues=34)
    Sm, B, _ = fit_sudoku(SudokuFit(), sol, free; backend=BACKEND)
    model = CRAM.prepare_sudoku(Sm, B, sol; backend=BACKEND)
    @test model.hbar > 0 && isfinite(model.g)
    tsol, tfree = sudoku_set(Xoshiro(60), 16; clues=34)
    cfg = SudokuSearch(C=4, check=256, period=4096, cap=4e9, seed=2)
    st = CRAM.SudokuState(model, cfg, tsol, tfree; backend=BACKEND)
    res = CRAM.run_search!(st)
    @test count(res.stopped) >= 14
    for j in findall(res.stopped)
        bd = res.boards[:, j]
        @test all(bd[i] == tsol[i, j] for i in 1:81 if !tfree[i, j])
        @test !any(bd[i] == bd[m] && peers(i, m) for i in 1:81, m in 1:81)
    end
end

# ---------------------------------------------------------------- Maze-Unique
function synthetic_mazes(rng, n; side=30, density=0.72)
    tok = zeros(Int32, n, side, side)
    tgt = zeros(Int32, n, side, side)
    for b in 1:n
        open = rand(rng, side, side) .< density
        open[1, 1] = open[side, side] = true
        # shortest path by BFS
        dist = fill(-1, side, side); prev = Dict{Tuple{Int,Int},Tuple{Int,Int}}()
        dist[1, 1] = 0; q = [(1, 1)]
        while !isempty(q)
            (i, j) = popfirst!(q)
            for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1))
                a, c = i + di, j + dj
                if 1 <= a <= side && 1 <= c <= side && open[a, c] && dist[a, c] < 0
                    dist[a, c] = dist[i, j] + 1; prev[(a, c)] = (i, j); push!(q, (a, c))
                end
            end
        end
        dist[side, side] < 0 && (open[:, :] .= true; open[1, 1] = true)
        for i in 1:side, j in 1:side
            tok[b, i, j] = open[i, j] ? 1 : 0
        end
        tok[b, 1, 1] = 2; tok[b, side, side] = 3
        cur = (side, side)
        tgt[b, side, side] = 1
        while haskey(prev, cur)
            cur = prev[cur]; tgt[b, cur[1], cur[2]] = 1
        end
    end
    return tok, tgt, tok .== 1
end

@testset "maze kernel layout" begin
    T = reshape(Float32.(1:16), 4, 2, 2)
    W = maze_kernel(T, 1)
    @test size(W) == (2, 2, 3, 3)
    @test W[:, :, 2, 2] == zeros(2, 2)                         # no self coupling
    offs = half_offsets(1)
    @test offs == [(0, 1), (1, -1), (1, 0), (1, 1)]
    for (t, (dr, dc)) in enumerate(offs)
        @test W[:, :, 1 + dr + 1, 1 + dc + 1] == T[t, :, :]
        @test W[:, :, 1 - dr + 1, 1 - dc + 1] == T[t, :, :]'
    end
end

@testset "maze: hand-written gradient against finite differences" begin
    rng = Xoshiro(7)
    tok, tgt, free = synthetic_mazes(rng, 3)
    state = todevice(BACKEND, tgt .+ Int32(1))
    fr = todevice(BACKEND, free)
    T = randn(rng, Float32, 4, 2, 2) .* 0.3f0
    b = randn(rng, Float32, 2) .* 0.3f0
    loss, gT, gb = maze_pl_loss(T, b, 1, state, fr, BACKEND)
    ε = 1f-2
    f(T, b) = maze_pl_loss(T, b, 1, state, fr, BACKEND)[1]
    for idx in CartesianIndices(T)[[1, 5, 9, 14]]
        Tp, Tm = copy(T), copy(T)
        Tp[idx] += ε; Tm[idx] -= ε
        @test (f(Tp, b) - f(Tm, b)) / (2ε) ≈ gT[idx] rtol = 2e-2 atol = 2e-4
    end
    for a in 1:2
        bp, bm = copy(b), copy(b)
        bp[a] += ε; bm[a] -= ε
        @test (f(T, bp) - f(T, bm)) / (2ε) ≈ gb[a] rtol = 2e-2 atol = 2e-4
    end
end

@testset "maze: the fit lowers the pseudolikelihood loss" begin
    rng = Xoshiro(8)
    tok, tgt, free = synthetic_mazes(rng, 80)
    T, b, info = fit_maze(MazeFit(), tok, tgt, free; backend=BACKEND)
    @test size(T) == (4, 2, 2) && length(b) == 2
    @test info.loss[end] < info.loss[1]
    @test info.loss[1] ≈ log(2) atol = 1e-4        # zero start: uniform
end

@testset "maze: Gibbs ends at a fixed point with exact fields" begin
    rng = Xoshiro(9)
    tok, tgt, free = synthetic_mazes(rng, 6)
    T = randn(rng, Float32, 4, 2, 2) .* 0.5f0
    bv = Float32[0.1, -0.1]
    res = gibbs_maze(T, bv, 1, tok, tgt, free; max_moves=20000, backend=BACKEND)
    @test all(res.moves .<= 20000)
    # recompute the current at the final board and check the stop condition on the stopped mazes
    W = maze_kernel(T, 1)
    for m in 1:6
        res.stopped[m] || continue
        s = res.pred[m, :, :]
        for i in 1:30, j in 1:30
            free[m, i, j] || continue
            g = zeros(Float32, 2)
            for dr in -1:1, dc in -1:1
                (dr == 0 && dc == 0) && continue
                (1 <= i + dr <= 30 && 1 <= j + dc <= 30) || continue
                c = s[i + dr, j + dc]
                g .+= W[:, c, dr + 2, dc + 2]
            end
            g .-= bv
            @test g[s[i, j]] <= minimum(g) + 1f-4     # every free cell is at its lowest-energy answer
        end
    end
    @test count(res.stopped) >= 1
end

@testset "maze: counts" begin
    @test CRAM.maze_flop_step(1) == 2 * 2 * 2 * 9 * 900
    @test maze_gibbs_flop(1, 10) == CRAM.maze_flop_step(1) + 10 * (4 * 8 + 1800)
end

# ---------------------------------------------------------------- graph coloring
"Random graphs on n vertices (edge probability pe) with one random proper 3-coloring each: edge indicators (b, P), colors (b, n)."
function coloring_set(rng, b, n; pe=0.4)
    I, J, _ = gc_pairs(n)
    a = zeros(Float32, b, length(I)); y = zeros(Int32, b, n)
    for r in 1:b
        while true
            col = rand(rng, 1:3, n)
            adj = [rand(rng) < pe && col[I[p]] != col[J[p]] for p in eachindex(I)]   # edges only between different colors
            a[r, :] = adj
            y[r, :] = col
            break
        end
    end
    return a, y
end

@testset "graph coloring: the hand-written gradient against finite differences" begin
    rng = Xoshiro(3)
    n = 5; P = 10; b = 7
    a, y = coloring_set(rng, b, n)
    W0 = 0.3f0 .* randn(rng, Float32, 9P); Dm = 0.3f0 .* randn(rng, Float32, P, 9P); B = 0.3f0 .* randn(rng, Float32, n, 3)
    I, J, pidx = gc_pairs(n)
    function ref_loss(W0, Dm, B)            # plain loops in Float64
        tot = 0.0
        for r in 1:b
            K = zeros(P, 3, 3)
            for p in 1:P, c in 1:3, d in 1:3
                q = ((p - 1) * 3 + c - 1) * 3 + d
                K[p, c, d] = W0[q] + sum(a[r, t] * Dm[t, q] for t in 1:P)
            end
            for i in 1:n
                f = Float64.(B[i, :])
                for j in 1:n
                    j == i && continue
                    for c in 1:3
                        f[c] += i < j ? K[pidx[i, j], c, y[r, j]] : K[pidx[j, i], y[r, j], c]
                    end
                end
                tot += -log(exp(-f[y[r, i]]) / sum(exp.(-f)))
            end
        end
        return tot / (b * n)
    end
    loss, gW0, gD, gB = gc_loss_grad(CPU(), W0, Dm, B, a, y, n)
    @test loss ≈ ref_loss(W0, Dm, B) rtol = 1e-5
    eps = 1e-3
    for q in rand(rng, 1:9P, 6)
        w1 = Float64.(W0); w2 = copy(w1); w1[q] += eps; w2[q] -= eps
        @test gW0[q] ≈ (ref_loss(w1, Dm, B) - ref_loss(w2, Dm, B)) / 2eps atol = 2e-4
    end
    for _ in 1:6
        t = rand(rng, 1:P); q = rand(rng, 1:9P)
        d1 = Float64.(Dm); d2 = copy(d1); d1[t, q] += eps; d2[t, q] -= eps
        @test gD[t, q] ≈ (ref_loss(W0, d1, B) - ref_loss(W0, d2, B)) / 2eps atol = 2e-4
    end
    for i in 1:n, c in 1:3
        b1 = Float64.(B); b2 = copy(b1); b1[i, c] += eps; b2[i, c] -= eps
        @test gB[i, c] ≈ (ref_loss(W0, Dm, b1) - ref_loss(W0, Dm, b2)) / 2eps atol = 2e-4
    end
end

@testset "graph coloring: rule checker and layout" begin
    A = gc_adjacency(Float32[1 1 0 0 1 0], 4)[:, :, 1]     # edges 12, 13, 24 (pairs in row-major order)
    @test A[1, 2] && A[2, 1] && A[1, 3] && A[2, 4] && !A[3, 4]
    @test gc_conflicts(A, [1, 2, 3, 1]) == 0
    @test gc_conflicts(A, [1, 1, 2, 2]) == 1
    @test gc_canonical([3, 3, 1, 2, 1]) == [1, 1, 2, 3, 2]
    @test CRAM.gc_is_canonical([1, 2, 1, 3]) && !CRAM.gc_is_canonical([2, 1, 1])
    cands = CRAM.gc_canonical_colorings(4)
    @test length(cands) == 14                               # 1 + 7 + 6 canonical colorings of 4 vertices with at most 3 colors
    @test all(CRAM.gc_is_canonical, cands)
    # a model survives the trip through the Python checkpoint layout
    rng = Xoshiro(5)
    a, y = coloring_set(rng, 40, 5)
    m, _ = fit_graph_coloring(GraphColoringFit(updates=4), a, y, 5)
    d = export_graph_coloring(m)
    m2 = graph_coloring_model(5, d["W0"], d["D"], d["B"], d["tpair"], d["tvert"]; theta=m.theta, tau=m.tau, ebar=m.ebar, hbar=m.hbar)
    @test m2.W0 == m.W0 && m2.Dm == m.Dm && m2.B == m.B
    m3 = graph_coloring_model(5, permutedims(d["W0"], (3, 2, 1)), permutedims(d["D"], (4, 3, 2, 1)), permutedims(d["B"]),
                              permutedims(d["tpair"]), d["tvert"]; theta=m.theta, tau=m.tau, ebar=m.ebar, hbar=m.hbar)
    @test m3.Dm == m.Dm                                     # NPZ.jl's reversed dimensions are accepted
end

@testset "graph coloring: fit, then search held-out graphs" begin
    rng = Xoshiro(11)
    n = 6
    a, y = coloring_set(rng, 600, n; pe=0.45)
    m, info = fit_graph_coloring(GraphColoringFit(updates=256, lr=10f0, lam=1f-3), a, y, n; backend=BACKEND)
    @test info.loss[end] < info.loss[1]
    @test isfinite(m.hbar) && m.hbar > 0
    at, _ = coloring_set(rng, 40, n; pe=0.45)
    for stop in (:terms, :tau)
        res = solve_graph_coloring(m, GraphColoringSearch(samples=4, temperature=2.0, cap=4000, stop=stop, seed=1), at; backend=BACKEND)
        A = gc_adjacency(at, n)
        conf = [gc_conflicts(view(A, :, :, g), view(res.boards, g, s, :)) for g in 1:40, s in 1:4]
        @test all(res.moves .<= 4000)
        if stop == :terms          # the paper's stopping test: a chain that stops is a proper coloring
            @test count(res.stopped .& (conf .> 0)) == 0
            @test count(conf .== 0) >= 0.9 * length(conf)
        else                       # tau (E <= tau + 1e-3) is looser on so small a fit: only its own contract is checked
            @test all(res.energy[res.stopped] .<= m.tau + 1e-3 + 1e-9)
        end
        sc = score_graph_coloring(at, res; ks=(1, 4))
        @test 0 <= sc["coverage_4"] <= 1
        @test sc["flop_1"] ≈ CRAM.gc_assembly_flop(n) + sum(res.chain_flop[:, 1]) / 40
    end
    # the same seed gives the same chains on a repeat
    cfg = GraphColoringSearch(samples=2, temperature=2.0, cap=500, stop=:terms, seed=7)
    r1 = solve_graph_coloring(m, cfg, at; backend=BACKEND); r2 = solve_graph_coloring(m, cfg, at; backend=BACKEND)
    @test r1.boards == r2.boards && r1.moves == r2.moves
end

# ---------------------------------------------------------------- N-Queens
"Boards of n queens by random permutations that are valid (rejection sampling), as (c, k) Bool."
function queen_boards(rng, n, k)
    out = zeros(Bool, n * n, k)
    j = 0
    while j < k
        p = randperm(rng, n)
        b = zeros(Bool, n * n)
        for r in 1:n; b[(r - 1) * n + p[r]] = true; end
        nq_valid(b, n) || continue
        j += 1
        out[:, j] = b
    end
    return out
end

@testset "n-queens: rules, completions and offsets" begin
    @test length(nq_completions(falses(16), 4)) == 2
    @test length(nq_completions(falses(64), 8)) == 92
    g = falses(64); g[1] = true                              # a queen in the corner of an 8 x 8 board
    @test length(nq_completions(g, 8)) == 4
    @test all(b -> nq_valid(b, 8) && all(b .>= g), nq_completions(g, 8))
    @test length(nq_completions(g, 8; limit=2)) == 2
    @test !nq_valid(Bool[1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4)
    offsets, off, ptr, pa, pb = nq_offsets(5)
    @test size(offsets, 1) == 2 * 5 * 4 && issymmetric(off) && all(diag(off) .== 0)
    @test length(pa) == 25 * 24 ÷ 2 && ptr[end] == length(pa) + 1
    @test all(off[pa[k], pb[k]] == d for d in 1:size(offsets, 1) for k in ptr[d]:ptr[d+1]-1)
    @test all(offsets[:, 1] .>= 0) && all(offsets[offsets[:, 1] .== 0, 2] .> 0)
end

@testset "n-queens: one update against a plain-loop gradient; the ready statistics" begin
    rng = Xoshiro(21)
    n = 4; c = 16
    sol = queen_boards(rng, n, 2)
    rows = 30
    label = sol[:, rand(rng, 1:2, rows)]
    given = falses(c, rows)
    for r in 1:rows
        q = findall(label[:, r])
        given[q[randperm(rng, length(q))[1:rand(rng, 1:2)]], r] .= true
    end
    offsets, off, ptr, pa, pb = nq_offsets(n)
    D = size(offsets, 1)
    function loss(J, h)
        tot = 0.0; free = 0
        for r in 1:rows, i in 1:c
            given[i, r] && continue
            z = h + sum(J[off[i, j]] * label[j, r] for j in 1:c if j != i)
            y = label[i, r]
            tot += y ? log1p(exp(z)) : log1p(exp(-z))
            free += 1
        end
        return tot / free
    end
    # one update from zero: J = -lr g / pre, h = -lr g_h (momentum starts at zero, lr_0 = lr)
    lr = 0.5
    m, _ = fit_nqueens(NQueensFit(updates=1, lr=Float32(lr), precond=true), given, label, n; backend=BACKEND)
    cnt = Float64.(diff(ptr)); pre = cnt ./ (sum(cnt) / D)
    eps = 1e-4
    for d in 1:D
        J1 = zeros(D); J2 = zeros(D); J1[d] += eps; J2[d] -= eps
        @test m.J[d] ≈ -lr * (loss(J1, 0.0) - loss(J2, 0.0)) / 2eps / pre[d] atol = 2e-5
    end
    @test m.h ≈ -lr * (loss(zeros(D), eps) - loss(zeros(D), -eps)) / 2eps atol = 2e-5
    # ready: tau, unit, delta against plain loops on the distinct solutions
    m2, _ = fit_nqueens(NQueensFit(updates=8, lr=5f0), given, label, n; backend=BACKEND)
    Ms = nq_matrix(n, m2.J)
    @test issymmetric(Ms) && all(diag(Ms) .== 0)
    energy(x) = sum(Ms[i, j] * x[i] * x[j] for i in 1:c for j in i+1:c) + m2.h * sum(x)
    used = unique(eachcol(label))
    @test m2.tau ≈ maximum(energy(Float32.(x)) for x in used) atol = 1e-4
    margins = [x[i] ? -(m2.h + sum(Ms[i, j] * x[j] for j in 1:c)) : (m2.h + sum(Ms[i, j] * x[j] for j in 1:c)) for x in used for i in 1:c]
    @test m2.delta ≈ minimum(margins) atol = 1e-4
end

@testset "n-queens: search with a rule-based energy" begin
    rng = Xoshiro(22)
    n = 6; c = 36
    offsets, off, ptr, pa, pb = nq_offsets(n)
    attack = [(dr == 0 || dc == 0 || abs(dr) == abs(dc)) for (dr, dc) in eachrow(offsets)]
    J = Float32.(3 .* attack); h = -2f0                      # E >= -2n, with equality exactly on the valid boards
    model = NQueensModel(n, offsets, J, h, nq_matrix(n, J), -2.0 * n, 3.0, 1.0)
    sol = queen_boards(rng, n, 25)
    given = copy(sol); for j in 1:size(given, 2); q = findall(given[:, j]); given[q[randperm(rng, n)[1:3]], j] .= false; end
    cfg = NQueensSearch(chains=3, temperature=1.0, cap=20000, stop=:energy, seed=3)
    res = solve_nqueens(model, cfg, given; backend=BACKEND)
    ok = [nq_valid(view(res.boards, :, k, r), n) for k in 1:3, r in 1:25]
    held = [all(res.boards[:, k, r] .>= given[:, r]) for k in 1:3, r in 1:25]
    @test count(res.stopped .& .!ok) == 0                    # the energy test stops only on valid boards
    @test all(held)                                          # given queens never move
    @test count(res.stopped) >= 0.8 * length(ok)
    @test all(res.moves[res.stopped] .<= 20000) && all(res.energy[res.stopped] .<= model.tau + 1e-3 + 1e-4)
    @test res.flop[1, 1] == CRAM.nq_init_flop(c) + res.moves[1, 1] * CRAM.nq_move_flop(c)
    # the local test: a chain that stops has every free cell at a margin of at least delta - margin
    cfgl = NQueensSearch(chains=2, temperature=1.0, cap=3000, stop=:local, seed=4)
    rl = solve_nqueens(model, cfgl, given; backend=BACKEND)
    for r in 1:25, k in 1:2
        rl.stopped[k, r] || continue
        x = Float32.(rl.boards[:, k, r]); g1 = model.h .+ model.M * x
        mg = ifelse.(rl.boards[:, k, r], -g1, g1)
        @test all(mg[.!given[:, r]] .>= model.delta - cfgl.margin - 1e-4)
    end
    # same seed, same chains
    r2 = solve_nqueens(model, cfg, given; backend=BACKEND)
    @test r2.boards == res.boards && r2.moves == res.moves
    # GRAM's metrics on the chains
    sc = score_nqueens(given, sol, solve_nqueens(model, NQueensSearch(chains=20, cap=4000, stop=:energy, seed=5), given; backend=BACKEND), n)
    @test sc["wrong_stops"] == 0 && 0 <= sc["cov20"] <= 1 && sc["pass20"] >= sc["acc_n1"] - 1e-12
end

# ---------------------------------------------------------------- Maze-Hard
include("maze_hard_ref.jl")

@testset "maze-hard: the settle, the loss and every gradient against a Float64 dense reference" begin
    H = W = 8
    rng = MersenneTwister(3)
    mazes = [rand_maze(rng, H, W, pwall=0.35) for _ in 1:6]
    p = Float64[2.0; 0.3 .* randn(rng, 5); 0.5 .* randn(rng, 5); randn(rng, 2); 0.5 .* randn(rng, 16)]
    rowmajor(x) = reduce(vcat, [vec(permutedims(m[x]))' for m in mazes])
    tok = Int8.(rowmajor(1)); Y = Float32.(rowmajor(2))
    psi = zeros(Float32, 6, H * W)
    loss, g, info = CRAM.mh_loss_grad(BACKEND, Float32.(p), todevice(BACKEND, tok), todevice(BACKEND, Y); H, W, psi_out=psi)
    for (b, (t, _)) in enumerate(mazes)
        ref = ref_psi(t, p[1]); got = permutedims(reshape(psi[b, :], W, H))
        fin = isfinite.(ref)
        @test fin == isfinite.(got)                                   # unreached cells stay at +Inf
        @test maximum(abs.(ref[fin] .- got[fin])) < 1e-3
    end
    @test any(.!isfinite.(ref_psi(mazes[1][1], p[1])))                 # the set has unreached open cells or walls
    @test isapprox(loss, ref_loss(p, mazes); rtol=1e-5)
    gfd = zeros(29); h = 1e-6
    for q in 1:29
        pp = copy(p); pm = copy(p); pp[q] += h; pm[q] -= h
        gfd[q] = (ref_loss(pp, mazes) - ref_loss(pm, mazes)) / (2h)
    end
    @test maximum(abs.(g .- gfd)) < 2e-4 * maximum(abs.(gfd))
    @test abs(g[1] - gfd[1]) < 2e-3 * abs(gfd[1])                    # the mass, through the adjoint at the fixed point
end

@testset "maze-hard: the descent stops at a board that no single flip improves" begin
    H = W = 8
    rng = MersenneTwister(5)
    mazes = [rand_maze(rng, H, W, pwall=0.3) for _ in 1:12]
    # b_on - b_off = 1 makes the all-on board of the free cells a stable state; small tables and couplings perturb it
    p = Float32[2; 0.2 .* randn(rng, 5); 0.1 .* randn(rng, 5); 0; 1; 0.1 .* randn(rng, 16)]
    tok = Int8.(reduce(vcat, [vec(permutedims(m[1]))' for m in mazes]))
    r = solve_maze_hard(p, tok; backend=BACKEND, H, W)
    @test count(r.stopped) >= 10
    for (b, (t, _)) in enumerate(mazes)
        r.stopped[b] || continue
        pd = Float64.(p)
        psi = ref_psi(t, pd[1]); a = ref_attention(psi, pd[2:6])
        board = Float64.(permutedims(reshape(r.board[b, :], W, H)))
        E0 = ref_energy(pd, t, a, board)
        for i in 1:H, j in 1:W
            t[i, j] == 1 || continue
            b2 = copy(board); b2[i, j] = 1 - b2[i, j]
            @test ref_energy(pd, t, a, b2) - E0 >= -1e-4              # the certificate holds in the reference energy
        end
        @test all(board[t .== 0] .== 0) && all(board[t .>= 2] .== 1)  # the givens never move
        @test r.used[b] % 16 == 0 && r.flop[b] > 0
    end
end
