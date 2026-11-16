"""
Focused Gibbs search on the fitted Sudoku energy. (Port of `cram/cram_sudoku_general.py` `GeneralSearch` and the
protocol of `cram/cram_sudoku_search.py` `Search`; read those docstrings for the method.)

C chains per puzzle start from random boards (uniform digits at free cells, the clues elsewhere). One move: pick a
free cell (a random flagged cell if any, else a random free cell; a cell is flagged when its own local energy exceeds
`thr = theta + ebar`), resample its digit from softmax(-L / T) by the Gumbel-max trick, move the fields of its
neighbours by `R[:, new] - R[:, old]`, update their flags, the energy and the stopping test `E <= tau + tol`. The
temperature falls geometrically from `hi` to `lo` over `period` moves and restarts. A puzzle stops at the first
check at which a chain has passed; the board returned is the chain's board at that move.

One work-item runs one chain for `check` moves (the Triton kernel uses one warp per chain). Fields and energies are
recomputed exactly after every check (the Python code does this every 4,096 moves). Chains of stopped puzzles are
dropped once more than a quarter of the puzzles have stopped.

Counted operations follow the in-kernel estimate of the Python code: per move 2 D d + (2 D + 1) + 5 d + 4 plus
2 n D d d / 4096 for the exact refresh; a puzzle pays for all its chains up to its stop.
"""

"The settings of one search (`FROZEN` and the flags of `experiments/sudoku.py search`)."
Base.@kwdef struct SudokuSearch
    C::Int = 4                 # chains per puzzle
    cap::Float64 = 4e11        # operation budget per puzzle (sets the move limit)
    check::Int = 4096          # moves between two checks
    tol::Float64 = 1e-3        # tolerance of the stopping test
    period::Int = 524288       # moves of one temperature cycle
    hi::Float64 = 0.40         # high temperature, in units of `unit`
    lo::Float64 = 0.31         # low temperature, in units of `unit`
    theta::Float64 = 0.45      # focus threshold, in units of `unit`
    scale::Symbol = :hbar      # :hbar (unit = hbar, the paper) or :g (unit = 1/g)
    stop::Symbol = :fit        # :fit (E <= tau_train + tol, the paper) or :zero (E <= tol)
    focused::Bool = true
    seed::Int = 0
end

@kernel function moves_kernel!(y, G, flag, E, found, ycert, @Const(freelist), @Const(fmask), @Const(nfree),
                               @Const(nbr), @Const(R), @Const(Bc), temp, seed::UInt64, chunk::Int, nmoves::Int,
                               move0::Int, thr::Float32, tauTol::Float32, D::Int, focused::Bool)
    h = @index(Global)
    Eh = E[h]
    T = temp
    nf = nfree[h]
    fnd = found[h]
    for k in 0:nmoves-1
        fnd >= 0 && break
        # --- the cell
        u0 = urand(seed, h, chunk * 1_000_003 + k, 0)
        cnt = 0
        if focused
            for i in 1:N
                cnt += flag[h, i] != 0
            end
        end
        cell = 1
        if cnt > 0
            j = min(floor(Int, u0 * cnt), cnt - 1)   # the (j+1)-th flagged cell
            seen = 0
            for i in 1:N
                if flag[h, i] != 0
                    if seen == j
                        cell = i
                        break
                    end
                    seen += 1
                end
            end
        else
            idx = min(floor(Int, u0 * nf), nf - 1) + 1
            cell = Int(freelist[h, idx])
        end
        # --- its new digit: heat bath by Gumbel-max
        old = Int(y[h, cell])
        best = -Inf32
        new = old
        Lold = 0.0f0
        Lnew = 0.0f0
        for a in 1:V
            La = G[h, cell, a] + Bc[cell, a]
            u = urand(seed, h, chunk * 1_000_003 + k, a)
            gum = -log(-log(max(u, 1.0f-20)))
            score = -La / T + gum
            if score > best
                best = score
                new = a
                Lnew = La
            end
            if a == old
                Lold = La
            end
        end
        d = new != old
        # --- fields and flags of the neighbours
        if d
            for kk in 1:D
                nb = Int(nbr[kk, cell])
                for a in 1:V
                    G[h, nb, a] += R[a, new, kk, cell] - R[a, old, kk, cell]
                end
            end
            for kk in 1:D
                nb = Int(nbr[kk, cell])
                ynb = Int(y[h, nb])
                own = G[h, nb, ynb] + Bc[nb, ynb]
                flag[h, nb] = Int32((own > thr) & (fmask[h, nb] != 0))
            end
            Eh += Lnew - Lold
        end
        y[h, cell] = Int32(new)
        flag[h, cell] = Int32(Lnew > thr)
        if Eh <= tauTol
            for i in 1:N
                ycert[h, i] = y[h, i]
            end
            fnd = move0 + k + 1
        end
    end
    E[h] = Eh
    found[h] = fnd
end

# Exact fields, energies and flags of the boards y (h, n): G = Y Sm, E = 1/2 Y.G + Y.B, flag = (own > thr) & free.
@kernel function flag_kernel!(flag, @Const(G), @Const(y), @Const(Bc), @Const(fmask), thr::Float32)
    h, i = @index(Global, NTuple)
    yi = Int(y[h, i])
    flag[h, i] = Int32((G[h, i, yi] + Bc[i, yi] > thr) & (fmask[h, i] != 0))
end

@kernel function energy_kernel!(E, @Const(G), @Const(y), @Const(Bc))
    h = @index(Global)
    e = 0.0f0
    for i in 1:N
        yi = Int(y[h, i])
        e += 0.5f0 * G[h, i, yi] + Bc[i, yi]
    end
    E[h] = e
end

@kernel function tail_kernel!(right, @Const(y), @Const(tgt))
    h = @index(Global)
    ok = true
    for i in 1:N
        ok &= y[h, i] == tgt[h, i]
    end
    right[h] = ok
end

@inline pickrows(x::AbstractArray, idx) = x[idx, ntuple(_ -> Colon(), ndims(x) - 1)...]

"The state of one search: per-chain arrays on the backend (chain index first) and per-puzzle bookkeeping."
mutable struct SudokuState
    backend::Any
    model::Any
    cfg::SudokuSearch
    Sm::Any; Bc::Any; nbr::Any; R::Any
    D::Int
    thr::Float32
    tauTol::Float32
    unit::Float64
    fl_move::Float64
    T_cap::Int
    # per chain
    tgt::Any; fr::Any; freelist::Any; fmask::Any; nfree::Any; y::Any; G::Any; flag::Any; E::Any; found::Any; ycert::Any
    # per puzzle
    act::Vector{Int}; stopped::Vector{Bool}; stop_t::Vector{Int}; ok::Vector{Bool}
    bestE::Vector{Float64}; bestok::Vector{Bool}
    boards::Matrix{Int32}      # (81, nq): the board at the stop of each stopped puzzle
    t::Int
    elapsed::Float64
    nq::Int
end

function exact_refresh!(st::SudokuState)
    H = size(st.y, 1)
    H == 0 && return
    Y = KA.allocate(st.backend, Float32, H, N, V)
    onehot_kernel!(st.backend)(Y, st.y; ndrange=(H, N))
    st.G .= reshape(reshape(Y, H, N * V) * st.Sm, H, N, V)
    energy_kernel!(st.backend)(st.E, st.G, st.y, st.Bc; ndrange=(H,))
    flag_kernel!(st.backend)(st.flag, st.G, st.y, st.Bc, st.fmask, st.thr; ndrange=(H, N))
end

"""
    SudokuSearch constructor: `SudokuState(model, cfg, sol, free; backend)`

`model` is the NamedTuple of `prepare_sudoku`; `sol` (81, q) are the solutions (they give the clue digits and score
the result: the search never reads a free cell's solution); `free` (81, q) the free-cell masks.
"""
function SudokuState(model, cfg::SudokuSearch, sol::AbstractMatrix{<:Integer}, free::AbstractMatrix{Bool}; backend=CPU())
    q = size(sol, 2)
    C = cfg.C
    D = model.D
    unit = cfg.scale === :hbar ? model.hbar : 1 / model.g
    tau = cfg.stop === :fit ? model.tau_train : 0.0
    refresh = 2 * N * D * V * V / 4096
    fl_move = 2 * D * V + (cfg.focused ? 2 * D + 1 : 0) + 5 * V + 4 + refresh
    T_cap = floor(Int, cfg.cap / (fl_move * C))
    rng = Xoshiro(cfg.seed)
    sol_h = Int32.(permutedims(sol))                     # (q, n)
    free_h = permutedims(free)
    rep(x) = repeat(x; inner=(C, 1))                     # chain c of puzzle j is row (j - 1) * C + c
    tgt_h, fr_h = rep(sol_h), rep(free_h)
    H = q * C
    y_h = Array{Int32}(undef, H, N)
    for h in 1:H, i in 1:N
        y_h[h, i] = fr_h[h, i] ? Int32(rand(rng, 1:V)) : tgt_h[h, i]
    end
    freelist_h = Int32.(reduce(vcat, [permutedims(sortperm(.!fr_h[h, :]; alg=MergeSort)) for h in 1:H]))
    nfree_h = Int32.(vec(sum(fr_h; dims=2)))
    dev(x) = todevice(backend, x)
    st = SudokuState(backend, model, cfg, dev(model.Sm), dev(model.B), dev(model.nbr), dev(model.R), D,
                     Float32(cfg.theta * unit + model.ebar), Float32(tau + cfg.tol), unit, fl_move, T_cap,
                     dev(tgt_h), dev(fr_h), dev(freelist_h), dev(Int32.(fr_h)), dev(nfree_h), dev(y_h),
                     KA.zeros(backend, Float32, H, N, V), KA.zeros(backend, Int32, H, N), KA.zeros(backend, Float32, H),
                     dev(fill(Int32(-1), H)), KA.zeros(backend, Int32, H, N),
                     collect(1:q), fill(false, q), fill(-1, q), fill(false, q), fill(Inf, q), fill(false, q), zeros(Int32, N, q), 0, 0.0, q)
    exact_refresh!(st)
    return st
end

"The temperature of the next `check` moves: a geometric fall from hi to lo over `period` moves, then again."
function current_temp(st::SudokuState)
    c = st.cfg
    hi, lo = c.hi * st.unit, c.lo * st.unit
    return hi * (lo / hi)^((st.t % c.period) / c.period)
end

function compact!(st::SudokuState)
    keep_u = .!st.stopped[st.act]
    keep = findall(repeat(keep_u; inner=st.cfg.C))
    kd = todevice(st.backend, keep)
    for nm in (:tgt, :fr, :freelist, :fmask, :nfree, :y, :G, :flag, :E, :found, :ycert)
        setfield!(st, nm, pickrows(getfield(st, nm), kd))
    end
    st.act = st.act[keep_u]
end

"""
    step_check!(st)

`check` moves of every active chain, then the check: exact refresh, the lowest-energy board per puzzle, the stops
(the chain with the earliest pass; ties go to the lowest chain index), and compaction.
"""
function step_check!(st::SudokuState)
    c = st.cfg
    H = size(st.y, 1)
    chunk = st.t ÷ c.check
    temp = Float32(current_temp(st))
    moves_kernel!(st.backend)(st.y, st.G, st.flag, st.E, st.found, st.ycert, st.freelist, st.fmask, st.nfree,
                              st.nbr, st.R, st.Bc, temp, UInt64(c.seed) * UInt64(1_000_003) + UInt64(1), chunk,
                              c.check, st.t, st.thr, st.tauTol, st.D, c.focused; ndrange=(H,))
    st.t += c.check
    exact_refresh!(st)
    nA, C = length(st.act), c.C
    rightd = KA.allocate(st.backend, Bool, H)
    tail_kernel!(st.backend)(rightd, st.y, st.tgt; ndrange=(H,))
    right = reshape(Array(rightd), C, nA)
    E = reshape(Array(st.E), C, nA)
    found = reshape(Array(st.found), C, nA)
    cert = nothing
    ych = nothing
    for j in 1:nA
        p = st.act[j]
        am = argmin(@view E[:, j])                  # lowest-energy chain at this check
        if E[am, j] < st.bestE[p]
            st.bestE[p] = E[am, j]
            st.bestok[p] = right[am, j]
        end
        fu = [f >= 0 ? f : typemax(Int) for f in @view found[:, j]]
        first, fc = findmin(fu)
        if first < typemax(Int)
            if cert === nothing
                ych = Array(st.ycert)
                cert = ych .== Array(st.tgt)
            end
            st.boards[:, p] = ych[(j - 1) * C + fc, :]
            st.ok[p] = all(@view cert[(j - 1) * C + fc, :])
            st.stop_t[p] = first
            st.stopped[p] = true
        end
    end
    if mean(st.stopped[st.act]) > 0.25
        compact!(st)
    end
    return st
end

done(st::SudokuState) = st.t >= st.T_cap || isempty(st.act)

"""
    run_search!(st; on_check=nothing, log_every=1<<20) -> NamedTuple

Run checks until every puzzle has stopped or the move limit is reached. Returns per-puzzle `flops`, `solved`
(the returned board equals the solution), `stopped` and `boards` ((81, q): the board at the stop), and the scalars `moves`, `T_cap`, `fl_move`, `seconds`.
"""
function run_search!(st::SudokuState; on_check=nothing, log_every::Int=1 << 20)
    t0 = time()
    while !done(st)
        step_check!(st)
        st.elapsed = time() - t0
        on_check === nothing || on_check(st)
        if st.t % log_every == 0
            println("  t $(st.t): active $(length(st.act)) / $(st.nq)  $(round(st.elapsed; digits=1)) s")
        end
    end
    KA.synchronize(st.backend)
    steps = [st.stopped[p] ? st.stop_t[p] : st.t for p in 1:st.nq]
    flops = steps .* st.fl_move .* st.cfg.C
    solved = [st.stopped[p] ? st.ok[p] : st.bestok[p] for p in 1:st.nq]
    return (; flops, solved, boards=st.boards, stopped=copy(st.stopped), moves=st.t, T_cap=st.T_cap, fl_move=st.fl_move,
            seconds=round(st.elapsed; digits=1))
end

"""
    summarize_search(res) -> NamedTuple

The summary of a `run_search!` result: puzzles, solved, stopped, wrong stops (stopped on a board that is not the
solution), budget failures (never stopped) and the mean / median / p99 / p99.9 / max operation count.
"""
function summarize_search(res)
    fl = res.flops
    sv, st = res.solved, res.stopped
    q = p -> quantile(fl, p)
    return (; n=length(fl), solved=count(sv), stopped=count(st), wrong_stops=count(st .& .!sv),
            budget_failures=count(.!st), unstopped_but_right=count(.!st .& sv),
            mean_flop=mean(fl), median_flop=q(0.5), p99_flop=q(0.99), p999_flop=q(0.999), max_flop=maximum(fl))
end
