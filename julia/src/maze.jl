"""
Maze-Unique: data, the free-kernel window energy, its pseudolikelihood fit and focused Gibbs at T = 0.
(Port of `cram/cram_maze.py` `CRAMMazeFreeEnergy`, `cram/maze_unique.py` `pl_loss`/`gibbs` and `experiments/maze_unique.py`
`train`; read those docstrings for the method.)

A maze is a 30 x 30 grid. Each cell has a two-state answer (1 = off, 2 = on); walls are clamped off, S and G on, and
the open cells are free. Tokens: 0 wall, 1 open, 2 S, 3 G. The energy, with a free 2 x 2 table T_d for each of the
`half_offsets(window)` offsets d (4 at window 1) and a bias b (2) at the open cells:

    E(s) = sum_i sum_d s_i' T_d s_(i+d)  -  sum_(open i) b . s_i,        18 parameters at window 1.

The kernel W[a, c, dr + w + 1, dc + w + 1] holds T_d at d and T_d' at -d, so that the current (dE/ds_i) is the
cross-correlation  g[i, a] = sum_(d, c) W[a, c, d] s[i + d, c] - [i open] b[a].

Arrays are (b, h, w) or (b, h, w, a) with the maze index first.
"""

const SIDE = 30
const WALL, OPEN, S_TOK, G_TOK = 0, 1, 2, 3

"The settings of one fit. The defaults are the paper's recipe (`maze_unique.py train --kernel free --opt sgd ...`)."
Base.@kwdef struct MazeFit
    window::Int = 1
    updates::Int = 20
    batch::Int = 64
    lr::Float32 = 1f0
    momentum::Float32 = 0.5f0
    cosine::Bool = true
    l1::Float32 = 0f0
    seed::Int = 0
end

# ------------------------------------------------------------------------------------------ data
const MAZE_SHA256 = Dict(
    "train/all__inputs.npy" => "2922455815232dcb636ee45f335e7ce834aa45d4fab743b96ac97c17284ca7e2",
    "train/all__labels.npy" => "6b1a99761606b78f85fe43085b158457f22a3d6274b1e09f12f7b16814fdb5e4",
    "test/all__inputs.npy" => "c501b3f75ec018e27fd6d00534b6738ebcc555da50536909e530787d16b1ce0f",
    "test/all__labels.npy" => "20b21168459847fb260d986394098addf7cca94becc7e682dcb358967d5993dc")

"""
    dev_split_indices(path) -> (train, dev)

The 1-based indices of the 900 training and 100 development mazes (`train900`, `dev100`). numpy's permutation of the
Python code cannot be redrawn here, so `scripts/export_dev_split.py` writes them to an `.npz` (keys `train`, `dev`,
0-based) that this reads.
"""
function dev_split_indices(path::AbstractString)
    d = NPZ.npzread(path)
    return Int.(vec(d["train"])) .+ 1, Int.(vec(d["dev"])) .+ 1
end

"""
    load_maze(dir, split; verify=true, dev_split=nothing) -> (tok, target, free)

Read `<dir>/{train,test}/all__{inputs,labels}.npy` (the files of `scripts/prepare_data.py maze-unique`, under
`data/eqr/maze-30x30-unique-1k`). `split` is "train", "test", "train900" or "dev100" (these two need `dev_split`, the
path of the `.npz` of `dev_split_indices`). With `verify` the SHA-256 of each file is checked against the pinned one.
Returns arrays of size (n, 30, 30): `tok` tokens 0-3, `target` 0/1 (1 on the path and at S and G), `free` (open cells).
"""
function load_maze(dir::AbstractString, split::AbstractString; verify::Bool=true, dev_split=nothing)
    base = split == "test" ? "test" : "train"
    read1(rel) = begin
        path = joinpath(dir, rel)
        if verify
            h = bytes2hex(open(sha256, path))
            h == MAZE_SHA256[rel] || error("$path: sha256 $h is not the pinned file")
        end
        as_cells_by_items(NPZ.npzread(path), SIDE * SIDE)
    end
    X = Int.(read1("$base/all__inputs.npy"))
    Y = Int.(read1("$base/all__labels.npy"))
    if split in ("train900", "dev100")
        dev_split === nothing && error("split $split needs `dev_split` (see dev_split_indices)")
        tr, dv = dev_split_indices(dev_split)
        idx = split == "train900" ? tr : dv
        X, Y = X[:, idx], Y[:, idx]
    end
    return maze_arrays(X, Y)
end

"From file arrays X (inputs 1 wall, 2 open, 3 S, 4 G) and Y (labels, 5 on the path), each (900, n): (tok, target, free)."
function maze_arrays(X::AbstractMatrix, Y::AbstractMatrix)
    tok = X .- 1
    target = Int.((Y .== 5) .| (X .== 3) .| (X .== 4))
    to3(a) = permutedims(reshape(a, SIDE, SIDE, :), (3, 2, 1))   # cell = row * 30 + col, row-major -> [maze, row, col]
    t3 = to3(tok)
    return Int32.(t3), Int32.(to3(target)), t3 .== OPEN
end

# ------------------------------------------------------------------------------------------ the model
"The offsets (dr, dc) with dr > 0, or dr = 0 and dc > 0, inside +-window: one per direction of a cell pair."
half_offsets(window) = [(dr, dc) for dr in 0:window for dc in -window:window if dr > 0 || dc > 0]

"""
    maze_kernel(T, window) -> Array{Float32,4} (2, 2, 2w+1, 2w+1)

W[a, c, dr + w + 1, dc + w + 1] = T_d[a, c] at the offset d of `half_offsets`, and T_d[c, a] at -d.
"""
function maze_kernel(T::AbstractArray{<:Real,3}, window::Int)
    k = 2window + 1
    W = zeros(Float32, 2, 2, k, k)
    for (t, (dr, dc)) in enumerate(half_offsets(window))
        W[:, :, window + dr + 1, window + dc + 1] = T[t, :, :]
        W[:, :, window - dr + 1, window - dc + 1] = transpose(T[t, :, :])
    end
    return W
end

"Fold the gradient of the kernel `gW` into the gradient of the tables T (inverse of the layout of `maze_kernel`)."
function fold_kernel_grad(gW::AbstractArray, window::Int)
    offs = half_offsets(window)
    gT = zeros(Float32, length(offs), 2, 2)
    for (t, (dr, dc)) in enumerate(offs)
        gT[t, :, :] = gW[:, :, window + dr + 1, window + dc + 1] .+ transpose(gW[:, :, window - dr + 1, window - dc + 1])
    end
    return gT
end

# ------------------------------------------------------------------------------------------ kernels
# state s[b, i, j] in {1, 2}; g[b, i, j, a] = sum_(d, c) W[a, c, d] [s[i + d] == c] - open * bias[a]
@kernel function current_kernel!(g, @Const(state), @Const(W), @Const(bias), @Const(free), w::Int)
    b, i, j = @index(Global, NTuple)
    H = size(state, 2)
    Wd = size(state, 3)
    g1 = 0.0f0
    g2 = 0.0f0
    for dr in -w:w, dc in -w:w
        ii = i + dr
        jj = j + dc
        if 1 <= ii <= H && 1 <= jj <= Wd
            c = Int(state[b, ii, jj])
            g1 += W[1, c, dr + w + 1, dc + w + 1]
            g2 += W[2, c, dr + w + 1, dc + w + 1]
        end
    end
    if free[b, i, j]
        g1 -= bias[1]
        g2 -= bias[2]
    end
    g[b, i, j, 1] = g1
    g[b, i, j, 2] = g2
end

# r = free * (onehot(y) - softmax(-g)) / F, the derivative of the loss with respect to g; nll = -log softmax(-g)[y]
@kernel function maze_resid_kernel!(r, nll, @Const(g), @Const(state), @Const(free), invF)
    b, i, j = @index(Global, NTuple)
    g1 = g[b, i, j, 1]
    g2 = g[b, i, j, 2]
    mn = min(g1, g2)
    z = exp(-(g1 - mn)) + exp(-(g2 - mn))
    y = state[b, i, j]
    f = free[b, i, j] ? 1.0f0 : 0.0f0
    p1 = exp(-(g1 - mn)) / z
    p2 = exp(-(g2 - mn)) / z
    r[b, i, j, 1] = f * (ifelse(y == 1, 1.0f0, 0.0f0) - p1) * invF
    r[b, i, j, 2] = f * (ifelse(y == 2, 1.0f0, 0.0f0) - p2) * invF
    nll[b, i, j] = f * (ifelse(y == 1, g1, g2) - mn + log(z))
end

# gW[a, c, dr, dc] = sum_(b, i, j) r[b, i, j, a] [state[b, i + dr, j + dc] == c]
@kernel function maze_gradw_kernel!(gW, @Const(r), @Const(state), w::Int)
    a, c, kr, kc = @index(Global, NTuple)
    dr = kr - w - 1
    dc = kc - w - 1
    B = size(state, 1)
    H = size(state, 2)
    Wd = size(state, 3)
    acc = 0.0f0
    for b in 1:B, i in 1:H, j in 1:Wd
        ii = i + dr
        jj = j + dc
        if 1 <= ii <= H && 1 <= jj <= Wd && state[b, ii, jj] == c
            acc += r[b, i, j, a]
        end
    end
    gW[a, c, kr, kc] = acc
end

"""
    maze_pl_loss(T, bvec, window, state, free, backend) -> (loss, gT, gb)

The pseudolikelihood loss at the labeled board `state` (b, h, w) of states 1/2, its gradient in the tables `T`
(`half_offsets` order, size (nt, 2, 2)) and in the bias `bvec` (2). The gradient is written out by hand.
"""
function maze_pl_loss(T, bvec, window::Int, state, free, backend)
    b, H, Wd = size(state)
    W = todevice(backend, maze_kernel(T, window))
    bias = todevice(backend, Float32.(bvec))
    g = KA.allocate(backend, Float32, b, H, Wd, 2)
    r = KA.allocate(backend, Float32, b, H, Wd, 2)
    nll = KA.allocate(backend, Float32, b, H, Wd)
    k = 2window + 1
    gW = KA.allocate(backend, Float32, 2, 2, k, k)
    invF = 1.0f0 / Float32(sum(free))
    current_kernel!(backend)(g, state, W, bias, free, window; ndrange=(b, H, Wd))
    maze_resid_kernel!(backend)(r, nll, g, state, free, invF; ndrange=(b, H, Wd))
    maze_gradw_kernel!(backend)(gW, r, state, window; ndrange=(2, 2, k, k))
    gbias = -vec(Array(sum(r; dims=(1, 2, 3))))     # the bias enters the current as -b at open cells
    loss = Float64(sum(nll)) * invF
    return loss, fold_kernel_grad(Array(gW), window), Float32.(gbias)
end

# ------------------------------------------------------------------------------------------ the fit
"""
    batch_indices(rng, n, bs, count) -> Vector of `count` index vectors of length bs

An endless stream cut at `count`: each pass draws a new permutation of 1:n and yields its consecutive blocks of `bs`
(a last partial block is dropped), as `batches` in experiments/maze_unique.py.
"""
function batch_indices(rng, n::Int, bs::Int, count::Int)
    out = Vector{Vector{Int}}()
    while length(out) < count
        order = randperm(rng, n)
        for lo in 1:bs:n-bs+1
            push!(out, order[lo:lo+bs-1])
            length(out) == count && break
        end
    end
    return out
end

"""
    fit_maze(cfg, tok, target, free; backend=CPU()) -> (T, b, info)

Fit the tables and the bias by pseudolikelihood: `cfg.updates` updates of SGD with momentum on batches of
`cfg.batch` mazes (a fresh permutation of the mazes per pass, blocks in order, a last partial block dropped), the
learning rate lr_k = lr (1 + cos(pi k / updates)) / 2 when `cfg.cosine`, and a proximal L1 step when `cfg.l1 > 0`.
T and b start at zero. `tok`, `target` and `free` are the (n, 30, 30) arrays of `load_maze`. No search runs and
nothing is differentiated through one.
"""
function fit_maze(cfg::MazeFit, tok, target, free; backend=CPU(), verbose=false)
    n = size(tok, 1)
    state_all = todevice(backend, Int32.(target) .+ Int32(1))   # labeled answers as states 1 / 2
    free_all = todevice(backend, free)
    bs = min(cfg.batch, n)
    rng = Xoshiro(cfg.seed)
    nt = length(half_offsets(cfg.window))
    T = zeros(Float32, nt, 2, 2)
    bvec = zeros(Float32, 2)
    bufT = zero(T)
    bufb = zero(bvec)
    losses = Float64[]
    batches = batch_indices(rng, n, bs, cfg.updates)
    KA.synchronize(backend)
    t0 = time()
    for k in 0:cfg.updates-1
        idx = todevice(backend, batches[k+1])
        loss, gT, gb = maze_pl_loss(T, bvec, cfg.window, state_all[idx, :, :], free_all[idx, :, :], backend)
        lr = cfg.cosine ? cfg.lr * 0.5f0 * (1 + cos(Float32(pi) * k / cfg.updates)) : cfg.lr
        @. bufT = cfg.momentum * bufT + gT
        @. bufb = cfg.momentum * bufb + gb
        @. T -= lr * bufT
        @. bvec -= lr * bufb
        if cfg.l1 > 0
            @. T = softthr(T, lr * cfg.l1)
            @. bvec = softthr(bvec, lr * cfg.l1)
        end
        push!(losses, loss)
        verbose && println("update $(k + 1)/$(cfg.updates)  loss $loss")
    end
    KA.synchronize(backend)
    return T, bvec, (; loop_s=time() - t0, loss=losses)
end

# ------------------------------------------------------------------------------------------ focused Gibbs
# One work-item per maze. board[b, i, j] in {1, 2}; g the current at the board, kept exact by the moved cell's change.
@kernel function maze_gibbs_kernel!(board, g, moves, @Const(free), @Const(W), seed::UInt64,
                                    w::Int, max_moves::Int, T::Float32, theta::Float32)
    b = @index(Global)
    H = size(board, 2)
    Wd = size(board, 3)
    nmv = 0
    for m in 1:max_moves
        # the cells whose answer is above their lowest-energy answer by more than theta
        cnt = 0
        for i in 1:H, j in 1:Wd
            if free[b, i, j]
                gy = g[b, i, j, Int(board[b, i, j])]
                cnt += (gy - min(g[b, i, j, 1], g[b, i, j, 2])) > theta
            end
        end
        cnt == 0 && break
        pick = min(floor(Int, urand(seed, b, m, 0) * cnt), cnt - 1)
        ci = 1
        cj = 1
        seen = 0
        found = false
        for i in 1:H
            for j in 1:Wd
                if free[b, i, j]
                    gy = g[b, i, j, Int(board[b, i, j])]
                    if (gy - min(g[b, i, j, 1], g[b, i, j, 2])) > theta
                        if seen == pick
                            ci = i
                            cj = j
                            found = true
                            break
                        end
                        seen += 1
                    end
                end
            end
            found && break
        end
        g1 = g[b, ci, cj, 1]
        g2 = g[b, ci, cj, 2]
        new = 1
        if T > 0
            p2 = 1.0f0 / (1.0f0 + exp((g2 - g1) / T))   # softmax(-g / T) of state 2
            new = urand(seed, b, m, 1) < p2 ? 2 : 1
        else
            new = g2 < g1 ? 2 : 1
        end
        old = Int(board[b, ci, cj])
        if new != old
            for dr in -w:w, dc in -w:w
                (dr == 0 && dc == 0) && continue
                pi_ = ci + dr
                pj = cj + dc
                if 1 <= pi_ <= H && 1 <= pj <= Wd
                    # the field at q + o changes by W[:, new, -o] - W[:, old, -o]
                    g[b, pi_, pj, 1] += W[1, new, -dr + w + 1, -dc + w + 1] - W[1, old, -dr + w + 1, -dc + w + 1]
                    g[b, pi_, pj, 2] += W[2, new, -dr + w + 1, -dc + w + 1] - W[2, old, -dr + w + 1, -dc + w + 1]
                end
            end
            board[b, ci, cj] = Int32(new)
        end
        nmv += 1
    end
    moves[b] = nmv
end

"""
    gibbs_maze(T, bvec, window, tok, target, free; max_moves=20000, temperature=0, theta=0, seed=0, backend=CPU())

Focused Gibbs from the board with every open cell on. Each move redraws one free cell, chosen uniformly among those
whose answer is above their lowest-energy answer by more than `theta`, to its lowest-energy answer (temperature 0) or
from the heat bath. A maze stops when no cell disagrees. Returns per-maze `moves`, `right` (every free cell right),
`stopped` and `pred` (the final board, states 1/2).
"""
function gibbs_maze(T, bvec, window::Int, tok, target, free; max_moves::Int=20000, temperature::Real=0,
                    theta::Real=0, seed::Integer=0, backend=CPU())
    b, H, Wd = size(tok)
    Wk = todevice(backend, maze_kernel(T, window))
    bias = todevice(backend, Float32.(bvec))
    freed = todevice(backend, free)
    tgt = todevice(backend, Int32.(target) .+ Int32(1))
    board = ifelse.(free, Int32(2), Int32.(target) .+ Int32(1))
    boardd = todevice(backend, board)
    g = KA.allocate(backend, Float32, b, H, Wd, 2)
    current_kernel!(backend)(g, boardd, Wk, bias, freed, window; ndrange=(b, H, Wd))
    moves = KA.zeros(backend, Int, b)
    maze_gibbs_kernel!(backend)(boardd, g, moves, freed, Wk, UInt64(seed) + UInt64(1), window, max_moves,
                                Float32(temperature), Float32(theta); ndrange=(b,))
    KA.synchronize(backend)
    pred = Array(boardd)
    gh = Array(g)
    mv = Array(moves)
    freeh = free
    tgth = Array(tgt)
    right = [all(((pred[m, :, :] .== tgth[m, :, :]) .| .!freeh[m, :, :])) for m in 1:b]
    stopped = [!any(freeh[m, i, j] && (gh[m, i, j, pred[m, i, j]] - min(gh[m, i, j, 1], gh[m, i, j, 2])) > theta
                    for i in 1:H, j in 1:Wd) for m in 1:b]
    return (; moves=mv, right, stopped, pred)
end

"Operation estimate of one current over the grid: 2 * 2 * 2 * (2w+1)^2 per cell."
maze_flop_step(window; H=SIDE, Wd=SIDE) = 2 * 2 * 2 * (2window + 1)^2 * H * Wd

"Focused Gibbs: one full current to start, then per move 4 ((2w+1)^2 - 1) + 2 n (the field change and the focus)."
maze_gibbs_flop(window, moves; n=SIDE * SIDE) = maze_flop_step(window) .+ moves .* (4 * ((2window + 1)^2 - 1) + 2n)
