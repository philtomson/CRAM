"""
Maze-Hard: the Maze-Unique energy with one hidden layer on the open cells (the paper's `cram-latent-zmu` row).
(Port of `cram/cram_maze_hard_graph.py` `GraphLatentEnergyMU`, `cram/maze_h3.py` `descend` and
`experiments/maze_hard_latent.py` `fit_recipe` / `evaluate`; read those docstrings for the method. Only the paper's
recipe is ported: shared mass m = e^mu, source at G, diagonal 4 + m, attention coupling, answers `mu`, loss `pl`.)

A maze is H x W (30 x 30) cells, tokens 0 wall, 1 open, 2 S, 3 G. Cells are numbered row-major, c = (i - 1) W + j, and
the arrays are (b, c) or (b, c, k) with the maze index b first, so that neighbouring work-items read neighbouring memory.

Hidden layer. One z_i >= 0 per open cell with E_z = 1/2 z'A z - c'z, A = (4 + m) I - Adj (Adj: the 4-neighbour adjacency of
the open cells), c = 1 at G. It is stored as psi = -log z and settled by the Jacobi update
    psi_i <- log(4 + m) - log( sum_(j ~ i) e^(-psi_j) + c_i )
from psi = +inf, tested every 8 steps (no cell moved by more than 1e-6 (1 + |psi|)), at most 4,000 steps.
Attention. a_id = softmax_d(beta_d - psi_(i+d)) over the window {self, up, left, right, down} (offsets in this order);
a neighbour with psi = +inf is masked, and a window with every psi = +inf attends by beta alone.
Answer energy. p_i in [0, 1]; walls clamped to 0, S and G to 1; s_i = (1 - p_i, p_i):
    E = sum_i sum_(d in 4 half offsets) s_i' T_d s_(i+d) - sum_(free i) b's_i - sum_i sum_d kappa_d a_id p_i p_(i+d) + entropy.
Parameters (29): mu (1), beta (5), kappa (5), b (2), T (4, 2, 2), stored in this order in one vector.
Training. Adam (lr 0.1, 4,000 updates of 64 mazes drawn with replacement) on the pseudolikelihood of the free cells. The
gradient to the hidden layer is the adjoint at the fixed point: v = r + J'v (r the gradient of the loss in psi), then
d loss / d mu = e^mu / (4 + e^mu) sum_i v_i. Nothing is differentiated through the relaxation, and the gradient of every
other parameter is written out by hand (checked against finite differences of a dense Float64 reference in the tests).
Inference. Settle, attention once, then the damped descent u <- u + 0.2 (field(sigmoid(u)) - u) from u = 3, tested every
16 steps for a rounded board with no improving single flip, at most 2,048 steps.
"""

const MH_N = 29                       # parameters
const MH_DI = (0, -1, 0, 0, 1)        # attention window: self, up, left, right, down
const MH_DJ = (0, 0, -1, 1, 0)
const MH_HDR = (0, 1, 1, 1)           # half offsets of the 3 x 3 window (cram_maze.half_offsets(1))
const MH_HDC = (1, -1, 0, 1)
const MH_BIG = 1.0f4                  # the field of a clamped cell: its answer never moves

"The settings of one fit. The defaults are the paper's recipe (`recipes/maze-hard-latent.json`)."
Base.@kwdef struct MazeHardFit
    updates::Int = 4000
    batch::Int = 64
    lr::Float32 = 0.1f0
    mass0::Float32 = Float32(4 * exp(4))
    seed::Int = 0
    settle_tol::Float32 = 1f-6
    adjoint_tol::Float32 = 1f-6
end

"The initial parameter vector: mu = log(mass0), everything else 0."
mh_init(cfg::MazeHardFit) = (p = zeros(Float32, MH_N); p[1] = log(cfg.mass0); p)

mh_T(p) = reshape(view(p, 14:29), 4, 2, 2)

"""
    mh_prm(p) -> Vector{Float32} of 22

What the kernels read: the tables of the pair term as differences, A1[t, c] = T_t[2, c] - T_t[1, c] (the neighbour at +d_t)
and A2[t, c] = T_t[c, 2] - T_t[c, 1] (the neighbour at -d_t), flattened (t, c) at 1:8 and 9:16; kappa at 17:21; b_on - b_off at 22.
"""
function mh_prm(p::AbstractVector{<:Real})
    T = mh_T(p)
    prm = zeros(Float32, 22)
    for t in 1:4, c in 1:2
        prm[(t-1)*2+c] = T[t, 2, c] - T[t, 1, c]
        prm[8+(t-1)*2+c] = T[t, c, 2] - T[t, c, 1]
    end
    prm[17:21] .= p[7:11]
    prm[22] = p[13] - p[12]
    return prm
end

mh_logdiag(mu::Real) = Float32(log(4 + exp(Float64(mu))))   # log(4 + m), m = e^mu

# ------------------------------------------------------------------------------------------ data
"""
    load_maze_hard(dir, split; dev_split=nothing) -> (tok, path)

Read `<dir>/julia-{train,test}.npz` (written by `julia/scripts/export_maze_hard.py` from the files of
`scripts/prepare_data.py maze-hard`). `split` is "train", "test", "train900" or "dev100"; the last two need `dev_split`, the
path of `julia-dev-split.npz`. Returns `tok` (n, 900) Int8 (0 wall, 1 open, 2 S, 3 G) and `path` (n, 900) Float32 (1 on the
labeled path, S and G included).
"""
function load_maze_hard(dir::AbstractString, split::AbstractString; dev_split=nothing)
    file = split in ("train", "train900", "dev100") ? "train" : split
    d = NPZ.npzread(joinpath(dir, "julia-$file.npz"))
    tok = Int8.(as_cells_by_items(d["tok"], 900) |> permutedims)
    path = Float32.(as_cells_by_items(d["path"], 900) |> permutedims)
    if split in ("train900", "dev100")
        dev_split === nothing && error("split $split needs dev_split (the path of julia-dev-split.npz)")
        s = NPZ.npzread(dev_split)
        idx = Int.(vec(s[split == "train900" ? "fit" : "dev"])) .+ 1
        return tok[idx, :], path[idx, :]
    end
    return tok, path
end

# ------------------------------------------------------------------------------------------ helpers
# the cell at offset (dr, dc) from cell c, or 0 beyond the grid
@inline function mh_nb(c::Int, dr::Int, dc::Int, H::Int, W::Int)
    i, j = divrem(c - 1, W)
    ni = i + dr
    nj = j + dc
    return (0 <= ni < H && 0 <= nj < W) ? ni * W + nj + 1 : 0
end

# The terms of the answer energy at cell c for the answers S (b, cell) (givens already clamped):
# dconv = (conv_on - conv_off) of the pair term, out and inn = the gated links that start and end at c, sf = the self link.
@inline function mh_terms(S, a, prm, b::Int, c::Int, H::Int, W::Int)
    dconv = 0.0f0
    for t in 1:4
        dr = MH_HDR[t]
        dc = MH_HDC[t]
        p = mh_nb(c, dr, dc, H, W)
        if p > 0
            s1 = S[b, p]
            dconv += prm[(t-1)*2+1] * (1.0f0 - s1) + prm[(t-1)*2+2] * s1
        end
        q = mh_nb(c, -dr, -dc, H, W)
        if q > 0
            s1 = S[b, q]
            dconv += prm[8+(t-1)*2+1] * (1.0f0 - s1) + prm[8+(t-1)*2+2] * s1
        end
    end
    out = 0.0f0
    inn = 0.0f0
    for k in 2:5
        di = MH_DI[k]
        dj = MH_DJ[k]
        p = mh_nb(c, di, dj, H, W)
        if p > 0
            out += prm[16+k] * a[b, c, k] * S[b, p]
        end
        q = mh_nb(c, -di, -dj, H, W)
        if q > 0
            inn += prm[16+k] * a[b, q, k] * S[b, q]
        end
    end
    sf = prm[17] * a[b, c, 1]
    return dconv, out, inn, sf
end

# ------------------------------------------------------------------------------------------ the hidden layer
# One work-item settles one maze. PS (b, cell, 2) holds the two Jacobi buffers; the result goes to PSI (b, cell).
@kernel function mh_settle_kernel!(PSI, PS, steps, @Const(tok), L::Float32, tol::Float32, maxsteps::Int, check::Int, H::Int, W::Int)
    b = @index(Global)
    n = H * W
    for c in 1:n
        PS[b, c, 1] = Inf32
    end
    t = 0
    dst = 2
    done = maxsteps
    while t < maxsteps
        t += 1
        src = 1 + ((t - 1) & 1)
        dst = 3 - src
        allok = true
        testing = t % check == 0
        for c in 1:n
            tk = tok[b, c]
            nw = Inf32
            if tk != 0
                mx = tk == 3 ? 0.0f0 : -Inf32
                for k in 2:5
                    p = mh_nb(c, MH_DI[k], MH_DJ[k], H, W)
                    if p > 0 && tok[b, p] != 0
                        mx = max(mx, -PS[b, p, src])
                    end
                end
                if mx != -Inf32
                    ssum = tk == 3 ? exp(0.0f0 - mx) : 0.0f0
                    for k in 2:5
                        p = mh_nb(c, MH_DI[k], MH_DJ[k], H, W)
                        if p > 0 && tok[b, p] != 0
                            ssum += exp(-PS[b, p, src] - mx)
                        end
                    end
                    nw = L - (mx + log(ssum))
                end
            end
            PS[b, c, dst] = nw
            if testing
                old = PS[b, c, src]
                allok &= (nw == old) || (abs(nw - old) <= tol * (1.0f0 + abs(nw)))
            end
        end
        if testing && allok
            done = t
            break
        end
    end
    steps[b] = done
    for c in 1:n
        PSI[b, c] = PS[b, c, dst]
    end
end

"""
    mh_settle(backend, tok, mu; tol=1f-6, check=8, maxsteps=4000) -> (psi, steps)

Settle the hidden layer of every maze of `tok` (b, 900) on the device. `psi` (b, 900) is +Inf at walls and at open
cells that no G reaches; `steps` (b,) is the step of the first passing test.
"""
function mh_settle(backend, tok, mu::Real; tol::Float32=1f-6, check::Int=8, maxsteps::Int=4000, H::Int=30, W::Int=30)
    B = size(tok, 1)
    PSI = KA.allocate(backend, Float32, B, H * W)
    PS = KA.allocate(backend, Float32, B, H * W, 2)
    steps = KA.allocate(backend, Int32, B)
    mh_settle_kernel!(backend)(PSI, PS, steps, tok, mh_logdiag(mu), tol, maxsteps, check, H, W; ndrange=B)
    return PSI, steps
end

# The adjoint v = r + J'v by the same relaxation, with the shares P(m <- i) = exp(psi_m - psi_i - log(4 + m)); vsum[b] = sum_i v_i.
@kernel function mh_adjoint_kernel!(vsum, steps, V, @Const(PSI), @Const(R), L::Float32, tol::Float32, maxsteps::Int, check::Int, H::Int, W::Int)
    b = @index(Global)
    n = H * W
    for c in 1:n
        V[b, c, 1] = R[b, c]
    end
    t = 0
    dst = 2
    while t < maxsteps
        t += 1
        src = 1 + ((t - 1) & 1)
        dst = 3 - src
        maxd = 0.0f0
        maxn = 0.0f0
        testing = t % check == 0
        for c in 1:n
            psi_i = PSI[b, c]
            nw = 0.0f0
            if isfinite(psi_i)
                nw = R[b, c]
                for k in 2:5
                    m = mh_nb(c, MH_DI[k], MH_DJ[k], H, W)
                    if m > 0
                        psi_m = PSI[b, m]
                        if isfinite(psi_m)
                            nw += exp(psi_m - psi_i - L) * V[b, m, src]
                        end
                    end
                end
            end
            V[b, c, dst] = nw
            if testing
                maxd = max(maxd, abs(nw - V[b, c, src]))
                maxn = max(maxn, abs(nw))
            end
        end
        if testing && maxd <= tol * (1.0f0 + maxn)
            break
        end
    end
    steps[b] = t
    s = 0.0f0
    for c in 1:n
        if isfinite(PSI[b, c])
            s += V[b, c, dst]
        end
    end
    vsum[b] = s
end

# ------------------------------------------------------------------------------------------ the attention
@kernel function mh_attention_kernel!(A, @Const(PSI), @Const(beta), H::Int, W::Int)
    b, c = @index(Global, NTuple)
    anyl = false
    for k in 1:5
        p = mh_nb(c, MH_DI[k], MH_DJ[k], H, W)
        if p > 0 && isfinite(PSI[b, p])
            anyl = true
        end
    end
    mx = -Inf32
    for k in 1:5
        p = mh_nb(c, MH_DI[k], MH_DJ[k], H, W)
        s = -Inf32
        if p > 0
            if anyl
                psi = PSI[b, p]
                s = isfinite(psi) ? beta[k] - psi : -Inf32
            else
                s = beta[k]
            end
        end
        A[b, c, k] = s
        mx = max(mx, s)
    end
    z = 0.0f0
    for k in 1:5
        e = exp(A[b, c, k] - mx)
        A[b, c, k] = e
        z += e
    end
    for k in 1:5
        A[b, c, k] = A[b, c, k] / z
    end
end

"The couplings a (b, 900, 5) of every cell: the softmax of beta_d - psi over the window, with +Inf neighbours masked."
function mh_attention(backend, PSI, beta; H::Int=30, W::Int=30)
    B = size(PSI, 1)
    A = KA.allocate(backend, Float32, B, H * W, 5)
    mh_attention_kernel!(backend)(A, PSI, beta, H, W; ndrange=(B, H * W))
    return A
end

# ------------------------------------------------------------------------------------------ loss and gradient
# One work-item per maze. part[b, :] = [loss sum, wsum, dA1 (8), dA2 (8), dkappa (5), dbeta (5)]; R (b, cell) is the gradient
# of the loss in psi (0 at cells with psi = +Inf). Wsc and DS are scratch.
@kernel function mh_grad_kernel!(part, R, Wsc, DS, @Const(A), @Const(PSI), @Const(tok), @Const(Y), @Const(prm), invN::Float32, H::Int, W::Int)
    b = @index(Global)
    n = H * W
    for q in 1:28
        part[b, q] = 0.0f0
    end
    bdiff = prm[22]
    # phase 1: the pseudolikelihood of every free cell and the gradients that need only its residual w = dL/dd * (1 - 2y)
    for c in 1:n
        Wsc[b, c] = 0.0f0
        if tok[b, c] == 1
            y = Y[b, c]
            dconv, out, inn, sf = mh_terms(Y, A, prm, b, c, H, W)
            dl = 1.0f0 - 2.0f0 * y
            d = dl * (dconv - bdiff) - dl * (out + inn + sf)
            part[b, 1] += d > 0 ? log1p(exp(-d)) : (-d + log1p(exp(d)))
            qd = 1.0f0 / (1.0f0 + exp(d))                 # sigmoid(-d)
            w = -qd * invN * dl
            Wsc[b, c] = w
            part[b, 2] += w
            for t in 1:4
                p = mh_nb(c, MH_HDR[t], MH_HDC[t], H, W)
                if p > 0
                    s1 = Y[b, p]
                    part[b, 2+(t-1)*2+1] += w * (1.0f0 - s1)
                    part[b, 2+(t-1)*2+2] += w * s1
                end
                q = mh_nb(c, -MH_HDR[t], -MH_HDC[t], H, W)
                if q > 0
                    s1 = Y[b, q]
                    part[b, 10+(t-1)*2+1] += w * (1.0f0 - s1)
                    part[b, 10+(t-1)*2+2] += w * s1
                end
            end
        end
    end
    # phase 2: the gradient in kappa, beta and (through the softmax) the scores; e = dL/d(out + inn + sf) = -w
    for j in 1:n
        e_j = -Wsc[b, j]
        y_j = Y[b, j]
        sdot = 0.0f0
        for k in 1:5
            tk = e_j
            if k > 1
                p = mh_nb(j, MH_DI[k], MH_DJ[k], H, W)
                tk = p > 0 ? e_j * Y[b, p] - Wsc[b, p] * y_j : 0.0f0
            end
            a = A[b, j, k]
            part[b, 18+k] += a * tk
            DS[b, j, k] = prm[16+k] * tk          # da, turned into ds below
            sdot += a * prm[16+k] * tk
        end
        for k in 1:5
            ds = A[b, j, k] * (DS[b, j, k] - sdot)
            DS[b, j, k] = ds
            part[b, 23+k] += ds
        end
    end
    # phase 3: the gradient in psi: psi_m enters the score of cell j = m - d_k, with sign -1
    for m in 1:n
        r = 0.0f0
        if isfinite(PSI[b, m])
            for k in 1:5
                j = mh_nb(m, -MH_DI[k], -MH_DJ[k], H, W)
                if j > 0
                    r -= DS[b, j, k]
                end
            end
        end
        R[b, m] = r
    end
end

"""
    mh_loss_grad(backend, p, tok, Y; tol, adjoint_tol, maxsteps, H, W) -> (loss, grad, info)

The pseudolikelihood loss of the free cells of the mazes `tok` (b, cells) with labels `Y` (b, cells; 0/1, S and G 1), and
its gradient in the 29 parameters `p`, by the adjoint at the fixed point. `info` holds the settle and adjoint step counts.
"""
function mh_loss_grad(backend, p::AbstractVector{<:Real}, tok, Y; tol::Float32=1f-6, adjoint_tol::Float32=1f-6, maxsteps::Int=4000,
                      H::Int=30, W::Int=30, psi_out=nothing)
    B = size(tok, 1)
    n = H * W
    nfree = count(==(1), Array(tok))
    invN = 1.0f0 / nfree
    prm = todevice(backend, mh_prm(p))
    beta = todevice(backend, Float32.(p[2:6]))
    PSI, sst = mh_settle(backend, tok, p[1]; tol, maxsteps, H, W)
    A = mh_attention(backend, PSI, beta; H, W)
    part = KA.allocate(backend, Float32, B, 28)
    R = KA.allocate(backend, Float32, B, n)
    Wsc = KA.allocate(backend, Float32, B, n)
    DS = KA.allocate(backend, Float32, B, n, 5)
    mh_grad_kernel!(backend)(part, R, Wsc, DS, A, PSI, tok, Y, prm, invN, H, W; ndrange=B)
    vsum = KA.allocate(backend, Float32, B)
    ast = KA.allocate(backend, Int32, B)
    V = KA.allocate(backend, Float32, B, n, 2)
    mh_adjoint_kernel!(backend)(vsum, ast, V, PSI, R, mh_logdiag(p[1]), adjoint_tol, maxsteps, 8, H, W; ndrange=B)
    KA.synchronize(backend)
    psi_out === nothing || copyto!(psi_out, PSI)
    P = Float64.(sum(Array(part); dims=1)[1, :])
    g = zeros(Float64, MH_N)
    m = exp(Float64(p[1]))
    g[1] = m / (4 + m) * sum(Float64.(Array(vsum)))
    g[7:11] .= P[19:23]
    g[2:6] .= P[24:28]
    wsum = P[2]
    g[12] = wsum         # d b_off
    g[13] = -wsum        # d b_on
    gT = reshape(view(g, 14:29), 4, 2, 2)
    for t in 1:4, c in 1:2
        a1 = P[2+(t-1)*2+c]
        a2 = P[10+(t-1)*2+c]
        gT[t, 2, c] += a1
        gT[t, 1, c] -= a1
        gT[t, c, 2] += a2
        gT[t, c, 1] -= a2
    end
    return P[1] * invN, g, (; settle_steps=Array(sst), adjoint_steps=Array(ast))
end

# ------------------------------------------------------------------------------------------ the fit
"Adam on the 29 parameters (as torch.optim.Adam with betas (0.9, 0.999) and eps 1e-8)."
mutable struct MhAdam
    m::Vector{Float32}
    v::Vector{Float32}
    t::Int
end
MhAdam(n) = MhAdam(zeros(Float32, n), zeros(Float32, n), 0)

function adam_step!(p, g, s::MhAdam, lr::Float32; b1=0.9f0, b2=0.999f0, eps=1f-8)
    s.t += 1
    @. s.m = b1 * s.m + (1 - b1) * g
    @. s.v = b2 * s.v + (1 - b2) * g * g
    c1 = 1 - b1^s.t
    c2 = 1 - b2^s.t
    @. p -= lr * (s.m / c1) / (sqrt(s.v / c2) + eps)
    return p
end

"""
    fit_maze_hard(cfg, tok, path; backend, verbose, log_every) -> (p, info)

Fit the 29 parameters on the mazes `tok` (n, 900) with labels `path` (n, 900): Adam on the pseudolikelihood of the free
cells, `cfg.updates` updates of `cfg.batch` mazes drawn with replacement (Julia's generator, seeded with `cfg.seed`).
`info` holds the loop time, the loss of every `log_every`-th update and the largest step counts.
"""
function fit_maze_hard(cfg::MazeHardFit, tok::AbstractMatrix, path::AbstractMatrix; backend=CPU(), verbose::Bool=false, log_every::Int=50)
    n = size(tok, 1)
    p = mh_init(cfg)
    opt = MhAdam(MH_N)
    rng = Random.Xoshiro(cfg.seed)
    tokh = Int8.(tok)
    Yh = Float32.(path)
    curve = NamedTuple[]
    KA.synchronize(backend)
    t0 = time()
    for u in 1:cfg.updates
        idx = rand(rng, 1:n, cfg.batch)
        tb = todevice(backend, tokh[idx, :])
        yb = todevice(backend, Yh[idx, :])
        loss, g, st = mh_loss_grad(backend, p, tb, yb; tol=cfg.settle_tol, adjoint_tol=cfg.adjoint_tol)
        adam_step!(p, Float32.(g), opt, cfg.lr)
        if u % log_every == 0 || u == cfg.updates
            push!(curve, (; u, loss, mass=exp(Float64(p[1])), settle_max=Int(maximum(st.settle_steps)), adjoint_max=Int(maximum(st.adjoint_steps))))
            verbose && u % (10 * log_every) == 0 && println("update $u/$(cfg.updates)  loss $(round(loss; digits=5))  mass $(round(exp(Float64(p[1])); digits=2))  settle $(curve[end].settle_max)  adjoint $(curve[end].adjoint_max)")
        end
    end
    secs = time() - t0
    return p, (; loop_s=secs, curve)
end

# ------------------------------------------------------------------------------------------ the answer search
# One work-item per maze: the damped descent of the answer logits, certified every `certify` steps. S is scratch (b, cell).
@kernel function mh_descend_kernel!(U, S, used, stopped, @Const(A), @Const(tok), @Const(prm), eta::Float32, steps::Int, certify::Int, H::Int, W::Int)
    b = @index(Global)
    n = H * W
    bdiff = prm[22]
    for c in 1:n
        U[b, c] = 3.0f0
    end
    used[b] = steps
    stopped[b] = false
    t = 0
    while t < steps
        t += 1
        for c in 1:n
            tk = tok[b, c]
            S[b, c] = tk == 1 ? 1.0f0 / (1.0f0 + exp(-U[b, c])) : (tk >= 2 ? 1.0f0 : 0.0f0)
        end
        for c in 1:n
            tk = tok[b, c]
            f = tk >= 2 ? MH_BIG : -MH_BIG
            if tk == 1
                dconv, out, inn, sf = mh_terms(S, A, prm, b, c, H, W)
                f = out + inn + 2.0f0 * sf * S[b, c] - (dconv - bdiff)
            end
            U[b, c] = U[b, c] + eta * (f - U[b, c])
        end
        if t % certify == 0
            for c in 1:n
                tk = tok[b, c]
                S[b, c] = tk == 1 ? (U[b, c] > 0 ? 1.0f0 : 0.0f0) : (tk >= 2 ? 1.0f0 : 0.0f0)
            end
            ok = true
            for c in 1:n
                if tok[b, c] == 1 && ok
                    dconv, out, inn, sf = mh_terms(S, A, prm, b, c, H, W)
                    dl = 1.0f0 - 2.0f0 * S[b, c]
                    d = -dl * (out + inn + sf) + dl * (dconv - bdiff)
                    if d < -1.0f-6
                        ok = false
                    end
                end
            end
            if ok
                used[b] = t
                stopped[b] = true
                break
            end
        end
    end
end

"Operation counts of cram/maze_h3.py (`flop_psi_step`, `flop_attention`, `flop_field`) at 4 neighbours, 5 window offsets, 900 cells."
mh_flop(settle_steps, used; cells::Int=900) =
    @. settle_steps * Float64(cells * (2 * 4 + 2 * 5 + 4)) + Float64(cells * 5 * 7) + used * Float64(cells * 5 * 6 + cells * 4) * (1 + 1 / 16)

"""
    solve_maze_hard(p, tok; backend, eta=0.2f0, steps=2048, certify=16) -> NamedTuple

Settle, attend and descend on the mazes `tok` (b, 900). Returns the rounded boards `board` (b, 900) (1 = on the path), `stopped`
(a certified fixed point), `used` (descent steps), `settle_steps` and `flop` (per maze).
"""
function solve_maze_hard(p::AbstractVector{<:Real}, tok::AbstractMatrix; backend=CPU(), eta::Float32=0.2f0, steps::Int=2048,
                         certify::Int=16, tol::Float32=1f-6, H::Int=30, W::Int=30, batch::Int=1000)
    n = size(tok, 1)
    board = zeros(Float32, n, H * W)
    stopped = falses(n)
    used = zeros(Int, n)
    ssteps = zeros(Int, n)
    prm = todevice(backend, mh_prm(p))
    beta = todevice(backend, Float32.(p[2:6]))
    for lo in 1:batch:n
        r = lo:min(n, lo + batch - 1)
        tk = todevice(backend, Int8.(tok[r, :]))
        PSI, sst = mh_settle(backend, tk, p[1]; tol, H, W)
        A = mh_attention(backend, PSI, beta; H, W)
        B = length(r)
        U = KA.allocate(backend, Float32, B, H * W)
        S = KA.allocate(backend, Float32, B, H * W)
        us = KA.allocate(backend, Int32, B)
        st = KA.allocate(backend, Bool, B)
        mh_descend_kernel!(backend)(U, S, us, st, A, tk, prm, eta, steps, certify, H, W; ndrange=B)
        KA.synchronize(backend)
        board[r, :] .= Array(U) .> 0
        stopped[r] .= Array(st)
        used[r] .= Array(us)
        ssteps[r] .= Array(sst)
    end
    return (; board, stopped, used, settle_steps=ssteps, flop=mh_flop(ssteps, used; cells=H * W))
end

"""
    score_maze_hard(p, tok, path; backend, ...) -> NamedTuple

Solve the mazes and compare with the labels `path` (n, 900). A maze is solved when its rounded board equals the label and
the descent stopped at a fixed point. Returns counts (`solved`, `wrong_stops`, `budget_failures`), the operation statistics
and the per-maze lists.
"""
function score_maze_hard(p::AbstractVector{<:Real}, tok::AbstractMatrix, path::AbstractMatrix; kw...)
    t0 = time()
    r = solve_maze_hard(p, tok; kw...)
    secs = time() - t0
    exact = vec(all(r.board .== path; dims=2)) .& r.stopped
    right = vec(all(r.board .== path; dims=2))
    fl = r.flop
    return (; n=size(tok, 1), solved=count(exact), wrong_stops=count(r.stopped .& .!right), budget_failures=count(.!r.stopped),
            flop_mean=mean(fl), flop_p99=quantile(fl, 0.99), flop_max=maximum(fl),
            psi_steps_median=median(r.settle_steps), psi_steps_max=maximum(r.settle_steps), seconds=secs,
            per_maze=(; exact, stopped=r.stopped, flop=fl, used=r.used, settle_steps=r.settle_steps))
end
