# Float64 reference for Maze-Hard on a small grid (tests only): a dense solve of the hidden layer and explicit energy differences.
using LinearAlgebra, Random

const OFFS = ((0,0),(-1,0),(0,-1),(0,1),(1,0))
const HALF = ((0,1),(1,-1),(1,0),(1,1))

# tok, y: H x W matrices
function ref_psi(tok, mu)
    H, W = size(tok); m = exp(mu)
    open = [tok[i,j] != 0 for i in 1:H, j in 1:W]
    idx = Dict{Tuple{Int,Int},Int}(); cells = Tuple{Int,Int}[]
    for j in 1:W, i in 1:H
        if open[i,j]; push!(cells,(i,j)); idx[(i,j)] = length(cells); end
    end
    n = length(cells)
    A = zeros(n,n); c = zeros(n)
    for (a,(i,j)) in enumerate(cells)
        A[a,a] = 4 + m
        for (di,dj) in OFFS[2:5]
            q = (i+di,j+dj)
            haskey(idx,q) && (A[a,idx[q]] -= 1)
        end
        tok[i,j] == 3 && (c[a] = 1)
    end
    # components reachable from G
    reach = falses(n); stack = [a for a in 1:n if c[a] == 1]
    for a in stack; reach[a] = true; end
    while !isempty(stack)
        a = pop!(stack)
        for b in 1:n
            if A[a,b] != 0 && a != b && !reach[b]; reach[b] = true; push!(stack,b); end
        end
    end
    z = A \ c
    psi = fill(Inf, H, W)
    for (a,(i,j)) in enumerate(cells)
        reach[a] && (psi[i,j] = -log(z[a]))
    end
    return psi
end

function ref_attention(psi, beta)
    H, W = size(psi)
    a = zeros(H,W,5)
    for i in 1:H, j in 1:W
        live = [ (1 <= i+di <= H && 1 <= j+dj <= W && isfinite(psi[i+di,j+dj])) for (di,dj) in OFFS ]
        s = fill(-Inf, 5)
        for (k,(di,dj)) in enumerate(OFFS)
            (1 <= i+di <= H && 1 <= j+dj <= W) || continue
            s[k] = any(live) ? (live[k] ? beta[k] - psi[i+di,j+dj] : -Inf) : beta[k]
        end
        e = exp.(s .- maximum(s)); a[i,j,:] = e ./ sum(e)
    end
    return a
end

# energy without the entropy at a board nc (H x W, 0/1 or in [0,1], givens clamped)
function ref_energy(p, tok, a, nc)
    H, W = size(tok)
    T = reshape(p[14:29], 4, 2, 2); b = p[12:13]; kappa = p[7:11]
    ncl = [tok[i,j] == 1 ? nc[i,j] : (tok[i,j] >= 2 ? 1.0 : 0.0) for i in 1:H, j in 1:W]
    E = 0.0
    for i in 1:H, j in 1:W
        s = (1 - ncl[i,j], ncl[i,j])
        for (t,(dr,dc)) in enumerate(HALF)
            (1 <= i+dr <= H && 1 <= j+dc <= W) || continue
            s2 = (1 - ncl[i+dr,j+dc], ncl[i+dr,j+dc])
            E += sum(s[x] * T[t,x,y] * s2[y] for x in 1:2, y in 1:2)
        end
        tok[i,j] == 1 && (E -= b[1]*s[1] + b[2]*s[2])
        for (k,(di,dj)) in enumerate(OFFS)
            (1 <= i+di <= H && 1 <= j+dj <= W) || continue
            E -= kappa[k] * a[i,j,k] * ncl[i,j] * ncl[i+di,j+dj]
        end
    end
    return E
end

softplus(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

# the loss of one or several mazes (vector of (tok, y)): mean over every free cell of softplus(-(E(flip) - E(label)))
function ref_loss(p, mazes)
    tot = 0.0; nf = 0
    for (tok, y) in mazes
        H, W = size(tok)
        psi = ref_psi(tok, p[1]); a = ref_attention(psi, p[2:6])
        E0 = ref_energy(p, tok, a, y)
        for i in 1:H, j in 1:W
            tok[i,j] == 1 || continue
            y2 = copy(y); y2[i,j] = 1 - y2[i,j]
            d = ref_energy(p, tok, a, y2) - E0
            tot += softplus(-d); nf += 1
        end
    end
    return tot / nf
end

function rand_maze(rng, H, W; pwall=0.3)
    tok = [rand(rng) < pwall ? 0 : 1 for i in 1:H, j in 1:W]
    while true
        s = (rand(rng,1:H), rand(rng,1:W)); g = (rand(rng,1:H), rand(rng,1:W))
        s != g || continue
        tok[s...] = 2; tok[g...] = 3; break
    end
    y = [tok[i,j] == 0 ? 0.0 : (tok[i,j] >= 2 ? 1.0 : Float64(rand(rng) < 0.3)) for i in 1:H, j in 1:W]
    return tok, y
end
