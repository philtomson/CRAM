#!/usr/bin/env julia
# N-Queens (offset-shared Ising energy) with the Julia port: fit, or score GRAM's test split.
#
#   julia --project=julia julia/scripts/nqueens.jl fit  --n 10 --backend amdgpu
#   julia --project=julia julia/scripts/nqueens.jl test --n 10 --backend amdgpu     # the test split, once per seed; refuses to overwrite
#
# Data: `uv run python scripts/prepare_data.py multi-solution --a.gram-src <GRAM clone>` writes data/gram (or $CRAM_DATA/gram).
# The recipe is the paper's, chosen at 10 x 10 and used unchanged at 8 x 8 (experiments/recipes/nqueens-offset-n10.json):
# pseudolikelihood, 4,000 updates, lr 30, per-offset preconditioning; search: stop `local`, T = 1, cap 20,000, 20 chains.
# Nothing here is tuned on the test split. Use --n-rows to search only the first rows of a split (a smoke test).
using CRAM
using NPZ
using Statistics

function parse_args(argv)
    opts = Dict{String,String}()
    i = 1
    while i <= length(argv)
        startswith(argv[i], "--") || error("unexpected argument $(argv[i])")
        opts[argv[i][3:end]] = argv[i+1]
        i += 2
    end
    return opts
end

const DATA = joinpath(get(ENV, "CRAM_DATA", joinpath(@__DIR__, "..", "..", "data")), "gram")

function main(argv)
    mode = argv[1]
    o = parse_args(argv[2:end])
    backend = BACKEND
    n = parse(Int, get(o, "n", "10"))
    out = get(o, "out", joinpath(@__DIR__, "..", "runs", "nqueens", "n$n"))
    mkpath(out)
    seeds = parse.(Int, split(get(o, "seeds", "0,1,2"), ","))
    mpath = joinpath(out, "model.npz")
    if mode == "fit" || (mode == "test" && !isfile(mpath))
        given, label, _ = load_nqueens(n, "train"; dir=DATA)
        if get(o, "warmup", "1") == "1"
            fit_nqueens(NQueensFit(updates=2), given[:, 1:200], label[:, 1:200], n; backend)
        end
        m, info = fit_nqueens(NQueensFit(updates=parse(Int, get(o, "updates", "4000"))), given, label, n; backend, verbose=true)
        npzwrite(mpath, Dict("J" => m.J, "h" => [m.h], "offsets" => m.offsets,
                             "stats" => Float64[m.tau, m.unit, m.delta]))
        dump_json(Dict("n" => n, "loop_s" => info.loop_s, "final_loss" => info.loss[end], "tau" => m.tau, "unit" => m.unit,
                       "delta" => m.delta, "h" => m.h, "backend" => string(typeof(backend))), joinpath(out, "fit.json"))
        println("fit: $(round(info.loop_s; digits=2)) s, loss $(info.loss[end]), tau $(m.tau), unit $(m.unit), delta $(m.delta)")
    end
    mode == "fit" && return
    mode == "test" || error("mode must be fit or test")
    d = npzread(mpath)
    J = Float32.(d["J"]); st = d["stats"]
    model = NQueensModel(n, Int.(d["offsets"]), J, Float32(d["h"][1]), nq_matrix(n, J), st[1], st[2], st[3])
    given, label, _ = load_nqueens(n, "test"; dir=DATA)
    nrows = parse(Int, get(o, "n-rows", "0"))
    if nrows > 0
        given, label = given[:, 1:nrows], label[:, 1:nrows]
    end
    for s in seeds
        path = joinpath(out, nrows > 0 ? "test-first$(nrows)-s$s.json" : "test-s$s.json")
        isfile(path) && (println(path, " exists: the test split is scored once per seed"); continue)
        cfg = NQueensSearch(chains=parse(Int, get(o, "chains", "20")), temperature=parse(Float64, get(o, "temperature", "1.0")),
                            cap=parse(Int, get(o, "cap", "20000")), stop=Symbol(get(o, "stop", "local")), seed=s)
        t0 = time()
        res = solve_nqueens(model, cfg, given; backend)
        secs = time() - t0
        sc = score_nqueens(given, label, res, n)
        sc["search_seconds"] = secs; sc["seed"] = s; sc["backend"] = string(typeof(backend))
        println("seed $s: ", Dict(k => sc[k] for k in ("acc_n1", "acc_majority20", "pass20", "cov20", "cov20_group_mean", "wrong_stops",
                                                      "budget_failures", "flop_n1", "flop_all_chains", "search_seconds") if haskey(sc, k)))
        dump_json(sc, path)
    end
end

# The backend is loaded at top level, before `main` (Julia world age; see sudoku.jl).
const BACKEND = let i = findfirst(==("--backend"), ARGS)
    backend_from_name(i === nothing ? "cpu" : ARGS[i+1])
end

main(ARGS)
