#!/usr/bin/env julia
# Graph coloring (the `full` arm) with the Julia port: fit, search the held-out training graphs, or score GRAM's test split.
#
#   julia --project=julia julia/scripts/graph_coloring.jl fit      --n 8 --backend amdgpu
#   julia --project=julia julia/scripts/graph_coloring.jl validate --n 8 --backend amdgpu   # fit without 10% of the graphs, search them
#   julia --project=julia julia/scripts/graph_coloring.jl test     --n 8 --backend amdgpu   # the test split, once per seed; refuses to overwrite
#
# Data: `uv run python scripts/prepare_data.py multi-solution --a.gram-src <GRAM clone>` writes data/gram (or $CRAM_DATA/gram).
# The recipes are the paper's (experiments/recipes/graph-coloring.json): n = 8: 1,024 updates, lr 10, lam 1e-4, T = 2;
# n = 10: 256 updates, lr 10, lam 1e-3, T = 3; stop `terms`, 20 chains, cap 10,000, theta 0.45.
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
const RECIPES = Dict(8 => (updates=1024, lr=10f0, lam=1f-4, temperature=2.0),
                     10 => (updates=256, lr=10f0, lam=1f-3, temperature=3.0))

function main(argv)
    mode = argv[1]
    o = parse_args(argv[2:end])
    backend = BACKEND
    n = parse(Int, get(o, "n", "8"))
    rc = RECIPES[n]
    out = get(o, "out", joinpath(@__DIR__, "..", "runs", "graph_coloring", "n$n"))
    mkpath(out)
    fitcfg = GraphColoringFit(updates=parse(Int, get(o, "updates", string(rc.updates))), lr=rc.lr, lam=rc.lam)
    seeds = parse.(Int, split(get(o, "seeds", "0,1,2"), ","))
    searchcfg(seed) = GraphColoringSearch(samples=parse(Int, get(o, "samples", "20")),
        temperature=parse(Float64, get(o, "temperature", string(rc.temperature))),
        cap=parse(Int, get(o, "cap", "10000")), stop=Symbol(get(o, "stop", "terms")), seed=seed)
    a, y = load_graph_coloring(n, "train"; dir=DATA)
    if mode == "fit" || mode == "test"
        path = joinpath(out, "model.npz")
        if mode == "fit" || !isfile(path)
            if get(o, "warmup", "1") == "1"
                fit_graph_coloring(GraphColoringFit(updates=2), a[1:50, :], y[1:50, :], n; backend)
            end
            m, info = fit_graph_coloring(fitcfg, a, y, n; backend, verbose=true)
            npzwrite(path, export_graph_coloring(m))
            dump_json(Dict("n" => n, "loop_s" => info.loop_s, "final_pl" => m.final_pl, "tau" => m.tau, "ebar" => m.ebar,
                           "hbar" => m.hbar, "theta" => m.theta, "backend" => string(typeof(backend))), joinpath(out, "model.json"))
            println("fit: $(round(info.loop_s; digits=2)) s, final_pl $(m.final_pl), tau $(m.tau), hbar $(m.hbar)")
        end
    end
    if mode == "fit"
        return
    end
    d = npzread(joinpath(out, "model.npz"))
    meta = CRAM.JSON3.read(read(joinpath(out, "model.json"), String))
    model = graph_coloring_model(n, d["W0"], d["D"], d["B"], d["tpair"], d["tvert"];
                                 theta=meta.theta, tau=meta.tau, ebar=meta.ebar, hbar=meta.hbar, final_pl=meta.final_pl)
    if mode == "validate"
        train_mask, held = validation_rows(a)
        m, _ = fit_graph_coloring(fitcfg, a[train_mask, :], y[train_mask, :], n; backend)
        for s in seeds
            t0 = time()
            res = solve_graph_coloring(m, searchcfg(s), a[held, :]; backend)
            sc = score_graph_coloring(a[held, :], res)
            sc["seconds"] = time() - t0; sc["seed"] = s; sc["val_graphs"] = length(held)
            println("seed $s: ", Dict(k => sc[k] for k in ("proper_1", "proper_canonical_1", "conflicts_1", "coverage_20", "flop_1", "flop_20",
                                                          "wrong_stops_all", "budget_failures_all", "seconds")))
            dump_json(sc, joinpath(out, "validate-s$s.json"))
        end
    elseif mode == "test"
        at, yt = load_graph_coloring(n, "test"; dir=DATA)
        for s in seeds
            path = joinpath(out, "test-s$s.json")
            isfile(path) && (println(path, " exists: the test split is scored once per seed"); continue)
            t0 = time()
            res = solve_graph_coloring(model, searchcfg(s), at; backend)
            sc = score_graph_coloring(at, res)
            sc["seconds"] = time() - t0; sc["seed"] = s; sc["n_test"] = size(at, 1)
            sc["label_match_1"] = count(all(res.boards[g, 1, :] .== yt[g, :]) for g in 1:size(at, 1))
            println("seed $s: ", Dict(k => sc[k] for k in ("proper_1", "proper_canonical_1", "conflicts_1", "conflicts_majority_20",
                                                          "coverage_20", "flop_1", "flop_20", "wrong_stops_all", "budget_failures_all", "seconds")))
            dump_json(sc, path)
        end
    else
        error("mode must be fit, validate or test")
    end
end

# The backend is loaded at top level, before `main` (Julia world age; see sudoku.jl).
const BACKEND = let i = findfirst(==("--backend"), ARGS)
    backend_from_name(i === nothing ? "cpu" : ARGS[i+1])
end

main(ARGS)
