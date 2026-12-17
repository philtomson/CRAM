#!/usr/bin/env julia
# Maze-Hard with the Julia port: fit the 29-parameter model (hidden layer on the open cells + Maze-Unique energy), then score.
#
#   julia --project=julia julia/scripts/maze_hard.jl train --split train900 --seed 0 --backend amdgpu --out julia/runs/maze_hard/dev-s0
#   julia --project=julia julia/scripts/maze_hard.jl score --split dev100  --backend amdgpu --out julia/runs/maze_hard/dev-s0
#   julia --project=julia julia/scripts/maze_hard.jl train --split train --seed 0 --backend amdgpu --out julia/runs/maze_hard/s0
#   julia --project=julia julia/scripts/maze_hard.jl score --split test  --backend amdgpu --out julia/runs/maze_hard/s0
#
# Data: `uv run python scripts/prepare_data.py maze-hard` writes data/maze-hard; then
#   uv run --no-project --with numpy python julia/scripts/export_maze_hard.py
# writes the .npz files this reads (also the development split, which numpy draws and Julia cannot redraw).
# The paper's recipe (4,000 updates of 64 mazes, Adam lr 0.1) is the default. The test split is scored once per final
# run: `score --split test` refuses to overwrite an existing score file.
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

const DATA = joinpath(get(ENV, "CRAM_DATA", joinpath(@__DIR__, "..", "..", "data")), "maze-hard")

function main(argv)
    mode = argv[1]
    o = parse_args(argv[2:end])
    backend = BACKEND
    seed = parse(Int, get(o, "seed", "0"))
    out = get(o, "out", joinpath(@__DIR__, "..", "runs", "maze_hard", "s$seed"))
    mkpath(out)
    devsplit = get(o, "dev-split", joinpath(DATA, "julia-dev-split.npz"))
    if mode == "train"
        split = get(o, "split", "train")
        split == "test" && error("the test split is never used for fitting")
        tok, path = load_maze_hard(DATA, split; dev_split=devsplit)
        cfg = MazeHardFit(seed=seed, updates=parse(Int, get(o, "updates", "4000")), batch=parse(Int, get(o, "batch", "64")))
        if get(o, "warmup", "1") == "1"      # a first short fit compiles the kernels; the second is the one worth timing
            fit_maze_hard(MazeHardFit(updates=2, batch=cfg.batch), tok, path; backend)
        end
        p, info = fit_maze_hard(cfg, tok, path; backend, verbose=true)
        npzwrite(joinpath(out, "model.npz"), Dict("p" => p))
        dump_json(Dict("split" => split, "seed" => seed, "n_train" => size(tok, 1), "updates" => cfg.updates, "loop_s" => info.loop_s,
                       "mass" => exp(Float64(p[1])), "mu" => p[1], "beta" => p[2:6], "kappa" => p[7:11], "b" => p[12:13],
                       "T" => vec(permutedims(reshape(p[14:29], 4, 2, 2), (3, 2, 1))), "curve" => info.curve,
                       "backend" => string(typeof(backend))), joinpath(out, "train.json"))
        println("fit: $(round(info.loop_s; digits=1)) s, mass $(exp(Float64(p[1])))")
    elseif mode == "score"
        split = get(o, "split", "dev100")
        path_out = joinpath(out, "score-$split.json")
        split == "test" && isfile(path_out) && (println(path_out, " exists: the test is scored once"); return)
        p = Float32.(vec(npzread(joinpath(out, "model.npz"))["p"]))
        tok, path = load_maze_hard(DATA, split; dev_split=devsplit)
        r = score_maze_hard(p, tok, path; backend, batch=parse(Int, get(o, "batch", "1000")))
        rec = Dict{String,Any}(string(k) => v for (k, v) in pairs(r) if k != :per_maze)
        rec["split"] = split; rec["seed"] = seed; rec["backend"] = string(typeof(backend))
        rec["unsolved_index"] = findall(.!r.per_maze.exact)
        dump_json(rec, path_out)
        println(Dict(k => v for (k, v) in rec if k != "unsolved_index"))
    else
        error("mode must be train or score")
    end
end

# The backend is loaded here, at top level, before `main` runs: loading AMDGPU inside `main` would leave its methods
# invisible to the code that is already running (Julia world age).
const BACKEND = let i = findfirst(==("--backend"), ARGS)
    backend_from_name(i === nothing ? "cpu" : ARGS[i+1])
end

main(ARGS)
