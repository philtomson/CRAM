#!/usr/bin/env julia
# Maze-Unique with the Julia port: fit the 18-parameter window energy by pseudolikelihood, then search with focused Gibbs.
#
#   julia --project=julia julia/scripts/maze_unique.jl train --split train --seed 0 --backend amdgpu --out julia/runs/maze/s0
#   julia --project=julia julia/scripts/maze_unique.jl score --split test  --backend amdgpu --out julia/runs/maze/s0
#
# Data: `uv run python scripts/prepare_data.py maze-unique` writes data/eqr/maze-30x30-unique-1k (or $EQR_DIR).
# train900 / dev100 need `--dev-split <file.npz>` from julia/scripts/export_dev_split.py.
# The test split is scored once per final run: `score --split test` refuses to overwrite an existing score file.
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

const EQR = get(ENV, "EQR_DIR", joinpath(get(ENV, "CRAM_DATA", joinpath(@__DIR__, "..", "..", "data")), "eqr", "maze-30x30-unique-1k"))

function main(argv)
    mode = argv[1]
    o = parse_args(argv[2:end])
    backend = BACKEND
    seed = parse(Int, get(o, "seed", "0"))
    out = get(o, "out", joinpath(@__DIR__, "..", "runs", "maze", "s$seed"))
    mkpath(out)
    devsplit = get(o, "dev-split", nothing)
    if mode == "train"
        split = get(o, "split", "train")
        tok, tgt, free = load_maze(EQR, split; dev_split=devsplit)
        cfg = MazeFit(seed=seed, updates=parse(Int, get(o, "updates", "20")), lr=parse(Float32, get(o, "lr", "1")))
        if get(o, "warmup", "1") == "1"
            fit_maze(MazeFit(updates=2), tok, tgt, free; backend)
        end
        T, b, info = fit_maze(cfg, tok, tgt, free; backend, verbose=true)
        npzwrite(joinpath(out, "model.npz"), Dict("T" => T, "b" => b))
        dump_json(Dict("split" => split, "seed" => seed, "loop_s" => info.loop_s, "loss" => info.loss,
                       "backend" => string(typeof(backend))), joinpath(out, "train.json"))
        println("fit: $(round(info.loop_s; digits=3)) s, final loss $(info.loss[end])")
    elseif mode == "score"
        split = get(o, "split", "dev100")
        path = joinpath(out, "score-$split-gibbs.json")
        split == "test" && isfile(path) && (println(path, " exists: the test is scored once"); return)
        d = npzread(joinpath(out, "model.npz"))
        T, b = Float32.(d["T"]), Float32.(d["b"])
        ndims(T) == 3 && size(T, 1) != 4 && (T = permutedims(T, (3, 2, 1)))   # tolerate a reversed-dimension export
        tok, tgt, free = load_maze(EQR, split; dev_split=devsplit)
        n = size(tok, 1)
        bs = parse(Int, get(o, "batch", "1000"))
        right = Bool[]; stopped = Bool[]; moves = Int[]
        t0 = time()
        for lo in 1:bs:n
            r = lo:min(n, lo + bs - 1)
            res = gibbs_maze(T, b, 1, tok[r, :, :], tgt[r, :, :], free[r, :, :]; backend, seed)
            append!(right, res.right); append!(stopped, res.stopped); append!(moves, res.moves)
        end
        secs = time() - t0
        flop = maze_gibbs_flop(1, moves)
        rec = Dict("split" => split, "n" => n, "solved" => count(right), "stopped" => count(stopped),
                   "wrong_stops" => count(stopped .& .!right), "budget_failures" => count(.!stopped),
                   "mean_flop" => mean(flop), "max_flop" => maximum(flop), "mean_steps" => mean(moves),
                   "seconds" => secs, "backend" => string(typeof(backend)))
        dump_json(rec, path)
        println(rec)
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
