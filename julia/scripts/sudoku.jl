#!/usr/bin/env julia
# Sudoku-Extreme with the Julia port: fit the energy, search puzzles, or both.
#
#   julia --project=julia julia/scripts/sudoku.jl fit    --split 0 --backend amdgpu --out julia/runs/sudoku/s0
#   julia --project=julia julia/scripts/sudoku.jl search --split 0 --backend amdgpu --out julia/runs/sudoku/s0 \
#                                                        --data dev10k --n 1000
#   julia --project=julia julia/scripts/sudoku.jl search --model-npz path/to/model.npz ...   # a model exported from torch
#
# Data: `uv run python scripts/prepare_data.py sudoku` writes `data/` (or $CRAM_DATA); this reads the same .npz files.
# The search settings default to the paper's (hbar scale, hi 0.40, lo 0.31, theta 0.45, the fitted stopping threshold).
# --backend is `cpu` or `amdgpu`; nothing else decides where it runs.
using CRAM
using NPZ
using Random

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

const DATA = get(ENV, "CRAM_DATA", joinpath(@__DIR__, "..", "..", "data"))

function split_path(name)
    name == "dev10k" && return joinpath(DATA, "frm/dev10k/dev.npz")
    name == "full-all" && return joinpath(DATA, "full-test/full-all.npz")
    return joinpath(get(ENV, "FRM_DATA", joinpath(DATA, "frm/split")), "$name.npz")
end

function main(argv)
    mode = argv[1]
    o = parse_args(argv[2:end])
    backend = BACKEND
    split = parse(Int, get(o, "split", "0"))
    out = get(o, "out", joinpath(@__DIR__, "..", "runs", "sudoku", "s$split"))
    mkpath(out)
    tsol, tfree = load_sudoku(split_path("train-s$split"))
    if mode == "fit"
        cfg = SudokuFit(seed=split, updates=parse(Int, get(o, "updates", "32")))
        # a first fit warms up the compiler; the second is the one worth timing
        if get(o, "warmup", "1") == "1"
            fit_sudoku(SudokuFit(updates=2), tsol[:, 1:50], tfree[:, 1:50]; backend)
        end
        Sm, B, info = fit_sudoku(cfg, tsol, tfree; backend, verbose=true)
        model = CRAM.prepare_sudoku(Sm, B, tsol; backend)
        npzwrite(joinpath(out, "model.npz"), Dict("W" => export_W(Sm), "B" => Array(B)))
        dump_json(Dict("split" => split, "loop_s" => info.loop_s, "final_loss" => info.loss[end],
                       "g" => model.g, "D" => model.D, "tau_train" => model.tau_train, "ebar" => model.ebar,
                       "hbar" => model.hbar, "backend" => string(typeof(backend))), joinpath(out, "fit.json"))
        println("fit: $(round(info.loop_s; digits=3)) s, loss $(info.loss[end]), D $(model.D), hbar $(model.hbar)")
    elseif mode == "search"
        mp = get(o, "model-npz", joinpath(out, "model.npz"))
        d = npzread(mp)
        W = d["W"]
        size(W, 1) != 3240 && (W = permutedims(W, ndims(W):-1:1))   # tolerate a reversed-dimension export
        B = Float32.(d["B"])
        size(B) == (81, 9) || (B = permutedims(B))
        Sm = CRAM.Sm_from_W(W)
        model = CRAM.prepare_sudoku(Sm, B, tsol; backend, W)
        lo0 = parse(Int, get(o, "lo", "0"))
        n = parse(Int, get(o, "n", "0"))
        data = get(o, "data", "dev10k")
        full_sol, full_free = load_sudoku(split_path(data))
        total = size(full_sol, 2)
        stop_at = n == 0 ? total : min(total, lo0 + n)
        chunk = parse(Int, get(o, "chunk", string(stop_at - lo0)))
        data == "full-all" && get(o, "chunk", "") == "" && @warn "scoring the whole test set in one chunk; use --chunk for a resumable run"
        cfg = SudokuSearch(seed=split, hi=parse(Float64, get(o, "hi", "0.40")), lo=parse(Float64, get(o, "lo-t", "0.31")),
                           theta=parse(Float64, get(o, "theta", "0.45")), stop=Symbol(get(o, "stop", "fit")),
                           scale=Symbol(get(o, "scale", "hbar")), cap=parse(Float64, get(o, "cap", "4e11")))
        settings = Dict("hi" => cfg.hi, "lo" => cfg.lo, "theta" => cfg.theta, "scale" => string(cfg.scale),
                        "stop" => string(cfg.stop), "cap" => cfg.cap, "g" => model.g, "D" => model.D,
                        "tau" => model.tau_train, "ebar" => model.ebar, "hbar" => model.hbar)
        # one file per chunk, written when the chunk ends; a rerun skips the chunks that exist (the run is resumable)
        cdir = joinpath(out, "chunks-$(data)-cap$(cfg.cap)")
        mkpath(cdir)
        for lo in lo0:chunk:stop_at-1
            hi_i = min(lo + chunk, stop_at)
            cpath = joinpath(cdir, "$(lo)-$(hi_i).npz")
            if isfile(cpath)
                println("chunk $lo-$hi_i exists; skipped")
                continue
            end
            sol, free = full_sol[:, lo+1:hi_i], full_free[:, lo+1:hi_i]
            st = CRAM.SudokuState(model, cfg, sol, free; backend)
            res = CRAM.run_search!(st)
            sm = summarize_search(res)
            println("chunk $lo-$hi_i: ", sm, "  seconds ", round(res.seconds; digits=1)); flush(stdout)
            tmp = cpath * ".tmp.npz"
            npzwrite(tmp, Dict("flops" => Float64.(res.flops), "solved" => UInt8.(res.solved),
                               "stopped" => UInt8.(res.stopped), "seconds" => [res.seconds]))
            mv(tmp, cpath; force=true)
        end
        # aggregate every chunk of this slice
        fl = Float64[]; sv = Bool[]; stp = Bool[]; secs = 0.0
        for lo in lo0:chunk:stop_at-1
            d = npzread(joinpath(cdir, "$(lo)-$(min(lo + chunk, stop_at)).npz"))
            append!(fl, d["flops"]); append!(sv, d["solved"] .== 1); append!(stp, d["stopped"] .== 1); secs += d["seconds"][1]
        end
        sm = summarize_search((; flops=fl, solved=sv, stopped=stp))
        println(sm, "  seconds ", secs)
        dump_json(Dict("data" => data, "lo" => lo0, "n" => length(fl), "split" => split, "summary" => sm,
                       "seconds" => secs, "backend" => string(typeof(backend)), "chunk" => chunk,
                       "unsolved_index" => findall(.!sv) .+ lo0, "settings" => settings),
                  joinpath(out, "search-$(data)-$(lo0).json"))
    else
        error("mode must be fit or search")
    end
end

# The backend is loaded here, at top level, before `main` runs: loading AMDGPU inside `main` would leave its methods
# invisible to the code that is already running (Julia world age).
const BACKEND = let i = findfirst(==("--backend"), ARGS)
    backend_from_name(i === nothing ? "cpu" : ARGS[i+1])
end

main(ARGS)
