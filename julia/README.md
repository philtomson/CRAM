# CRAM in Julia (AMDGPU.jl)

A Julia port of the Sudoku-Extreme and Maze-Unique parts of CRAM that runs on the CPU or on an AMD GPU (for example a
Strix Halo, `gfx1151`) with [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl). The PyTorch/Triton code in `cram/` and
`experiments/` needs an NVIDIA GPU; this directory does not.

The kernels are written once with [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl). The
`cram/` package never imports AMDGPU: a script names the backend (`--backend cpu` or `--backend amdgpu`).

## What is ported

| Part | Python | Julia |
| --- | --- | --- |
| Sudoku-Extreme energy, pseudolikelihood fit (SGD + momentum, cosine rate, proximal L1, digit relabeling) | `experiments/sudoku.py` `train` | `src/sudoku_fit.jl` |
| Inference-ready model (`g`, neighbour blocks, `tau`, `ebar`, `hbar`) | `experiments/sudoku.py` `prepare` | `src/sudoku_fit.jl` |
| Focused Gibbs search with the fitted stopping threshold | `cram/cram_sudoku_general.py` | `src/sudoku_search.jl` |
| Maze-Unique free window energy, fit, focused Gibbs at T = 0 | `cram/cram_maze.py`, `cram/maze_unique.py`, `experiments/maze_unique.py` | `src/maze.jl` |

Not ported: Maze-Hard, N-Queens, graph coloring, the baselines, the operation-count tooling, and the timing protocols.

## Setup

```sh
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
julia --project=julia -t auto -e 'using Pkg; Pkg.test()'      # CPU only; never loads AMDGPU
```

AMDGPU.jl needs a working ROCm install (`/opt/rocm`, a readable `/dev/kfd`). Check it with
`julia --project=julia -e 'using AMDGPU; AMDGPU.versioninfo()'`.

**Warning "ROCm libraries from outside this artifact are loaded".** AMDGPU.jl brings its own ROCm in a Julia artifact.
If `LD_LIBRARY_PATH` also points at another ROCm (a local build, a module, a container), some of its libraries load too and
two ROCm versions are live in one process. The tests and runs in this README completed correctly with the warning
showing, but AMDGPU.jl notes that it can cause compile failures or wrong results. To avoid it, hide the other ROCm from
Julia only, and leave your shell as it is:

```sh
env -u LD_LIBRARY_PATH -u ROCM_PATH julia --project=julia -t auto julia/scripts/sudoku.jl ...
```

(This workaround has not been tried on the machine used for the results below.)

## Data

The Julia code reads the files that the Python data script writes, so run that once:

```sh
uv run python scripts/prepare_data.py sudoku        # needs about 32 GB of memory
uv run python scripts/prepare_data.py maze-unique
```

`train900` / `dev100` of Maze-Unique are a numpy permutation that Julia cannot redraw. Export the indices once with
`uv run python julia/scripts/export_dev_split.py julia/runs/maze_dev_split.npz` and pass `--dev-split` to the maze script.

To use the paper's PyTorch models instead of refitting, convert them with `julia/scripts/pt_to_npz.py`.

## Run

```sh
# Sudoku-Extreme: fit on train-s0, then search 1,000 development puzzles
julia --project=julia -t auto julia/scripts/sudoku.jl fit    --split 0 --backend amdgpu
julia --project=julia -t auto julia/scripts/sudoku.jl search --split 0 --backend amdgpu --data dev10k --n 1000

# Maze-Unique: fit on all 1,000 training mazes, then score them (use --split dev100 --dev-split <npz> to score
# development mazes after fitting on train900; the test split is scored once, at the end)
julia --project=julia -t auto julia/scripts/maze_unique.jl train --split train --seed 0 --backend amdgpu
julia --project=julia -t auto julia/scripts/maze_unique.jl score --split train --seed 0 --backend amdgpu
```

Outputs go to `julia/runs/` (ignored by git). The same rules as the Python code hold: tune on the development splits,
score the test split once.

## Results on an AMD Strix Halo (gfx1151, AMDGPU.jl)

Run with `--backend amdgpu`, beside another job that held about 85 GB of the shared memory. This port's own random
numbers differ from the Python code's, so the Sudoku numbers agree statistically, not bit for bit.

| Run | Result | Paper's record |
| --- | --- | --- |
| Maze-Unique, 3 seeds, 1,000 test mazes each | 1,000 / 1,000 solved each, no wrong stops; mean 560,511.72 operations | 100%; 560,511.72 |
| Maze-Unique fit (18 parameters, 20 SGD updates) | 0.33 s | 0.12 s on an H200 |
| Sudoku-Extreme, split 0, 200 development puzzles | 200 / 200 solved, no wrong stops; mean 1.34e9 operations, median 4.4e8 | 99.996% over 412,786 test puzzles; mean 1.27e9, median 3.5e8 |
| Sudoku-Extreme, split 0, 2,000 development puzzles | 1,993 / 2,000 solved, no wrong stops, 7 not stopped within the budget; mean 1.22e9 operations, median 4.0e8; 1,048 s | as above |
| Sudoku-Extreme, split 0, same 2,000 development puzzles at the paper's 4e11 budget | 2,000 / 2,000 solved, no wrong stops; mean 1.46e9 operations, median 4.0e8, p99.9 7.9e10, max 2.1e11; 4,446 s | as above |
| Sudoku-Extreme fit on `train-s0` (32 updates) | 0.29 s | 0.043 s on an H200 |

The Sudoku searches used a budget of 4e10 operations per puzzle instead of the paper's 4e11. The 7 unstopped puzzles of
the 2,000 ran to that cap; rerun at 4e11 all 2,000 solved (the slowest took 2.1e11 operations). Neither search was run on the full
test set. The 200-puzzle search took 589 s (0.34 puzzles/s) and the 2,000-puzzle search 1,048 s (1.9 puzzles/s); both spend most of
their time on the last few hard puzzles, which leave the GPU nearly idle. The fit times include small host-to-device copies at each update.

## How it differs from the Python code

* **No autodiff.** The gradient of the pseudolikelihood loss is written out. For Sudoku the energy is one symmetric
  729 x 729 matrix, so a fit is a few dense matrix products (rocBLAS on the GPU). Training never differentiates through
  a search, as in the paper.
* **Random numbers.** A counter-based hash replaces torch's and Triton's generators, so CPU and GPU runs agree with each
  other but not with the Python trajectories. A fit and a search follow the same procedure and distribution, so scores
  agree statistically, not bit for bit. `experiments/runs/table/` records and `checkpoints/manifest.json` hashes are not
  expected to match a Julia fit.
* **Search kernel.** One work-item runs one chain (the Triton kernel uses one warp per chain). Fields are recomputed
  exactly after every check of 4,096 moves, as in the Python code.
* **Float32** throughout, as in the PyTorch code.

## Tests

`test/runtests.jl` checks the hand-written gradients against plain loops and finite differences, the layout
conversions, that the rule-based Sudoku energy is solved by the kernel with no wrong stop, that a fit on synthetic
Sudoku grids is searched correctly, and that the maze Gibbs search ends at a fixed point with exact fields.
`CRAM_TEST_BACKEND=amdgpu` runs the same tests on the GPU.
