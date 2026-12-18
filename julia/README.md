# CRAM in Julia (AMDGPU.jl)

A Julia port of the Sudoku-Extreme, Maze-Unique, Maze-Hard, N-Queens and graph-coloring parts of CRAM that runs on the CPU or on an AMD GPU (for example a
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
| N-Queens: offset-shared Ising energy (the paper's recipe), pseudolikelihood fit, focused heat-bath search, GRAM's metrics | `experiments/nqueens_offset.py` (arm `ising`), `cram/cram_nqueens.py`, `cram/nqueens_data.py` | `src/nqueens.jl` |
| Graph coloring: the `full` arm (pair tables that read every edge token), pseudolikelihood + L1 fit, focused heat-bath search, GRAM's metrics | `cram/cram_graph_coloring.py`, `experiments/graph_coloring.py`, `cram/graph_coloring_data.py` | `src/graph_coloring.jl` |
| Maze-Hard (appendix): the Maze-Unique energy plus a hidden layer on the open cells (29 parameters), the adjoint gradient at the fixed point, Adam fit, damped answer descent | `cram/cram_maze_hard_graph.py` (`GraphLatentEnergyMU`), `cram/maze_h3.py`, `experiments/maze_hard_latent.py` | `src/maze_hard.jl` |

Not ported: the baselines, the operation-count tooling, the timing protocols, and the tuning stages of N-Queens
and graph coloring (`tune`, `select`, `screen`, `summary`: the Julia scripts use the paper's selected recipes). N-Queens covers
only the `ising` arm that the paper reports; graph coloring only the `full` arm, and Maze-Hard only the paper's recipe (shared mass, source at G, attention coupling, answers `mu`,
loss `pl`) without its diagnostics (rank correlation with the BFS distance, pointer accuracy) and the zero-temperature variant.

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

(This workaround has been verified on the machine used for the results below: with it, `AMDGPU.versioninfo()` reports
"Foreign ROCm libraries loaded: none" and no warning, and kernels compile and run. The results below were produced with
the warning showing, and agree with the CPU runs.)

## Data

The Julia code reads the files that the Python data script writes, so run that once:

```sh
uv run python scripts/prepare_data.py sudoku        # needs about 32 GB of memory
uv run python scripts/prepare_data.py maze-unique
uv run --no-project --with numpy --with huggingface_hub --with tyro --with argdantic --with pydantic --with tqdm \
    python scripts/prepare_data.py maze-hard        # downloads the CSV files to data/maze-hard
uv run --no-project --with numpy python julia/scripts/export_maze_hard.py   # writes the .npz files and the development split
# N-Queens and graph coloring: GRAM's own builders, run in a clone of GRAM at the pinned commit (writes data/gram)
git clone https://github.com/ahn-ml/gram-release third_party/gram-release && git -C third_party/gram-release checkout f2e32b9b11737890bfd4f39ead4cbea90835f91b
uv run --no-project --with numpy --with huggingface_hub --with tyro --with argdantic --with pydantic --with tqdm \
    python scripts/prepare_data.py multi-solution --a.gram-src third_party/gram-release
```
(The option is `--a.gram-src`; the `--gram-src` in that script's docstring is rejected by tyro. The `--with` list is what GRAM's
builders import, so that no torch install is needed. The graph-coloring builder downloads the dataset from Hugging Face.)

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

# Maze-Hard: fit on the 1,000 training mazes (the paper's 4,000 Adam updates), then score; the development run fits on
# --split train900 and scores --split dev100. The test split is scored once per seed.
julia --project=julia -t auto julia/scripts/maze_hard.jl train --split train --seed 0 --backend amdgpu
julia --project=julia -t auto julia/scripts/maze_hard.jl score --split test --seed 0 --backend amdgpu

# N-Queens (the paper's recipe, chosen at 10 x 10 and used unchanged at 8 x 8) and graph coloring (arm full): fit, then score
# GRAM's test split (once per seed 0, 1, 2; a seed whose result file exists is skipped)
julia --project=julia -t auto julia/scripts/nqueens.jl test --n 10 --backend amdgpu
julia --project=julia -t auto julia/scripts/graph_coloring.jl test --n 8 --backend amdgpu
julia --project=julia -t auto julia/scripts/graph_coloring.jl validate --n 8      # fit without 10% of the graphs, search them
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

## N-Queens and graph coloring: results

Fits are deterministic (full batch, zero start), so a Julia fit equals the paper's checkpoint up to float32 rounding:
largest parameter difference 2.7e-6 / 8.9e-7 (graph coloring, 8 / 10 vertices; parameters up to 3.7), 4.8e-6 / 2.4e-6
(N-Queens 8 x 8 / 10 x 10, couplings up to 6.9); the final loss, `tau`, `unit`, `delta`, `ebar` and `hbar` agree to 5-6
digits. The searches use this port's own random numbers, so their scores agree with the records statistically. Test split,
seeds 0, 1, 2, each scored once (CPU run; the paper's recipes, nothing tuned):

| Run | Julia, per seed | Paper's record |
| --- | --- | --- |
| Graph coloring 8 vertices (255 graphs): single output proper | 1.000, 1.000, 1.000 | 1.000 (per seed) |
| same: Cov@20; mean operations for 1 chain | 0.889, 0.889, 0.894; 21.4k, 21.2k, 23.0k | 0.889; 21.3k |
| Graph coloring 10 vertices (192 graphs): single output proper | 0.995, 0.995, 0.995 | 0.998 (mean) |
| same: Cov@20; chains at the cap (of 3,840); mean operations for 1 chain | 0.531, 0.529, 0.526; 13, 15, 12; 77k, 73k, 81k | 0.526; 13.3; 75k |
| N-Queens 8 x 8 (1,240 rows): N = 1 valid; Cov@20; mean operations for 1 chain | 1.000, 1.000, 0.999; 0.980, 0.981, 0.980; 228k, 245k, 256k | 0.999; 0.980; 237k (seed 0) |
| N-Queens 10 x 10 (18,466 rows): N = 1 valid; majority of 20 | 0.9949, 0.9942, 0.9945; 0.9996, 0.9998, 0.9997 | 0.9940; 0.9998 (seed 0) |
| same: Cov@20 (group mean); mean operations for 1 chain | 0.909 (0.794), 0.910 (0.796), 0.909 (0.794); 1.03M, 1.05M, 1.05M | 0.9095 (0.7947); 1.05M (seed 0) |

The same four test sets scored on the AMD GPU (`--backend amdgpu`, same recipes, seeds 0, 1, 2) agree with the CPU run to
float32 noise: the graph-coloring numbers are identical in 5 of 6 runs (the sixth differs in the operation counts only), and
the N-Queens scores differ by at most 0.0003 (a fit done on the GPU rounds slightly differently, which moves a few chains). Searches
take 1.2 s (N-Queens 8 x 8), 28 s (10 x 10), 0.13 s (graph coloring 8) and 0.45 s (graph coloring 10) per seed. The test suite
passes on the GPU (`CRAM_TEST_BACKEND=amdgpu`), with at least 12 GB of memory still free beside the other job.

No search stopped on a wrong board (wrong stops 0 everywhere). Single-output accuracy at 10 vertices is one graph lower
per seed than the paper's mean (one chain of 192 reaches the cap); the 8-vertex runs match it.

## Maze-Hard: results

The paper's recipe (4,000 Adam updates of 64 mazes, learning rate 0.1) on all 1,000 training mazes, then the 1,000 test mazes,
scored once per seed (CPU run, 8 threads; batches are drawn with Julia's generator, so the fit agrees with the paper's
checkpoints statistically, not bit for bit):

| Run | Julia, seeds 0, 1, 2 | Paper's record |
| --- | --- | --- |
| Test mazes solved | 999, 999, 999 of 1,000 | 999 of 1,000 per seed |
| Wrong stops; budget failures | 1, 1, 1; 0, 0, 0 (the same maze, number 107 of the file, each time) | |
| Mean operations per maze | 6.007M, 6.011M, 6.010M | 6.013M |
| Learned mass e^mu | 3.73e8, 3.91e8, 3.70e8 | 3.74e8 (seed 0) |
| Fit time | 201 s, 198 s, 198 s (8 CPU threads) | 25.6 s on an H200 (fused Triton kernels) |

The development run (fit on 900 training mazes, 100 development mazes) solved 100 of 100. The gradients of all 29
parameters, the mass one through the adjoint, agree with finite differences of a dense Float64 reference to 2e-4 relative
(`test/runtests.jl`).

The same recipe on the AMD GPU (`--backend amdgpu`, seed 0, beside the same 85 GB job) gives the same result: 999 of
1,000 solved, the one wrong stop again maze 107 and no budget failure, mean 6.007M operations, mass 3.731e8 — and the
score pass runs all 1,000 test mazes in 2.3 s. The fit itself takes 1,125 s on the GPU, slower than the 8-thread CPU
fit: the 4,000 updates each draw a 64-maze batch with host-synchronized settle and adjoint iterations, so they are
latency-bound, and the search is where the GPU pays.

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
