"""
CRAM in Julia: learned pairwise energies for constraint reasoning, on any KernelAbstractions backend.

The same code runs on the CPU (`CPU()`) and on an AMD GPU (`AMDGPU.ROCBackend()`, AMDGPU.jl). This package never
imports AMDGPU itself: a script loads it and passes the backend (see `backend_from_name`).

Covered (a port of the PyTorch/Triton code in `cram/` and `experiments/`):
  * Sudoku-Extreme: the general pairwise energy, its pseudolikelihood fit (SGD + momentum + cosine rate + proximal L1,
    digit relabeling), the inference-ready model, and the focused Gibbs search.      -> `sudoku_fit.jl`, `sudoku_search.jl`
  * Maze-Unique: the free-kernel window energy, its pseudolikelihood fit, and focused Gibbs at T = 0.   -> `maze.jl`

Differences from the Python code, all on purpose:
  * Gradients of the pseudolikelihood loss are written out by hand (no autodiff); training never differentiates
    through a search, as in the paper.
  * Random numbers come from a counter-based hash (`urand`), so a CPU run and a GPU run give the same numbers. They are
    not the numbers of torch/Triton, so a fit with digit relabeling or a search follows the same distribution as the
    Python one but not the same trajectory. Fits without randomness (Maze-Unique, whose batches here are drawn with
    Julia's generator) differ only through the batch order.
  * Digits are 1-9 and maze answer states 1 (off) and 2 (on).
"""
module CRAM

using KernelAbstractions
using LinearAlgebra
using Random
using SHA
using Statistics
import NPZ
import JSON3

const KA = KernelAbstractions

export backend_from_name, todevice, tohost
export SudokuFit, fit_sudoku, prepare_sudoku, load_sudoku, export_W, Sm_from_W, local_energies
export SudokuSearch, SudokuState, run_search!, summarize_search
export MazeFit, fit_maze, load_maze, maze_kernel, gibbs_maze, maze_pl_loss, dev_split_indices, maze_gibbs_flop, half_offsets, maze_arrays
export dump_json

include("util.jl")
include("sudoku_fit.jl")
include("sudoku_search.jl")
include("maze.jl")

end # module
