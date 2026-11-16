"""Convert the trained PyTorch models of the paper to .npz files that the Julia port reads.

    uv run python julia/scripts/pt_to_npz.py sudoku  experiments/runs/CRAM-S/full/full-aug-s0/model.pt out.npz
    uv run python julia/scripts/pt_to_npz.py maze    experiments/runs/CU13/final/fg-s0/model.pt out.npz

sudoku: keys W (3240, 9, 9) and B (81, 9) with the digits 0-8 of the Python code (the Julia code indexes them 1-9 by
position, so no relabeling is needed). maze: keys T (4, 2, 2) and b (2).
"""
import sys

import numpy as np
import torch

kind, src, dst = sys.argv[1:4]
sd = torch.load(src, map_location='cpu', weights_only=True)
if kind == 'sudoku':
    np.savez(dst, W=sd['W'].numpy(), B=sd['B'].numpy())
elif kind == 'maze':
    np.savez(dst, T=sd['T'].numpy(), b=sd['b'].numpy())
else:
    raise SystemExit('kind must be sudoku or maze')
print(dst)
