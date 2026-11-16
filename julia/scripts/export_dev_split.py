"""Write the Maze-Unique development split of the Python code (maze_unique.dev_split) for the Julia port.

numpy's permutation cannot be redrawn in Julia, so this writes the 0-based indices of the 900 training and 100
development mazes to an .npz that `CRAM.dev_split_indices` reads:

    uv run python julia/scripts/export_dev_split.py julia/runs/maze_dev_split.npz
"""
import sys

import numpy as np

from cram import maze_unique as M

out = sys.argv[1] if len(sys.argv) > 1 else 'julia/runs/maze_dev_split.npz'
train, dev = M.dev_split()
np.savez(out, train=train, dev=dev)
print(out, len(train), len(dev))
