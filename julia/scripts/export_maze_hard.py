"""Convert the Maze-Hard CSV files to .npz for the Julia port (needs numpy only, no torch).

    uv run --no-project --with numpy python julia/scripts/export_maze_hard.py [data/maze-hard]

Reads train.csv and test.csv that `scripts/prepare_data.py maze-hard` wrote and writes, in the same folder,
  julia-train.npz, julia-test.npz   tok (n, 900) uint8: 0 wall, 1 open, 2 S, 3 G (row-major cells); path (n, 900) uint8
  julia-dev-split.npz               fit (900,), dev (100,): the 0-based indices of the Python development split
                                    (the first 100 entries of numpy's default_rng(0).permutation(1000) are the development mazes)
The token coding and the split are those of cram/maze_learned.py (`load`, `dev_split`).
"""
import csv
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/maze-hard')
for split in ('train', 'test'):
    rows = list(csv.reader(open(root / f'{split}.csv')))[1:]
    q = np.array([list(r[1]) for r in rows]).reshape(-1, 900)
    a = np.array([list(r[2]) for r in rows]).reshape(-1, 900)
    tok = np.select([q == '#', q == ' ', q == 'S', q == 'G'], [0, 1, 2, 3]).astype(np.uint8)
    path = ((a == 'o') | (a == 'S') | (a == 'G')).astype(np.uint8)
    np.savez(root / f'julia-{split}.npz', tok=tok, path=path)
    print(split, tok.shape, int(path.sum()))
order = np.random.default_rng(0).permutation(1000)
np.savez(root / 'julia-dev-split.npz', fit=np.sort(order[100:]), dev=np.sort(order[:100]))
print('dev split written')
