"""EXP-092 Gate B's unit of work: build the full cube table in plain Python (the build that crashed
the desktop 3 of 4 times on 2026-10-31) and print a hash of every state and distance in the order
they were found. One build per process.

Usage (repo root, PYTHONPATH=src):
    python -u experiments/092_three_move_full_batch/bfs.py
"""

from __future__ import annotations

import argparse
import hashlib

from neuromorphic.envs.cube_distance import ExactBFSDistance


def table_sha(table) -> str:
    h = hashlib.sha256()
    for s, d in table.items():
        h.update(bytes(s))
        h.update(bytes((d,)))
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-depth", type=int, default=None)
    args = ap.parse_args()
    table = ExactBFSDistance(max_depth=args.max_depth)._table
    print(f"BFS {len(table)} {table_sha(table)}", flush=True)


if __name__ == "__main__":
    main()
