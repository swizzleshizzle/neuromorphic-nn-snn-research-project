"""EXP-092 input hash list, made on the VPS after walks.py and committed. Every process on the
desktop checks its inputs against it when it loads them and again before it exits.

Usage (VPS, repo root, PYTHONPATH=src):
    python experiments/092_three_move_full_batch/manifest.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
proc = cells.load("exp092_proc", HERE / "proc.py")


def files() -> list[Path]:
    out = [cells.bfs_ref_path()]
    for s in cells.SEEDS:
        out += inputs.start_files(s) + inputs.train_inputs(s) + inputs.policy_files(s)
        out += [cells.cubes_path(s), inputs.set_file("u9", s)]
        for j in ("D40k", "X16k", "X4k"):
            out += inputs.judge_files(j, s)
    return out


def build() -> dict:
    missing = [str(p) for p in files() if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} inputs missing, first: {missing[:3]}")
    return {"sha256": {inputs.rel(p): inputs.file_sha(p) for p in files()}}


def main() -> None:
    argparse.ArgumentParser().parse_args()
    proc.write_json(cells.MANIFEST, build())
    print(f"{cells.MANIFEST.name}: {len(files())} files")


if __name__ == "__main__":
    main()
