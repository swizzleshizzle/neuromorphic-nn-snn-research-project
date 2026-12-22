"""EXP-091 Gate H (reproducibility, voiding). (a) One D444-40k random cell re-run must equal its
record; the search stage runs it alongside the 36 cells (evaluate.pending), and part a here only
fills it in if missing. (b) 2 seeds of D444 replayed from the update-39,751 snapshot to 40,000
(two-move targets, batch 444) must be tensor-equal to the final judge. Label VOID (NOT
REPRODUCIBLE).

Spec: docs/superpowers/specs/2026-12-22-exp091-larger-batch-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/091_larger_batch/gateh.py --part a
    python -u experiments/091_larger_batch/gateh.py --part b
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gater = _load("exp091_gater", HERE / "gater.py")
evaluate, train = gater.evaluate, gater.train
gatec, cells, g81, t86 = gater.gatec, gater.cells, gater.g81, gater.t86

from neuromorphic.training.device import setup_device  # noqa: E402


def search_picks() -> list[int]:
    return random.Random(cells.H_SEED).sample(list(cells.SEEDS), 1)


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 1).sample(list(cells.SEEDS), 2)


def run_a(device, out=cells.OUT) -> None:
    out = Path(out)
    for s in search_picks():
        if not (out / cells.set_cell_name("D444-40k", "rand", s)).exists():
            raise SystemExit(f"Gate H (a): {cells.set_cell_name('D444-40k', 'rand', s)} missing; "
                             f"run the search")
    for s in search_picks():
        name = cells.h_search_name("rand", s)
        if not (out / name).exists():
            evaluate.run_set("D444-40k", "rand", s, device, out, name=name)


def run_b(device, out=cells.OUT) -> None:
    out = Path(out)
    for s in train_picks():
        path = out / cells.h_train_name(s)
        if path.exists():
            continue
        exclude, probe, _ = gatec.sets(s)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "replay"
            shutil.copytree(cells.snap_dir(s, out), ck)
            judge, _ = t86.train_to(ck, s, device, cells.END, target_depth=cells.TARGET_DEPTH,
                                    batch=cells.BATCH, exclude=exclude, probe=probe,
                                    log=lambda m: None)
        bad = gater.tensor_mismatches(judge, cells.ckpt_dir(s, out) / "judge.pt")
        g81._write_json(path, {"arm": cells.ARM, "seed": s, "device": str(device),
                               "equal": not bad, "mismatched": bad,
                               "git_commit": g81._git_commit()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("a", "b"), required=True)
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    (run_a if args.part == "a" else run_b)(args.device, args.out_dir)
    print("done.")


if __name__ == "__main__":
    main()
