"""EXP-088 Gate H (reproducibility, voiding): (a) one D40k depth-11 cell and one D40k U cell
re-run into their own records must equal the run's; (b) 2 seeds of D40k replay from the
update-39,751 snapshot to 40,000 and must be tensor-equal to the run's final judge.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/088_two_move_40k/gateh.py --part a --device cpu
    python -u experiments/088_two_move_40k/gateh.py --part b --device cpu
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


gater = _load("exp088_gater", HERE / "gater.py")
evaluate, train = gater.evaluate, gater.train
gatec, cells, g81, t86 = gater.gatec, gater.cells, gater.g81, gater.t86

from neuromorphic.training.device import setup_device  # noqa: E402


def search_picks() -> list[tuple[str, int]]:
    s1, s2 = random.Random(cells.H_SEED).sample(list(cells.SEEDS), 2)
    return [("d11", s1), ("U", s2)]


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 1).sample(list(cells.SEEDS), 2)


def source_name(kind, s) -> str:
    return (cells.search_name("D40k", 11, s) if kind == "d11"
            else cells.set_cell_name("D40k", "U", s))


def run_a(device, out=cells.OUT) -> None:
    out = Path(out)
    for kind, s in search_picks():
        if not (out / source_name(kind, s)).exists():
            raise SystemExit(f"Gate H (a): {source_name(kind, s)} missing; run the search")
    for kind, s in search_picks():
        name = cells.h_search_name(kind, s)
        if (out / name).exists():
            continue
        if kind == "d11":
            evaluate.run_fixed("D40k", 11, s, device, out, name=name)
        else:
            evaluate.run_set("D40k", "U", s, device, out, name=name)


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
