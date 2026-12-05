"""EXP-087 Gate H (reproducibility, voiding): (a) one D32k depth-11 cell and one D32k random cell
re-run into their own records must equal the run's; (b) 2 seeds of D32k replay from the
update-31,751 snapshot to 32,000 and must be tensor-equal to the run's final judge. EXP-086's
pre-flight found D's training deterministic across processes on this laptop, so (b) always runs.

Spec: docs/superpowers/specs/2026-12-05-exp087-two-move-longer-random-cubes-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/087_two_move_longer/gateh.py --part a --device cpu
    python -u experiments/087_two_move_longer/gateh.py --part b --device cpu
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


gater = _load("exp087_gater", HERE / "gater.py")
train, evaluate = gater.train, gater.evaluate
gatec, cells, g81, t86 = gater.gatec, gater.cells, gater.g81, gater.t86

from neuromorphic.training.device import setup_device  # noqa: E402


def search_picks() -> list[tuple[str, int]]:
    s1, s2 = random.Random(cells.H_SEED).sample(list(cells.SEEDS), 2)
    return [("d11", s1), ("rand", s2)]


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 1).sample(list(cells.SEEDS), 2)


def _source(kind, s) -> str:
    return cells.search_name("D32k", 11, s) if kind == "d11" else cells.random_name("D32k", s)


def run_a(device, out=cells.OUT) -> None:
    out = Path(out)
    for kind, s in search_picks():
        if not (out / _source(kind, s)).exists():
            raise SystemExit(f"Gate H (a): {_source(kind, s)} missing; run the search")
    for kind, s in search_picks():
        name = cells.h_search_name(kind, s)
        if (out / name).exists():
            continue
        if kind == "d11":
            evaluate.run_fixed("D32k", 11, s, device, out, name=name)
        else:
            evaluate.run_random("D32k", s, device, out, name=name)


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
