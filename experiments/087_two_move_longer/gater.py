"""EXP-087 Gate R (reuse, voiding). D24k is only an honest reference if EXP-087's code is the code
that made it.

- train: for 2 seeds picked by a fixed seed, replay EXP-086's arm D from its update-23,751
  snapshot (on the laptop) to 24,000 with EXP-087's training path (EXP-086's `train_to`, depth 2,
  batch 222), and require a judge tensor-equal to EXP-086's tracked final judge.pt. Runs before
  training.
- search: re-run one D24k cell per depth with EXP-087's search code into EXP-087's own record,
  which must equal EXP-086's tracked record on every field but the labels, wall time and commit.

Spec: docs/superpowers/specs/2026-12-05-exp087-two-move-longer-random-cubes-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/087_two_move_longer/gater.py --part train --device cpu
    python -u experiments/087_two_move_longer/gater.py --part search --device cpu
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


train = _load("exp087_train", HERE / "train.py")
evaluate = _load("exp087_evaluate", HERE / "evaluate.py")
gatec, cells, g81, t86 = train.gatec, train.cells, train.g81, train.t86
gater86 = _load("exp086_gater", cells.E86 / "gater.py")
tensor_mismatches = gater86.tensor_mismatches

from neuromorphic.training.device import setup_device  # noqa: E402

# EXP-087 labels the judge D24k and adds set/budget; neither is a result.
IGNORED = ("wall_s", "git_commit", "arm", "judge", "set", "budget")


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 2).sample(list(cells.SEEDS), 2)


def search_picks() -> list[tuple[int, int]]:
    seeds = random.Random(cells.H_SEED + 3).sample(list(cells.SEEDS), len(cells.DEPTHS))
    return list(zip(cells.DEPTHS, seeds))


def same_cell(a: dict, b: dict) -> bool:
    strip = lambda r: {k: v for k, v in r.items() if k not in IGNORED}  # noqa: E731
    return strip(a) == strip(b)


def run_train(device, out=cells.OUT, *, e86_out=cells.E86_OUT) -> None:
    out, e86_out = Path(out), Path(e86_out)
    out.mkdir(parents=True, exist_ok=True)
    for s in train_picks():
        path = out / cells.r_train_name(s)
        if path.exists():
            continue
        exclude, probe, _ = gatec.sets(s)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "replay"
            shutil.copytree(cells.c86.snap_dir(s, e86_out), ck)
            judge, _ = t86.train_to(ck, s, device, cells.START, target_depth=cells.TARGET_DEPTH,
                                    batch=cells.BATCH, exclude=exclude, probe=probe,
                                    log=lambda m: None)
        bad = tensor_mismatches(judge, cells.c86.ckpt_dir(s, e86_out) / "judge.pt")
        g81._write_json(path, {"arm": cells.ARM, "seed": s, "device": str(device),
                               "equal": not bad, "mismatched": bad,
                               "git_commit": g81._git_commit()})


def run_search(device, out=cells.OUT, *, e86_out=cells.E86_OUT) -> None:
    out, e86_out = Path(out), Path(e86_out)
    for d, s in search_picks():
        if not (e86_out / cells.c86.search_name("D", d, s)).exists():
            raise SystemExit(f"Gate R: {cells.c86.search_name('D', d, s)} missing")
    for d, s in search_picks():
        name = cells.r_search_name(d, s)
        if not (out / name).exists():
            evaluate.run_fixed("D24k", d, s, device, out, name=name,
                               root=cells.c86.arm_root(e86_out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("train", "search"), required=True)
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--e86-out", type=Path, default=cells.E86_OUT)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    (run_train if args.part == "train" else run_search)(args.device, args.out_dir,
                                                         e86_out=args.e86_out)
    print("done.")


if __name__ == "__main__":
    main()
