"""EXP-086 Gate R (reuse, voiding): EXP-085's arm O is D's control only if this run's code is the
code that produced it. Two parts, picks fixed by random.Random before the run:

(train) 2 seeds: O replays from its update-23,751 snapshot to 24,000 with EXP-086's training code
    at target depth 1 and batch 1000, and the judge must be tensor-equal to O's tracked final
    judge.pt. Runs before training.
(search) one O cell per depth is re-run from O's tracked final judge with EXP-086's search code
    and must match EXP-085's record in every field but wall time and commit (the aggregator
    compares). Runs beside Gate H (a).

Spec: docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md, section 6.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/086_two_step_targets/gater.py --part train --device cpu
    python -u experiments/086_two_step_targets/gater.py --part search --device cpu
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import shutil
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load("exp086_train", HERE / "train.py")
evaluate = _load("exp086_evaluate", HERE / "evaluate.py")
gatec = train.gatec
cells = train.cells
c85, g81 = cells.c85, gatec.g81

from neuromorphic.training.device import setup_device  # noqa: E402

IGNORED = ("wall_s", "git_commit")


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 2).sample(list(cells.SEEDS), 2)


def search_picks() -> list[tuple[int, int]]:
    seeds = random.Random(cells.H_SEED + 3).sample(list(cells.SEEDS), len(cells.DEPTHS))
    return list(zip(cells.DEPTHS, seeds))


def same(a: dict, b: dict) -> bool:
    strip = lambda r: {k: v for k, v in r.items() if k not in IGNORED}  # noqa: E731
    return strip(a) == strip(b)


def tensor_mismatches(judge, want_path: Path) -> list[str]:
    got = {k: v.detach().cpu() for k, v in judge.state_dict().items()}
    want = torch.load(want_path, map_location="cpu")
    return sorted(k for k in set(got) | set(want)
                  if k not in got or k not in want or not torch.equal(got[k], want[k]))


def run_train(device, out=cells.OUT, *, e85_out=cells.E85_OUT) -> None:
    out, e85_out = Path(out), Path(e85_out)
    out.mkdir(parents=True, exist_ok=True)
    for s in train_picks():
        path = out / cells.r_train_name(s)
        if path.exists():
            continue
        exclude, probe, _ = gatec.sets(s)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "replay"
            shutil.copytree(c85.snap_dir(cells.CONTROL, s, e85_out), ck)
            judge, _ = train.train_to(ck, s, device, cells.END,
                                      target_depth=cells.CONTROL_TARGET_DEPTH,
                                      batch=cells.CONTROL_BATCH, exclude=exclude, probe=probe,
                                      log=lambda m: None)
        bad = tensor_mismatches(judge, c85.ckpt_dir(cells.CONTROL, s, e85_out) / "judge.pt")
        g81._write_json(path, {"arm": cells.CONTROL, "seed": s, "device": str(device),
                               "equal": not bad, "mismatched": bad,
                               "git_commit": g81._git_commit()})


def run_search(device, out=cells.OUT, *, e85_out=cells.E85_OUT) -> None:
    out, e85_out = Path(out), Path(e85_out)
    for d, s in search_picks():
        if not (e85_out / c85.search_name(cells.CONTROL, d, s)).exists():
            raise SystemExit(f"Gate R: {c85.search_name(cells.CONTROL, d, s)} missing")
        name = cells.r_search_name(d, s)
        if not (out / name).exists():
            evaluate.run_cell(cells.CONTROL, d, s, device, out,
                              root=c85.arm_root(cells.CONTROL, e85_out), name=name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("train", "search"), required=True)
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--e85-out", type=Path, default=cells.E85_OUT)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    (run_train if args.part == "train" else run_search)(args.device, args.out_dir,
                                                         e85_out=args.e85_out)
    print("done.")


if __name__ == "__main__":
    main()
