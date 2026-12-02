"""EXP-086 Gate H (reproducibility, voiding), as EXP-085's on the laptop. Two replays:

(a) search: 2 D cells per depth, picked by random.Random(86) before the run, are run again into
    their own records and must match the originals in every field but wall time and commit;
(b) training: only when the pre-flight found training deterministic. 2 D seeds replay from the
    update-23,751 snapshot to 24,000 and the judge must be tensor-equal to D's. Otherwise each
    pick is recorded as unavailable.

Spec: docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md, section 6.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/086_two_step_targets/gateh.py --part a --device cpu
    python -u experiments/086_two_step_targets/gateh.py --part b --device cpu
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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


gater = _load("exp086_gater", HERE / "gater.py")
train, evaluate = gater.train, gater.evaluate
gatec, cells, g81 = gater.gatec, gater.cells, gater.g81

from neuromorphic.training.device import setup_device  # noqa: E402


def search_picks() -> list[tuple[int, int]]:
    rng = random.Random(cells.H_SEED)
    return [(d, s) for d in cells.DEPTHS for s in rng.sample(list(cells.SEEDS), 2)]


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 1).sample(list(cells.SEEDS), 2)


def run_a(device, out=cells.OUT) -> None:
    out = Path(out)
    for d, s in search_picks():
        if not (out / cells.search_name(cells.ARM, d, s)).exists():
            raise SystemExit(f"Gate H (a): {cells.search_name(cells.ARM, d, s)} missing; "
                             f"run the search")
        if not (out / cells.h_search_name(d, s)).exists():
            evaluate.run_cell(cells.ARM, d, s, device, out, name=cells.h_search_name(d, s))


def run_b(device, out=cells.OUT) -> None:
    out = Path(out)
    pre = json.loads((out / cells.PREFLIGHT_NAME).read_text())
    for s in train_picks():
        path = out / cells.h_train_name(s)
        if path.exists():
            continue
        rec = {"arm": cells.ARM, "seed": s, "device": str(device), "available": False,
               "git_commit": g81._git_commit()}
        if pre.get("deterministic") is True:
            exclude, probe, _ = gatec.sets(s)
            with tempfile.TemporaryDirectory() as tmp:
                ck = Path(tmp) / "replay"
                shutil.copytree(cells.snap_dir(s, out), ck)
                judge, _ = train.train_to(ck, s, device, cells.END,
                                          target_depth=cells.TARGET_DEPTH, batch=cells.BATCH,
                                          exclude=exclude, probe=probe, log=lambda m: None)
            bad = gater.tensor_mismatches(judge, cells.ckpt_dir(s, out) / "judge.pt")
            rec.update(available=True, equal=not bad, mismatched=bad)
        g81._write_json(path, rec)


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
