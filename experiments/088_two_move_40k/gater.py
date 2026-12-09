"""EXP-088 Gate R (reuse, voiding). D32k is only an honest reference if EXP-088's code is the code
that made it.

- train: for 2 seeds picked by a fixed seed, replay EXP-087's arm D from its update-31,751
  snapshot (on the laptop) to 32,000 with EXP-088's training path (EXP-086's `train_to`, depth 2,
  batch 222), and require a judge tensor-equal to EXP-087's tracked final judge.pt.
- search: re-run one D32k depth-11 cell and one D32k random cell with EXP-088's search code into
  EXP-088's own records, which must equal EXP-087's tracked records on every field but the
  labels, wall time and commit.

Both parts run before training.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/088_two_move_40k/gater.py --part train --device cpu
    python -u experiments/088_two_move_40k/gater.py --part search --device cpu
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


evaluate = _load("exp088_evaluate", HERE / "evaluate.py")
train = evaluate.train
gatec, cells, g81, t86 = train.gatec, train.cells, train.g81, train.t86
c87 = cells.c87
gater87 = _load("exp087_gater", cells.E87 / "gater.py")
tensor_mismatches = gater87.tensor_mismatches
same_cell = gater87.same_cell

from neuromorphic.training.device import setup_device  # noqa: E402


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 2).sample(list(cells.SEEDS), 2)


def search_picks() -> list[tuple[str, int]]:
    s1, s2 = random.Random(cells.H_SEED + 3).sample(list(cells.SEEDS), 2)
    return [("d11", s1), ("rand", s2)]


def source_name(kind, s) -> str:
    """EXP-087's tracked record that the Gate R cell must equal."""
    return c87.search_name("D32k", 11, s) if kind == "d11" else c87.random_name("D32k", s)


def run_train(device, out=cells.OUT, *, e87_out=cells.E87_OUT) -> None:
    out, e87_out = Path(out), Path(e87_out)
    out.mkdir(parents=True, exist_ok=True)
    for s in train_picks():
        path = out / cells.r_train_name(s)
        if path.exists():
            continue
        exclude, probe, _ = gatec.sets(s)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "replay"
            shutil.copytree(c87.snap_dir(s, e87_out), ck)
            judge, _ = t86.train_to(ck, s, device, cells.START, target_depth=cells.TARGET_DEPTH,
                                    batch=cells.BATCH, exclude=exclude, probe=probe,
                                    log=lambda m: None)
        bad = tensor_mismatches(judge, c87.ckpt_dir(s, e87_out) / "judge.pt")
        g81._write_json(path, {"arm": cells.ARM, "seed": s, "device": str(device),
                               "equal": not bad, "mismatched": bad,
                               "git_commit": g81._git_commit()})


def run_search(device, out=cells.OUT, *, e87_out=cells.E87_OUT) -> None:
    out, e87_out = Path(out), Path(e87_out)
    for kind, s in search_picks():
        if not (e87_out / source_name(kind, s)).exists():
            raise SystemExit(f"Gate R: {source_name(kind, s)} missing")
    root = c87.arm_root(e87_out)
    for kind, s in search_picks():
        name = cells.r_search_name(kind, s)
        if (out / name).exists():
            continue
        if kind == "d11":
            evaluate.run_fixed("D32k", 11, s, device, out, name=name, root=root)
        else:
            evaluate.run_set("D32k", "rand", s, device, out, name=name, root=root)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("train", "search"), required=True)
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--e87-out", type=Path, default=cells.E87_OUT)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    (run_train if args.part == "train" else run_search)(args.device, args.out_dir,
                                                         e87_out=args.e87_out)
    print("done.")


if __name__ == "__main__":
    main()
