"""EXP-089 Gate R (reuse, voiding): EXP-088's D40k is the control, reused, so it must reproduce
under EXP-089's code before D3 trains.

Train part: 2 seeds of D replayed from EXP-088's update-39,751 snapshot (laptop only) to 40,000
with two-move targets at batch 222 (D's own settings, `cells.R_TARGET_DEPTH` and `cells.R_BATCH`,
never D3's), tensor-equal to EXP-088's tracked final `judge.pt`.
Search part: one D40k depth-11 cell and one D40k U cell re-run into EXP-089's own records, equal
to EXP-088's (compared by the aggregator with EXP-087's `same_cell`).
Label VOID (REFERENCE NOT REPRODUCED).

Spec: docs/superpowers/specs/2026-12-15-exp089-three-move-targets-design.md, section 6.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/089_three_move_targets/gater.py --part train
    python -u experiments/089_three_move_targets/gater.py --part search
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


evaluate = _load("exp089_evaluate", HERE / "evaluate.py")
train = evaluate.train
gatec, cells, g81, t86 = train.gatec, train.cells, train.g81, train.t86
c88 = cells.c88
gater87 = _load("exp087_gater_for_89", cells.c88.E87 / "gater.py")
tensor_mismatches = gater87.tensor_mismatches
same_cell = gater87.same_cell

from neuromorphic.training.device import setup_device  # noqa: E402


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 2).sample(list(cells.SEEDS), 2)


def search_picks() -> list[tuple[str, int]]:
    s1, s2 = random.Random(cells.H_SEED + 3).sample(list(cells.SEEDS), 2)
    return [("d11", s1), ("U", s2)]


def source_name(kind, s) -> str:
    """EXP-088's tracked record that the Gate R cell must equal."""
    return (c88.search_name("D40k", 11, s) if kind == "d11"
            else c88.set_cell_name("D40k", "U", s))


def run_train(device, out=cells.OUT, *, e88_out=cells.E88_OUT) -> None:
    out, e88_out = Path(out), Path(e88_out)
    out.mkdir(parents=True, exist_ok=True)
    for s in train_picks():
        path = out / cells.r_train_name(s)
        if path.exists():
            continue
        exclude, probe, _ = gatec.sets(s)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "replay"
            shutil.copytree(c88.snap_dir(s, e88_out), ck)
            judge, _ = t86.train_to(ck, s, device, cells.END, target_depth=cells.R_TARGET_DEPTH,
                                    batch=cells.R_BATCH, exclude=exclude, probe=probe,
                                    log=lambda m: None)
        bad = tensor_mismatches(judge, c88.ckpt_dir(s, e88_out) / "judge.pt")
        g81._write_json(path, {"arm": "D", "seed": s, "device": str(device),
                               "target_depth": cells.R_TARGET_DEPTH, "batch": cells.R_BATCH,
                               "equal": not bad, "mismatched": bad,
                               "git_commit": g81._git_commit()})


def run_search(device, out=cells.OUT, *, e88_out=cells.E88_OUT) -> None:
    out, e88_out = Path(out), Path(e88_out)
    for kind, s in search_picks():
        if not (e88_out / source_name(kind, s)).exists():
            raise SystemExit(f"Gate R: {source_name(kind, s)} missing")
    root = c88.arm_root(e88_out)
    for kind, s in search_picks():
        name = cells.r_search_name(kind, s)
        if (out / name).exists():
            continue
        if kind == "d11":
            evaluate.run_fixed("D40k", 11, s, device, out, name=name, root=root)
        else:
            evaluate.run_set("D40k", "U", s, device, out, name=name, root=root)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("train", "search"), required=True)
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--e88-out", type=Path, default=cells.E88_OUT)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    (run_train if args.part == "train" else run_search)(args.device, args.out_dir,
                                                         e88_out=args.e88_out)
    print("done.")


if __name__ == "__main__":
    main()
