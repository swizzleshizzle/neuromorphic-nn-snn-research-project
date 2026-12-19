"""EXP-090 Gate R (reuse, voiding): EXP-089's D3-40k and EXP-088's D40k are reused, so they
must reproduce under EXP-090's code before D2s trains.

Train part: 2 seeds of D3 replayed from EXP-089's update-39,751 snapshot (laptop only) to 40,000
with three-move targets at batch 50 (D3's own settings, `cells.R_TARGET_DEPTH` and
`cells.R_BATCH`, never D2s's), tensor-equal to EXP-089's tracked final `judge.pt`.
Search part: one D3-40k and one D40k depth-9 cell re-run into EXP-090's own records, equal to
their source records (compared by the aggregator with EXP-087's `same_cell`).
Label VOID (REFERENCE NOT REPRODUCED).

Spec: docs/superpowers/specs/2026-12-19-exp090-batch-separation-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/090_batch_separation/gater.py --part train
    python -u experiments/090_batch_separation/gater.py --part search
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


evaluate = _load("exp090_evaluate", HERE / "evaluate.py")
train = evaluate.train
gatec, cells, g81, t86 = train.gatec, train.cells, train.g81, train.t86
c88, c89 = cells.c88, cells.c89
gater87 = _load("exp087_gater_for_90", cells.c88.E87 / "gater.py")
tensor_mismatches = gater87.tensor_mismatches
same_cell = gater87.same_cell

from neuromorphic.training.device import setup_device  # noqa: E402


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 2).sample(list(cells.SEEDS), 2)


def search_picks() -> list[tuple[str, int]]:
    s1, s2 = random.Random(cells.H_SEED + 3).sample(list(cells.SEEDS), 2)
    return [("D3-40k", s1), ("D40k", s2)]


def source(judge, s) -> Path:
    """The tracked depth-9 record the Gate R cell must equal."""
    if judge == "D3-40k":
        return Path(cells.E89_OUT) / c89.search_name("D3-40k", 9, s)
    return Path(cells.E88_OUT) / c88.search_name("D40k", 9, s)


def run_train(device, out=cells.OUT, *, e89_out=cells.E89_OUT) -> None:
    out, e89_out = Path(out), Path(e89_out)
    out.mkdir(parents=True, exist_ok=True)
    for s in train_picks():
        path = out / cells.r_train_name(s)
        if path.exists():
            continue
        exclude, probe, _ = gatec.sets(s)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "replay"
            shutil.copytree(c89.snap_dir(s, e89_out), ck)
            judge, _ = t86.train_to(ck, s, device, cells.END, target_depth=cells.R_TARGET_DEPTH,
                                    batch=cells.R_BATCH, exclude=exclude, probe=probe,
                                    log=lambda m: None)
        bad = tensor_mismatches(judge, c89.ckpt_dir(s, e89_out) / "judge.pt")
        g81._write_json(path, {"arm": "D3", "seed": s, "device": str(device),
                               "target_depth": cells.R_TARGET_DEPTH, "batch": cells.R_BATCH,
                               "equal": not bad, "mismatched": bad,
                               "git_commit": g81._git_commit()})


def run_search(device, out=cells.OUT) -> None:
    out = Path(out)
    for judge, s in search_picks():
        if not source(judge, s).exists():
            raise SystemExit(f"Gate R: {source(judge, s)} missing")
    for judge, s in search_picks():
        name = cells.r_search_name(judge, s)
        if not (out / name).exists():
            evaluate.run_fixed(judge, 9, s, device, out, name=name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("train", "search"), required=True)
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    (run_train if args.part == "train" else run_search)(args.device, args.out_dir)
    print("done.")


if __name__ == "__main__":
    main()
