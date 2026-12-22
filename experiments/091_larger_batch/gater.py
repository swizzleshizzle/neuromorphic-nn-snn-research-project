"""EXP-091 Gate R (reuse, voiding): EXP-088's D40k is reused, so it must reproduce under EXP-091's
code before D444 trains.

Train part: 2 seeds of D replayed from EXP-088's update-39,751 snapshot (laptop only) to 40,000
with two-move targets at batch 222 (D's own settings, `cells.R_TARGET_DEPTH` and
`cells.R_BATCH`, never D444's), tensor-equal to EXP-088's tracked final `judge.pt`.
Search part: one D40k depth-9 cell and one D40k random cell re-run into EXP-091's own records,
equal to their source records (compared by the aggregator with EXP-087's `same_cell`).
Label VOID (REFERENCE NOT REPRODUCED).

Spec: docs/superpowers/specs/2026-12-22-exp091-larger-batch-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/091_larger_batch/gater.py --part train
    python -u experiments/091_larger_batch/gater.py --part search
"""

from __future__ import annotations

import argparse
import importlib.util
import multiprocessing
import random
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


evaluate = _load("exp091_evaluate", HERE / "evaluate.py")
train = evaluate.train
gatec, cells, g81, t86 = train.gatec, train.cells, train.g81, train.t86
c88 = cells.c88
gater87 = _load("exp087_gater_for_91", cells.c88.E87 / "gater.py")
tensor_mismatches = gater87.tensor_mismatches
same_cell = gater87.same_cell

from neuromorphic.training.device import setup_device  # noqa: E402


def train_picks() -> list[int]:
    return random.Random(cells.H_SEED + 2).sample(list(cells.SEEDS), 2)


def search_picks() -> list[tuple[str, str, int]]:
    s1, s2 = random.Random(cells.H_SEED + 3).sample(list(cells.SEEDS), 2)
    return [("D40k", "d9", s1), ("D40k", "rand", s2)]


def source(judge, kind, s) -> Path:
    """The tracked EXP-088 record the Gate R cell must equal."""
    if kind == "d9":
        return Path(cells.E88_OUT) / c88.search_name(judge, 9, s)
    return Path(cells.E88_OUT) / c88.set_cell_name(judge, kind, s)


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


def _cell(judge, kind, s, device, out) -> None:
    """One Gate R cell (module level, so a spawned worker can unpickle it)."""
    name = cells.r_search_name(judge, kind, s)
    if kind == "d9":
        evaluate.run_fixed(judge, 9, s, device, out, name=name)
    else:
        evaluate.run_set(judge, kind, s, device, out, name=name)


def run_search(device, out=cells.OUT, *, workers=2) -> None:
    """Both cells side by side (the random one takes about 3.5 h, the depth-9 one about 1 h)."""
    out = Path(out)
    for judge, kind, s in search_picks():
        if not source(judge, kind, s).exists():
            raise SystemExit(f"Gate R: {source(judge, kind, s)} missing")
    jobs = [(j, k, s) for j, k, s in search_picks()
            if not (out / cells.r_search_name(j, k, s)).exists()]
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for f in [pool.submit(_cell, j, k, s, device, out) for j, k, s in jobs]:
            f.result()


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
