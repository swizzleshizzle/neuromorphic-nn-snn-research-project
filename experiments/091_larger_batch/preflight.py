"""EXP-091 timing pre-flight (spec section 10). Two-move targets at batch 444 are new, so their cost
is unmeasured (expected about 9.5 s per update). Seed 0 of D444 runs 100 updates from its update-32,000 start with seeds 1 to 3
alongside (4 processes, the training load), each from a temporary copy of its start, so the arm
folder is never advanced; the updates are thrown away. `launch_ok` is False when seed 0 takes
more than 13 s per update (training over about 3.6 days), and the chain then stops and asks
Michael; if he approves, an override file `exp091_preflight_approved.txt` in the outputs folder
lets the chain past the stop. The record is written once and kept: a relaunch never re-measures.

Usage (laptop, repo root, PYTHONPATH=src, after Gate C):
    python -u experiments/091_larger_batch/preflight.py --device cpu
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gateh = _load("exp091_gateh", HERE / "gateh.py")
gater = gateh.gater
gatec, cells, g81, t86 = gater.gatec, gater.cells, gater.g81, gater.t86

from neuromorphic.training.device import setup_device  # noqa: E402


def time_one(seed, device, out=cells.OUT, updates=cells.PREFLIGHT_UPDATES, *,
             src_root=None) -> float:
    """Seconds per update of D444 for `updates` updates from a temporary copy of its start."""
    torch.set_num_threads(1)
    at = json.loads((cells.ckpt_dir(seed, out) / "state.json").read_text())["update"]
    if at != cells.START:
        # Final review Important 1: a relaunch after training began would time zero updates.
        raise SystemExit(f"pre-flight: seed {seed}'s arm is at update {at}, not at its start "
                         f"{cells.START}")
    exclude, probe, _ = gatec.sets(seed)
    kw = {} if src_root is None else {"src_root": src_root}
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "preflight"
        shutil.copytree(cells.ckpt_dir(seed, out), ck,
                        ignore=shutil.ignore_patterns(f"snap_u{cells.SNAP_UPDATE}"))
        _, res = t86.train_to(ck, seed, device, cells.START + updates,
                              target_depth=cells.TARGET_DEPTH, batch=cells.BATCH,
                              exclude=exclude, probe=probe, log=lambda m: None, **kw)
    return res["wall_s"] / updates


def _pool_runner(seeds, *, device, out, updates, workers) -> dict:
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {s: pool.submit(time_one, s, device, out, updates) for s in seeds}
        return {s: f.result() for s, f in futs.items()}


def run(device, out=cells.OUT, *, updates=cells.PREFLIGHT_UPDATES,
        seeds=cells.PREFLIGHT_SEEDS, workers=4, runner=None) -> dict:
    out = Path(out)
    if (out / cells.PREFLIGHT_NAME).exists():
        # Measured once: a relaunch keeps the first record (and so an approved slow launch).
        return json.loads((out / cells.PREFLIGHT_NAME).read_text())
    seeds = list(seeds)
    times = (runner or _pool_runner)(seeds, device=device, out=out, updates=updates,
                                     workers=workers)
    s0 = times[seeds[0]]
    rec = {"seed": seeds[0], "seeds": seeds, "updates": updates, "s_per_update": s0,
           "others": {str(s): times[s] for s in seeds[1:]}, "max_s": cells.PREFLIGHT_MAX_S,
           "launch_ok": s0 <= cells.PREFLIGHT_MAX_S,
           "est_training_h": s0 * (cells.END - cells.START) * 3 / 3600,
           "device": str(device), "git_commit": g81._git_commit()}
    out.mkdir(parents=True, exist_ok=True)
    g81._write_json(out / cells.PREFLIGHT_NAME, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    r = run(args.device, args.out_dir)
    print(f"pre-flight: seed 0 {r['s_per_update']:.3f} s/update (others {r['others']}), "
          f"training about {r['est_training_h']:.1f} h, launch_ok {r['launch_ok']}", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
