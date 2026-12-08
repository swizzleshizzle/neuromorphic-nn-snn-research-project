"""EXP-088 training: arm D continues from EXP-087's update-32,000 checkpoint (Gate C's copy) to
40,000 with two-move targets at batch 222 and arm O's walk schedule (at its 30-move ceiling),
every setting unchanged. Legs: a record and a D36k judge copy at 36,000 (the copy is written
first, so the record's presence marks both), a full checkpoint snapshot at 39,751 (Gate H (b)
replays from it), a record at 40,000. Training is EXP-086's own `train_to`.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md, section 2.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/088_two_move_40k/train.py --device cpu --workers 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gatec = _load("exp088_gatec", HERE / "gatec.py")
cells = gatec.cells
g81 = gatec.g81
t86 = _load("exp086_train", cells.c87.E86 / "train.py")
c75, t75 = t86.c75, t86.t75

from neuromorphic.envs.cube import N_ACTIONS  # noqa: E402

MID_FILES = ("judge.pt", "state.json")
from neuromorphic.training.device import setup_device  # noqa: E402


def run(seed, device, out=cells.OUT, *, batch=None, sync_every=None, probe_every=None,
        draws=None, src_root=None) -> list:
    torch.set_num_threads(1)
    out = Path(out)
    ck = cells.ckpt_dir(seed, out)
    state_path = ck / "state.json"
    if not gatec.passed(seed, out) or not state_path.exists():
        raise SystemExit(f"seed {seed} has no passing Gate C record and start in {out}")
    continued_from = json.loads((out / cells.gatec_name(seed)).read_text())["continued_from"]
    exclude, probe, distance = gatec.sets(seed)
    src_root = cells.E75_OUT if src_root is None else Path(src_root)
    batch = batch or cells.BATCH
    dev = torch.device(device)
    written = []
    for n in cells.LEGS:
        snap = n == cells.SNAP_UPDATE
        done = ((cells.snap_dir(seed, out) / "state.json").exists() if snap
                else (out / cells.record_name(n, seed)).exists())
        if done:
            continue
        at = json.loads(state_path.read_text())["update"]
        if at > n:
            raise SystemExit(f"{state_path}: checkpoint is at update {at}, past leg end {n}, and "
                             f"its {'snapshot' if snap else 'record'} is missing")
        resumed_from = t75._resumed_from(ck)
        judge, res = t86.train_to(ck, seed, device, n, target_depth=cells.TARGET_DEPTH,
                                  batch=batch, exclude=exclude, probe=probe,
                                  sync_every=sync_every, probe_every=probe_every, draws=draws,
                                  src_root=src_root)
        if snap:
            t86._snapshot(ck, cells.snap_dir(seed, out))
            continue
        if n == cells.MID:
            mid = cells.mid_dir(seed, out)
            mid.mkdir(parents=True, exist_ok=True)
            for name in MID_FILES:  # state.json last: its presence marks a whole copy
                g81._copy_atomic(ck / name, mid / name)
        judge.eval()
        rec = {**res, "arm": cells.ARM, "seed": seed,
               "hidden": c75.HIDDEN[cells.SRC_ARM], "readout": judge.readout, "n_updates": n,
               "resumed_from": resumed_from, "batch": batch,
               "target_depth": cells.TARGET_DEPTH, "max_len_schedule": cells.SCHEDULE_LABEL,
               "n_actions": N_ACTIONS, "sync_every": sync_every or cells.SYNC_EVERY,
               "probe_every": probe_every or cells.PROBE_EVERY, "draws": draws or cells.DRAWS,
               "n_exclude": len(exclude), "n_probe": len(probe),
               "continued_from": continued_from,
               "s_per_update": res["wall_s"] / max(1, n - resumed_from),
               "device": str(device), "device_name": "cpu" if dev.type == "cpu" else dev.type,
               "torch_version": torch.__version__,
               "encoder_drift": t75._encoder_drift(judge.cpu(), cells.SRC_ARM, seed, src_root),
               "gate_l": gatec.measure(judge.to(dev), probe, distance, seed),
               "git_commit": g81._git_commit()}
        g81._write_json(out / cells.record_name(n, seed), rec)
        written.append(rec)
    return written


def pending(out=cells.OUT) -> list[int]:
    return [s for s in cells.SEEDS if not (Path(out) / cells.record_name(cells.END, s)).exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    jobs = pending(args.out_dir)
    print(f"EXP-088 train: {len(jobs)} seeds, {args.workers} workers, on {args.device}, "
          f"legs {cells.LEGS}", flush=True)
    # Spawn on every platform, so the VPS tests run the laptop's (Windows) start-up path.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run, s, args.device, args.out_dir): s for s in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            s = futs[f]
            for r in f.result():
                print(f"  {i}/{len(jobs)}  D s{s} u{r['n_updates']} margin "
                      f"{r['gate_l']['margin']:.4f} {r['s_per_update']:.3f} s/update", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
