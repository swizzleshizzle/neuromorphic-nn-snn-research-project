"""EXP-086 training: arm D continues X16k from O's exact start (Gate C) to 24,000 updates with
two-move targets at batch 222 and arm O's walk schedule, every other EXP-085 setting unchanged.
Legs: a record at 20,000, a full checkpoint snapshot at 23,751 (Gate H (b) replays from it), a
record at 24,000. `train_to` also trains with one-move targets at batch 1000, which is how Gate R
replays arm O.

Spec: docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md, sections 2, 3 and 6.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/086_two_step_targets/train.py --device cpu --workers 4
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


gatec = _load("exp086_gatec", HERE / "gatec.py")
cells = gatec.cells  # one module object, so a patched constant reaches every module
c75, t75, g81 = gatec.c75, gatec.t75, gatec.g81

from neuromorphic.envs.cube import N_ACTIONS  # noqa: E402
from neuromorphic.training import value_iteration as vi  # noqa: E402
from neuromorphic.training.device import setup_device  # noqa: E402


def train_to(ck: Path, seed: int, device, n_updates: int, *, target_depth: int, batch: int,
             exclude=frozenset(), probe=None, sync_every=None, probe_every=None, draws=None,
             src_root=None, log=print):
    """Train the checkpoint in `ck` to `n_updates` on arm O's walk schedule; returns (judge,
    train_judge's result). The pretrained judge is built first, as EXP-075's run does."""
    judge = c75.make_judge(seed, cells.SRC_ARM, cells.E75_OUT if src_root is None else src_root)
    res = vi.train_judge(
        judge, t75.VI_ARM, n_updates=n_updates, batch=batch, max_len=cells.max_len_schedule(),
        n_actions=N_ACTIONS, exclude=exclude, probe=probe if probe is not None else [],
        seed=seed, sync_every=sync_every or cells.SYNC_EVERY,
        probe_every=probe_every or cells.PROBE_EVERY, draws=draws or cells.DRAWS, ckpt_dir=ck,
        log=log, device=device, target_depth=target_depth)
    return judge, res


def _snapshot(ck: Path, snap: Path) -> None:
    snap.mkdir(parents=True, exist_ok=True)
    for name in gatec.CKPT_FILES:  # state.json last: its presence marks a whole snapshot
        g81._copy_atomic(ck / name, snap / name)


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
        judge, res = train_to(ck, seed, device, n, target_depth=cells.TARGET_DEPTH, batch=batch,
                              exclude=exclude, probe=probe, sync_every=sync_every,
                              probe_every=probe_every, draws=draws, src_root=src_root)
        if snap:
            _snapshot(ck, cells.snap_dir(seed, out))
            continue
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
    print(f"EXP-086 train: {len(jobs)} seeds, {args.workers} workers, on {args.device}, "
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
