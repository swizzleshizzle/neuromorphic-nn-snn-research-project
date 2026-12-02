"""EXP-086 search cells: EXP-085's J4V cell (mode C, k 4, goal check at 4, no-revisit, EXP-075's
held-out sets and streams, 200 scrambles), unchanged except for the judge, which is arm D at
24,000 updates. Gate R also runs this code on EXP-085's arm O judges, so a record for either arm
has exactly EXP-085's fields.

Spec: docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md, sections 6 and 7.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/086_two_step_targets/evaluate.py --device cpu --workers 12
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import time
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
cells = gatec.cells
c75, e75, g81 = gatec.c75, gatec.e75, gatec.g81

from neuromorphic.training.device import setup_device  # noqa: E402
from neuromorphic.training.lookahead import evaluate_lookahead  # noqa: E402

K = 4


def run_cell(arm, depth, seed, device, out=cells.OUT, *, root=None, name=None,
             limit_states=None) -> dict:
    torch.set_num_threads(1)
    if depth not in cells.DEPTHS:
        raise SystemExit(f"depth {depth} is not one of the registered depths {cells.DEPTHS}")
    if arm not in (cells.ARM, cells.CONTROL):
        raise SystemExit(f"unknown arm {arm!r}")
    t0 = time.time()
    out = Path(out)
    if root is None:
        root = (cells.arm_root(out) if arm == cells.ARM
                else cells.c85.arm_root(cells.CONTROL, cells.E85_OUT))
    root = Path(root)
    judge = e75.load_judge(cells.SRC_ARM, seed, root, required_updates=cells.END, device=device)
    agent, head, states, train_seed = e75.load_cell(depth, seed)
    if limit_states is not None:
        states = states[:limit_states]
    res = evaluate_lookahead(agent, head, states, depth=depth, mode="C", k=K, k_goal=K,
                             generator=torch.Generator().manual_seed(train_seed),
                             rng_seed=train_seed, imag_seed=train_seed,
                             critic=e75.JudgeCritic(judge), no_revisit=True)
    state = json.loads((c75.ckpt_dir(cells.SRC_ARM, seed, root) / "state.json").read_text())
    dev = torch.device(device)
    rec = {**res, "depth": depth, "seed": seed, "judge_seed": seed, "arm": f"J4V-{arm}",
           "judge": arm, "k": K, "k_goal": K, "mode": "C", "no_revisit": True,
           "fired4": res["first_fire_len"].get("4", 0), "judge_updates": int(state["update"]),
           "device": str(device),
           "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "torch_version": torch.__version__, "limit_states": limit_states,
           "wall_s": round(time.time() - t0, 1), "git_commit": g81._git_commit()}
    g81._write_json(out / (name or cells.search_name(arm, depth, seed)), rec)
    return rec


def pending(out=cells.OUT) -> list[tuple[int, int]]:
    """D's (depth, seed) cells without a record; depth 11 first, its cells are the longest."""
    return [(d, s) for d in sorted(cells.DEPTHS, reverse=True) for s in cells.SEEDS
            if not (Path(out) / cells.search_name(cells.ARM, d, s)).exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    jobs = pending(args.out_dir)
    print(f"EXP-086 search: {len(jobs)} cells, {args.workers} workers, on {args.device}",
          flush=True)
    # Spawn on every platform, so the VPS tests run the laptop's (Windows) start-up path.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_cell, cells.ARM, d, s, args.device, args.out_dir): (d, s)
                for d, s in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            d, s = futs[f]
            r = f.result()
            print(f"  {i}/{len(jobs)}  J4V-D d{d} s{s} solved {r['solved']}/{r['n']} "
                  f"wall {r['wall_s']}s", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
