"""EXP-092 Gate V's independent side (spec section 5, check 2), run on the VPS before the run: replay
each seed's walks from EXP-087's tracked random state at 32,000 to 40,000 and hash every training
cube, checkpoint by checkpoint. The replay must end at EXP-088's tracked D40k walk state, which
also proves the laptop's exclusion set. The desktop checks each leg against these hashes as it
goes; verify.py replays and compares again at the end.

Usage (VPS, repo root, PYTHONPATH=src):
    python -u experiments/092_three_move_full_batch/walks.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import json
import random

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
proc = cells.load("exp092_proc", HERE / "proc.py")

from neuromorphic.envs.cube import N_ACTIONS  # noqa: E402
from neuromorphic.training import value_iteration as vi  # noqa: E402


def rstate(rng) -> list:
    v, internal, gauss = rng.getstate()
    return [v, list(internal), gauss]


def replay(start_state, exclude) -> tuple[dict, list]:
    """({update: {"batches", "walk"}}, end random state) over every leg."""
    rng = random.Random()
    rng.setstate((start_state[0], tuple(start_state[1]), start_state[2]))
    sched, digest, out = cells.max_len_schedule(), inputs.BatchDigest(), {}
    for a, b in cells.legs():
        ends = set(cells.checkpoints(a, b))
        for u in range(a, b):
            digest.add(vi.random_walk_states(cells.BATCH, sched(u), rng, N_ACTIONS, exclude))
            if u + 1 in ends:
                out[str(u + 1)] = {"batches": digest.take(),
                                   "walk": inputs.json_sha(rstate(rng))}
    return out, rstate(rng)


def tracked(root_dir, update) -> list:
    st = json.loads((Path(root_dir) / "state.json").read_text())
    if st["update"] != update:
        raise SystemExit(f"{root_dir} is at update {st['update']}, not {update}")
    return st["random_state"]


def record(seed) -> dict:
    start = tracked(cells.c87.ckpt_dir(seed, cells.E87_OUT), cells.START)
    want = tracked(cells.c88.ckpt_dir(seed, cells.E88_OUT), cells.END)
    checks, end = replay(start, inputs.Bundle(seed).exclude)
    return {"seed": seed, "checks": checks, "end_matches_d40k": end == want}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    for s in cells.SEEDS:
        if cells.walks_path(s).exists():
            continue
        rec = record(s)
        if not rec["end_matches_d40k"]:
            raise SystemExit(f"seed {s}: the replay does not end at D40k's walk state; the "
                             f"exclusion set or the schedule is wrong")
        proc.write_json(cells.walks_path(s), rec)
        print(f"  seed {s} written", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
