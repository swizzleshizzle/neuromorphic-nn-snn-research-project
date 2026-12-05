"""EXP-087 pre-flight (spec section 9). No cost guard: D's loaded cost is measured (EXP-086). It
times 20 random states for D24k on seed 0 at the 31-move budget, to price the random cells before
launch, and re-draws seed 0's set in a fresh process (`randset.py --sha 0`, which builds the BFS
table from scratch) and compares its sha with the set record. A different sha stops the chain
before training.

Usage (laptop, repo root, PYTHONPATH=src, after randset.py):
    python -u experiments/087_two_move_longer/preflight.py --device cpu
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


evaluate = _load("exp087_evaluate", HERE / "evaluate.py")
cells, g81 = evaluate.cells, evaluate.g81

from neuromorphic.training.device import setup_device  # noqa: E402

N_STATES = 20
JUDGE = "D24k"
TIMING_NAME = "exp087_preflight_rand_s0.json"


def fresh_sha(seed: int) -> str:
    out = subprocess.run([sys.executable, "-u", str(HERE / "randset.py"), "--sha", str(seed)],
                         capture_output=True, text=True, env=dict(os.environ), check=True)
    return out.stdout.strip().splitlines()[-1]


def run(device, out=cells.OUT, *, seed=0, sha_fn=None) -> dict:
    out = Path(out)
    rec_sha = json.loads((out / cells.set_name(seed)).read_text())["sha256"]
    timed = evaluate.run_random(JUDGE, seed, device, out, name=TIMING_NAME,
                                limit_states=N_STATES)
    got = (sha_fn or fresh_sha)(seed)
    det = got == rec_sha
    rec = {"seed": seed, "judge": JUDGE, "n_states": N_STATES, "wall_s": timed["wall_s"],
           "s_per_state": timed["wall_s"] / N_STATES, "sha_record": rec_sha, "sha_fresh": got,
           "sampler_deterministic": det, "launch_ok": det, "device": str(device),
           "git_commit": g81._git_commit()}
    g81._write_json(out / cells.PREFLIGHT_NAME, rec)
    return json.loads((out / cells.PREFLIGHT_NAME).read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    r = run(args.device, args.out_dir)
    print(f"pre-flight: {r['s_per_state']:.1f} s per random state ({JUDGE}, seed 0), sampler "
          f"deterministic {r['sampler_deterministic']}", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
