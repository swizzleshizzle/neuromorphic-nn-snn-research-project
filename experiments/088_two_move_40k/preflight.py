"""EXP-088 pre-flight (spec section 9). No timing pre-flight: EXP-087 measured every cell type
under load. It rebuilds seed 0's U and K in a fresh process (`sets.py --sha 0`, which replays the
whole walk stream and builds the BFS table from scratch) and compares the shas with the sets
record (Gate S's determinism part). A different sha stops the chain before training.

Usage (laptop, repo root, PYTHONPATH=src, after sets.py):
    python -u experiments/088_two_move_40k/preflight.py --device cpu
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


gatev = _load("exp088_gatev", HERE / "gatev.py")
gateh, gater = gatev.gateh, gatev.gater
cells, g81 = gater.cells, gater.g81


def fresh_sha(seed: int) -> str:
    out = subprocess.run([sys.executable, "-u", str(HERE / "sets.py"), "--sha", str(seed)],
                         capture_output=True, text=True, env=dict(os.environ), check=True)
    return out.stdout.strip().splitlines()[-1]


def run(device, out=cells.OUT, *, seed=0, sha_fn=None) -> dict:
    out = Path(out)
    sets_rec = json.loads((out / cells.sets_name(seed)).read_text())
    rec_sha = f"{sets_rec['sha256']['U']}:{sets_rec['sha256']['K']}"
    got = (sha_fn or fresh_sha)(seed)
    det = got == rec_sha
    rec = {"seed": seed, "sha_record": rec_sha, "sha_fresh": got, "builder_deterministic": det,
           "launch_ok": det, "device": str(device), "git_commit": g81._git_commit()}
    g81._write_json(out / cells.PREFLIGHT_NAME, rec)
    return json.loads((out / cells.PREFLIGHT_NAME).read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    r = run(args.device, args.out_dir)
    print(f"pre-flight: set builder deterministic {r['builder_deterministic']}", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
