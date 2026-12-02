"""EXP-086 pre-flight (spec section 10), on the laptop before the chain trains: from seed 0's
start, train D 100 updates twice, each in its own process, and record whether the two judges end
tensor-equal (it decides Gate H (b)) and D's s/update; then time O (target depth 1, batch 1000)
over the same 100 updates. The cost guard: launch_ok is false when D's s/update is more than 1.5x
O's, and the chain then stops and asks.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/086_two_step_targets/preflight.py --device cpu
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load("exp086_train", HERE / "train.py")
gatec, cells, g81 = train.gatec, train.cells, train.g81
rebase85, c85 = gatec.rebase85, cells.c85

from neuromorphic.training.device import setup_device  # noqa: E402

N_PREFLIGHT = 100
WALL_NAME = "train_wall.json"


def _arm(which):
    return ((cells.TARGET_DEPTH, cells.BATCH) if which == "D"
            else (cells.CONTROL_TARGET_DEPTH, cells.CONTROL_BATCH))


def train_once(ck: Path, seed: int, device, which: str) -> None:
    """One pre-flight run in the calling process; the training wall goes to WALL_NAME (the BFS
    sets and the judge build are outside it)."""
    depth, batch = _arm(which)
    exclude, probe, _ = gatec.sets(seed)
    _, res = train.train_to(ck, seed, device, cells.START + N_PREFLIGHT, target_depth=depth,
                            batch=batch, exclude=exclude, probe=probe, log=lambda m: None)
    (ck / WALL_NAME).write_text(json.dumps({"wall_s": res["wall_s"]}))


def _in_subprocess(ck: Path, seed: int, device, which: str):
    """Gate H (b) compares two processes, so each pre-flight run gets a fresh process too."""
    subprocess.run([sys.executable, "-u", str(HERE / "preflight.py"), "--part", "train-once",
                    "--which", which, "--ck", str(ck), "--seed", str(seed), "--device",
                    str(device)], check=True)
    return (torch.load(ck / "judge.pt", map_location="cpu"),
            json.loads((ck / WALL_NAME).read_text())["wall_s"])


def run(device, out=cells.OUT, *, seed=0, e85_out=cells.E85_OUT, train_fn=None) -> dict:
    out = Path(out)
    processes = 1 if train_fn else 2
    train_fn = train_fn or _in_subprocess
    got = {}
    with tempfile.TemporaryDirectory() as tmp:
        for k, which in (("d1", "D"), ("d2", "D"), ("o", "O")):
            ck = Path(tmp) / k
            rebase85.write_rebased(c85.start_dir(seed, e85_out), ck, seed, torch.device(device))
            got[k] = train_fn(ck, seed, device, which)
    (a, wa), (b, wb), (_, wo) = got["d1"], got["d2"], got["o"]
    equal = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    sd, so = min(wa, wb) / N_PREFLIGHT, wo / N_PREFLIGHT
    ratio = sd / so
    rec = {"device": str(device), "seed": seed, "n_updates": N_PREFLIGHT,
           "deterministic": bool(equal), "processes": processes, "s_per_update_d": sd,
           "s_per_update_o": so, "ratio": ratio, "cost_guard": cells.COST_GUARD,
           "launch_ok": ratio <= cells.COST_GUARD, "git_commit": g81._git_commit()}
    out.mkdir(parents=True, exist_ok=True)
    g81._write_json(out / cells.PREFLIGHT_NAME, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("run", "train-once"), default="run")
    ap.add_argument("--which", choices=("D", "O"))
    ap.add_argument("--ck", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    if args.part == "train-once":
        train_once(args.ck, args.seed, args.device, args.which)
        return
    if (args.out_dir / cells.PREFLIGHT_NAME).exists():
        print("pre-flight: already recorded", flush=True)
        return
    r = run(args.device, args.out_dir, seed=args.seed)
    print(f"pre-flight: deterministic {r['deterministic']}, D {r['s_per_update_d']:.3f} s/update, "
          f"O {r['s_per_update_o']:.3f}, ratio {r['ratio']:.2f}, launch_ok {r['launch_ok']}",
          flush=True)
    print("done.")


if __name__ == "__main__":
    main()
