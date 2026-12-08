"""EXP-088 Gate V at 40,000 (voiding): after training, each seed's D40k state.json must hold the
random state the replay predicted (`replay_state_u40000` in the sets record), at update 40,000.
The sets were drawn from that replay, so a training stream that drifted from it voids the
never-seen claim. Runs as its own chain stage right after training, so a mismatch stops the run
before the search; the aggregator checks it again.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/088_two_move_40k/gatev.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gateh = _load("exp088_gateh", HERE / "gateh.py")
gater = gateh.gater
cells, g81 = gater.cells, gater.g81


def seed_ok(seed, out=cells.OUT) -> bool:
    out = Path(out)
    st_path, rec_path = cells.ckpt_dir(seed, out) / "state.json", out / cells.sets_name(seed)
    if not st_path.exists() or not rec_path.exists():
        return False
    st = json.loads(st_path.read_text())
    rec = json.loads(rec_path.read_text())
    return (st.get("update") == cells.END
            and st.get("random_state") == rec.get("replay_state_u40000"))


def check(out=cells.OUT, *, write=True) -> dict:
    per = {str(s): seed_ok(s, out) for s in cells.SEEDS}
    rec = {"pass": all(per.values()), "per_seed": per, "git_commit": g81._git_commit()}
    if write:
        g81._write_json(Path(out) / cells.GATE_V40_NAME, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    r = check(args.out_dir)
    print(f"Gate V at 40,000: {'PASS' if r['pass'] else 'FAIL'} {r['per_seed']}", flush=True)
    if not r["pass"]:
        raise SystemExit(1)
    print("done.")


if __name__ == "__main__":
    main()
