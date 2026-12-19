"""EXP-090 Gate C (continuity, voiding): copy, per seed, EXP-087's arm D at update 32,000 (all four
checkpoint files: judge, target network, optimizer, and state.json with both RNG streams) into
EXP-090's own arm folder, and check the copy. D2s continues from that copy, so it starts exactly
where EXP-088's D40k and EXP-089's D3-40k started. `judge.pt` and `state.json` must also equal
the git-tracked files
(EXP-088's `tracked_bad`), so a laptop whose working files drifted from the commit cannot pass.
EXP-087's, EXP-088's and EXP-089's folders are never written.

Spec: docs/superpowers/specs/2026-12-19-exp090-batch-separation-design.md, section 6.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/090_batch_separation/gatec.py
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


gatev = _load("exp090_gatev", HERE / "gatev.py")
cells, g81, gatec88 = gatev.cells, gatev.g81, gatev.gatec88  # one module object chain

# EXP-087's training exclusion (EXP-075's set plus the seed's probe) and its Gate L call.
sets = gatec88.sets
measure = gatec88.measure
CKPT_FILES = gatec88.CKPT_FILES  # state.json last: its presence marks a whole checkpoint
_sha = gatec88._sha
tracked_bad = gatec88.tracked_bad


def gate_c(seed, e87_out=cells.E87_OUT, out=cells.OUT, *, device=cells.DEVICE,
           repo=cells.REPO) -> dict:
    out, e87_out = Path(out), Path(e87_out)
    src, dst = cells.c87.ckpt_dir(seed, e87_out), cells.ckpt_dir(seed, out)
    rec_path = out / cells.gatec_name(seed)
    if (dst / "state.json").exists():
        at = json.loads((dst / "state.json").read_text()).get("update")
        if at != cells.START:
            # A started arm is never re-copied; it must have passed when it was copied.
            if not passed(seed, out):
                raise SystemExit(f"GATE C FAILED for seed {seed}: {dst} is at update {at} with "
                                 f"no passing Gate C record")
            return json.loads(rec_path.read_text())
    bad = [f"source {n} missing" for n in CKPT_FILES if not (src / n).exists()]
    source_sha = {}
    if not bad:
        at = json.loads((src / "state.json").read_text()).get("update")
        if at != cells.START:
            bad.append(f"source is at update {at}, not {cells.START}")
    if not bad:
        source_sha = {n: _sha(src / n) for n in CKPT_FILES}
        dst.mkdir(parents=True, exist_ok=True)
        for n in CKPT_FILES:
            g81._copy_atomic(src / n, dst / n)
        bad = [f"{n} copy differs from the source" for n in CKPT_FILES
               if _sha(dst / n) != source_sha[n]]
        bad += tracked_bad(src, dst, repo)
    rec = {"seed": seed, "pass": not bad, "bad": bad, "source_sha256": source_sha,
           "continued_from": {"experiment": "EXP-087 arm D", "update": cells.START},
           "device": str(device), "git_commit": g81._git_commit()}
    out.mkdir(parents=True, exist_ok=True)
    g81._write_json(rec_path, rec)
    if bad:
        raise SystemExit(f"GATE C FAILED for seed {seed}: {bad}")
    return rec


def passed(seed, out=cells.OUT) -> bool:
    p = Path(out) / cells.gatec_name(seed)
    return p.exists() and json.loads(p.read_text()).get("pass") is True


def pending(seeds, out=cells.OUT) -> list[int]:
    return [s for s in seeds if not passed(s, out)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e87-out", type=Path, default=cells.E87_OUT)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    jobs = pending(list(cells.SEEDS), args.out_dir)
    print(f"EXP-090 Gate C: {len(jobs)} seeds", flush=True)
    failed = 0
    for s in jobs:
        try:
            gate_c(s, args.e87_out, args.out_dir)
            print(f"  seed {s}  PASS", flush=True)
        except SystemExit as e:
            failed += 1
            print(f"  seed {s}  {e}", flush=True)
    if failed:
        raise SystemExit(f"Gate C failed on {failed} seed(s): the experiment is VOID")
    print("done.")


if __name__ == "__main__":
    main()
