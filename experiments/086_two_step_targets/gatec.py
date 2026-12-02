"""EXP-086 Gate C (continuity, voiding): rebuild, per seed, the exact start EXP-085's arm O began
from, as arm D's first checkpoint, and check it.

EXP-085's rebase copied X16k's judge.pt, jt.pt and opt.pt unchanged from its start/ folder and
rewrote state.json, keeping the walk RNG state, the update count and the probes and restarting the
encoding stream from `rebase_seed(seed)`. D is rebased the same way with EXP-085's own
`write_rebased`. Before that, start/'s four files must hash equal to the `source_sha256` in
EXP-085's tracked `exp085_rebase_O_s<seed>.json`; after it, D's files and state are checked field
by field. EXP-085's folders are never written.

Spec: docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md, sections 4 and 6.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/086_two_step_targets/gatec.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cells = _load("exp086_cells", HERE / "cells.py")
c85 = cells.c85
rebase85 = _load("exp085_rebase", cells.E85 / "rebase.py")
gatec85 = rebase85.gatec
c75, t75, e75, g81 = gatec85.c75, gatec85.t75, gatec85.e75, gatec85.g81

# EXP-085's training exclusion (EXP-075's set plus the seed's probe) and its Gate L call.
sets = gatec85.sets
measure = gatec85.measure

CKPT_FILES = ("judge.pt", "jt.pt", "opt.pt", "state.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_start(seed, e85_out) -> list[str]:
    """start/'s four files against EXP-085's rebase record for arm O."""
    start = c85.start_dir(seed, e85_out)
    rec_path = Path(e85_out) / c85.rebase_name(cells.CONTROL, seed)
    if not rec_path.exists():
        return [f"{rec_path.name} missing"]
    want = json.loads(rec_path.read_text()).get("source_sha256", {})
    bad = []
    for name in CKPT_FILES:
        if not (start / name).exists():
            bad.append(f"start {name} missing")
        elif _sha(start / name) != want.get(name):
            bad.append(f"start {name} differs from O's rebase record")
    return bad


def check_rebuilt(seed, e85_out, out) -> list[str]:
    start, d = c85.start_dir(seed, e85_out), cells.ckpt_dir(seed, out)
    bad = [f"{n} differs from the start" for n in rebase85.TENSOR_FILES
           if _sha(d / n) != _sha(start / n)]
    s0 = json.loads((start / "state.json").read_text())
    s1 = json.loads((d / "state.json").read_text())
    gen = torch.Generator().manual_seed(rebase85.rebase_seed(seed)).get_state().tolist()
    for key, want in (("update", cells.START), ("random_state", s0["random_state"]),
                      ("probes", s0["probes"]), ("generator_state", gen)):
        if s1.get(key) != want:
            bad.append(f"state.json {key} is not O's start")
    if "generator_device" in s1:
        bad.append("state.json carries a generator_device")
    return bad


def gate_c(seed, e85_out=cells.E85_OUT, out=cells.OUT, *, device=cells.DEVICE) -> dict:
    out, e85_out = Path(out), Path(e85_out)
    d = cells.ckpt_dir(seed, out)
    rec_path = out / cells.gatec_name(seed)
    if (d / "state.json").exists():
        at = json.loads((d / "state.json").read_text()).get("update")
        if at != cells.START:
            # A started arm is never rebuilt; it must have passed when it was built.
            if not passed(seed, out):
                raise SystemExit(f"GATE C FAILED for seed {seed}: {d} is at update {at} with "
                                 f"no passing Gate C record")
            return json.loads(rec_path.read_text())
    bad = check_start(seed, e85_out)
    start_update = None
    if not bad:
        start_update = json.loads((c85.start_dir(seed, e85_out) / "state.json").read_text()
                                  ).get("update")
        if start_update != cells.START:
            bad.append(f"start is at update {start_update}, not {cells.START}")
    if not bad:
        rebase85.write_rebased(c85.start_dir(seed, e85_out), d, seed, torch.device(device))
        bad = check_rebuilt(seed, e85_out, out)
    rec = {"seed": seed, "pass": not bad, "bad": bad, "start_update": start_update,
           "rebase_seed": rebase85.rebase_seed(seed), "formula": rebase85.FORMULA,
           "continued_from": {"experiment": "EXP-085 start", "update": cells.START},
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
    ap.add_argument("--e85-out", type=Path, default=cells.E85_OUT)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    jobs = pending(list(cells.SEEDS), args.out_dir)
    print(f"EXP-086 Gate C: {len(jobs)} seeds", flush=True)
    failed = 0
    for s in jobs:
        try:
            gate_c(s, args.e85_out, args.out_dir)
            print(f"  seed {s}  PASS", flush=True)
        except SystemExit as e:
            failed += 1
            print(f"  seed {s}  {e}", flush=True)
    if failed:
        raise SystemExit(f"Gate C failed on {failed} seed(s): the experiment is VOID")
    print("done.")


if __name__ == "__main__":
    main()
