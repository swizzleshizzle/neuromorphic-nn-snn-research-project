"""EXP-092 stages for the desktop chain, one per call. Every stage can be re-run from the top:
finished records are skipped and training continues from the last matched leg. Exit codes are
proc.py's; the last line of a stop starts with "STOP <code>:".

Usage (desktop, repo root, PYTHONPATH=src):
    python -u experiments/092_three_move_full_batch/run.py --stage gateb
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
proc = cells.load("exp092_proc", HERE / "proc.py")
handover = cells.load("exp092_handover", HERE / "handover.py")
gates = cells.load("exp092_gates", HERE / "gates.py")
manifest = cells.load("exp092_manifest", HERE / "manifest.py")

STAGES = {"inputs": lambda dev: inputs.check(manifest.files()), "gatem": lambda dev: gates.gate_m(), "gateb": gates.gate_b, "gatee": gates.gate_e,
          "gatec": handover.run, "gated": gates.gate_d, "preflight": gates.preflight,
          "train": gates.twin.run, "search": gates.search.run}


def check_commit() -> None:
    """Records from another commit would void the aggregate days later."""
    head = proc.stamp("cpu")["git_commit"]
    old = [p.name for p in sorted(Path(cells.OUT).glob("exp092_*.json"))
           if json.loads(p.read_text())["git_commit"] != head]
    if old:
        raise proc.Stop(proc.ASK, f"{len(old)} records come from another commit, first {old[0]}")


def check_stamps(device) -> None:
    """The aggregator refuses a record from another device or without the deterministic settings;
    find that out now, not after days of training."""
    for p in sorted(Path(cells.OUT).glob("exp092_*.json")):
        r = json.loads(p.read_text())
        if r["device"] != str(device) or r["deterministic"] is not True:
            raise proc.Stop(proc.ASK, f"{p.name} ran on {r['device']}, deterministic "
                                      f"{r['deterministic']}")


def run(stage, device) -> None:
    proc.check_latch()
    proc.check_pause()
    check_commit()
    proc.setup(device)  # this process stamps the gate records, so it needs the settings too
    STAGES[stage](device)
    check_stamps(device)
    print(f"stage {stage} done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=tuple(STAGES))
    ap.add_argument("--device", default=cells.DEVICE)
    a = ap.parse_args()
    if a.device != "cpu" and not cells.go_file().exists():
        raise proc.Stop(proc.ASK, "no go file; Michael has not said go")
    run(a.stage, a.device)


if __name__ == "__main__":
    proc.main_guard(main)
