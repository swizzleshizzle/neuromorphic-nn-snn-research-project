"""EXP-092 Gate C and the CPU-to-GPU handover (spec section 3). `train_judge` refuses a CPU
checkpoint on a GPU, because the spike generator's state belongs to its device. For each seed this
writes one new start both arms share: EXP-087's arm D at 32,000 with the judge, target network and
optimizer files copied byte for byte and the walk state kept, plus a fresh generator on the run's
device seeded GEN_BASE + seed. Only state.json changes. Generator states are made twice, in two
processes, and must agree. The guard in src/ stays.

Usage (one process of the pair): python handover.py --device cuda --file PATH
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
proc = cells.load("exp092_proc", HERE / "proc.py")

import torch  # noqa: E402


def generator_states(device) -> dict:
    dev = proc.setup(device)
    out = {}
    for s in cells.SEEDS:
        g = torch.Generator() if dev.type == "cpu" else torch.Generator(device=dev)
        out[str(s)] = g.manual_seed(cells.GEN_BASE + s).get_state().tolist()
    return out


def generators_twice(device) -> dict:
    got = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(2):
            p = Path(tmp) / f"g{i}.json"
            proc.raise_for(proc.spawn("handover.py", "--device", device, "--file", p),
                           "generator states")
            got.append(json.loads(p.read_text()))
    if got[0] != got[1]:
        raise proc.mismatch("the two processes made different generator states")
    return got[0]


def gate_c(seed, gen_state, device) -> dict:
    src, dst = cells.start_dir(seed), cells.handover_dir(seed)
    rec_path = Path(cells.OUT) / cells.gatec_name(seed)
    inputs.check(inputs.start_files(seed))
    bad = []
    if inputs.ckpt_update(src) != cells.START:
        bad.append(f"source is at update {inputs.ckpt_update(src)}, not {cells.START}")
    # The tracked judge and state are what EXP-088's D40k started from.
    tracked = cells.c87.ckpt_dir(seed, cells.E87_OUT)
    bad += [f"{n} differs from the tracked arm D" for n in ("judge.pt", "state.json")
            if inputs.file_sha(tracked / n) != inputs.file_sha(src / n)]
    dst.mkdir(parents=True, exist_ok=True)
    for n in ("judge.pt", "jt.pt", "opt.pt"):
        shutil.copyfile(src / n, dst / n)
        if inputs.file_sha(dst / n) != inputs.file_sha(src / n):
            bad.append(f"{n} copy differs from the source")
    state = json.loads((src / "state.json").read_text())
    state["generator_state"] = gen_state
    state.pop("generator_device", None)
    if torch.device(device).type != "cpu":
        state["generator_device"] = torch.device(device).type
    proc.write_json(dst / "state.json", state)
    a, b = inputs.ckpt_hashes(src), inputs.ckpt_hashes(dst)
    bad += [f"{k} differs after the handover" for k in ("judge", "jt", "opt", "walk")
            if a[k] != b[k]]
    rec = {"seed": seed, "pass": not bad, "bad": bad, "hash": b,
           "source_sha256": {n: inputs.file_sha(src / n) for n in inputs.CKPT_FILES},
           "generator_seed": cells.GEN_BASE + seed, "update": inputs.ckpt_update(dst),
           **proc.stamp(device)}
    inputs.check(inputs.start_files(seed))
    proc.write_json(rec_path, rec)
    return rec


def run(device) -> None:
    jobs = [s for s in cells.SEEDS if not (Path(cells.OUT) / cells.gatec_name(s)).exists()]
    if not jobs:
        return
    gens = generators_twice(device)
    for s in jobs:
        rec = gate_c(s, gens[str(s)], device)
        print(f"  Gate C seed {s} {'PASS' if rec['pass'] else rec['bad']}", flush=True)
        if not rec["pass"]:
            raise proc.mismatch(f"Gate C failed for seed {s}: {rec['bad']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--file", type=Path, required=True)
    args = ap.parse_args()
    proc.write_json(args.file, generator_states(args.device))


if __name__ == "__main__":
    proc.main_guard(main)
