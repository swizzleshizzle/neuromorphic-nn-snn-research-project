"""EXP-092 preparation, run once on the LAPTOP (about 15 minutes, estimate). Everything here needs
the full cube table, or files only the laptop holds; the desktop never builds the table outside
Gate B. Into outputs/inputs/ it writes, for each seed: EXP-087's arm D at 32,000 (all four files),
the 800 random cubes with their distances, and the bundle (exclusion set, probe, Gate T's leaf
distances, held-out sets for depths 9 and 11); and Gate B's reference hash, from two builds in new
processes that must agree. The VPS then runs walks.py and manifest.py.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/092_three_move_full_batch/prepare.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import json
import random
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
proc = cells.load("exp092_proc", HERE / "proc.py")

from neuromorphic.envs.cube import SOLVED  # noqa: E402

CUBES_RNG = (f"EXP-087's {cells.N_FIRST}, then random.Random({cells.RANDOM_BASE} + seed)"
             f".sample(sorted remaining states, {cells.N_RANDOM - cells.N_FIRST})")


def sets_sha(states) -> str:
    return inputs.json_sha([list(s) for s in states])


def first_cubes(seed) -> list:
    rec = json.loads((Path(cells.E87_OUT) / cells.c87.set_name(seed)).read_text())
    states = [tuple(s) for s in rec["states"]]
    if sets_sha(states) != rec["sha256"] or len(states) != cells.N_FIRST:
        raise SystemExit(f"EXP-087's random set for seed {seed} does not match its own hash")
    return states


def draw_cubes(seed, ordered, first) -> list:
    """The first set unchanged and in place, then new cubes drawn EXP-087's way, no repeats."""
    held = set(first)
    rest = [s for s in ordered if s not in held]
    return first + random.Random(cells.RANDOM_BASE + seed).sample(
        rest, cells.N_RANDOM - len(first))


def cubes_record(seed, ordered, table) -> dict:
    states = draw_cubes(seed, ordered, first_cubes(seed))
    return {"seed": seed, "states": [inputs.enc(s) for s in states],
            "distances": [table[s] for s in states], "sha256": sets_sha(states),
            "first_sha256": sets_sha(states[:cells.N_FIRST]), "rng": CUBES_RNG}


def bundle_record(seed, provider) -> dict:
    c75 = cells.c75
    probe = c75.probe_set(seed, provider)
    exclude = c75.exclusion_set(seed, provider) | {s for s, _ in probe}
    near = [s for s, d in probe if inputs.LEAF_LO <= d <= inputs.LEAF_HI]
    return {"seed": seed, "exclude": sorted(inputs.enc(s) for s in exclude),
            "probe": [[inputs.enc(s), d] for s, d in probe],
            "leaf_distance": ["".join(format(provider.distance(x), "x") for x in inputs.leaves(s))
                              for s in near],
            "heldout": {str(d): [inputs.enc(s) for s in c75.heldout_states(d, seed, provider)]
                        for d in cells.DEPTHS}}


def copy_start(seed) -> None:
    src, dst = cells.c87.ckpt_dir(seed, cells.E87_OUT), cells.start_dir(seed)
    dst.mkdir(parents=True, exist_ok=True)
    for n in inputs.CKPT_FILES:
        shutil.copyfile(src / n, dst / n)
        if (src / n).read_bytes() != (dst / n).read_bytes():
            raise SystemExit(f"seed {seed}: {n} copy differs from the source")
    if inputs.ckpt_update(dst) != cells.START:
        raise SystemExit(f"seed {seed}: arm D is at {inputs.ckpt_update(dst)}, not {cells.START}")


def bfs_reference() -> dict:
    outs = [subprocess.run([sys.executable, "-u", str(HERE / "bfs.py")], capture_output=True,
                           text=True, check=True).stdout.strip() for _ in range(2)]
    if outs[0] != outs[1] or not outs[0].startswith("BFS "):
        raise SystemExit(f"two reference builds disagree: {outs}")
    return {"line": outs[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    from neuromorphic.envs.cube_distance import ExactBFSDistance
    for s in cells.SEEDS:
        copy_start(s)
    print("start files copied", flush=True)
    proc.write_json(cells.bfs_ref_path(), bfs_reference())
    print("Gate B reference written", flush=True)
    provider = ExactBFSDistance(max_depth=None)
    table = provider._table
    ordered = sorted(s for s in table if s != SOLVED)
    for s in cells.SEEDS:
        proc.write_json(cells.cubes_path(s), cubes_record(s, ordered, table))
        proc.write_json(cells.bundle_path(s), bundle_record(s, provider))
        print(f"  seed {s} written", flush=True)
    # The bundles must hold what the published search cells load (EXP-074's load_cell).
    e75 = cells.load("exp075_evaluate_for_92", cells.c75.HERE / "evaluate.py")
    held = inputs.Bundle(0).heldout
    for d in cells.DEPTHS:
        if held[d] != e75.load_cell(d, 0)[2]:
            raise SystemExit(f"bundle depth {d} differs from the published held-out set")
    print("done.")


if __name__ == "__main__":
    main()
