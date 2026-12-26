"""EXP-092 checks settled on the VPS, never on the desktop (spec sections 5 and 6).

Gate V: the VPS replays every seed's walks again and compares each leg's cube and walk hashes, for
both arms; both arms must end at EXP-088's D40k walk state. Gate H: every recorded solution is
replayed from the VPS's own copy of the cubes, and the 6 repeated random cells must equal their
first runs move for move. Inputs: the VPS's own files against the manifest.

Usage (VPS, repo root, PYTHONPATH=src, after copying the desktop's records here; about 1 minute
per seed for Gate V):
    python -u experiments/092_three_move_full_batch/verify.py --gate-v --seeds 0 1 2 3 4 5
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
walks = cells.load("exp092_walks", HERE / "walks.py")
search = cells.load("exp092_search", HERE / "search.py")

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move  # noqa: E402


def read(name) -> dict:
    p = Path(cells.OUT) / name
    if not p.exists():
        raise SystemExit(f"missing record {name}")
    return json.loads(p.read_text())


def gatev_name(seed) -> str:
    return f"exp092_V_s{seed}.json"


def gate_v(seed) -> dict:
    """A fresh replay against both arms' logs; independent of the list shipped to the desktop."""
    inputs.check([cells.bundle_path(seed)])
    start = walks.tracked(cells.c87.ckpt_dir(seed, cells.E87_OUT), cells.START)
    want_end = walks.tracked(cells.c88.ckpt_dir(seed, cells.E88_OUT), cells.END)
    checks, end = walks.replay(start, inputs.Bundle(seed).exclude)
    bad = [] if end == want_end else ["the replay does not end at D40k's walk state"]
    for arm in cells.ARMS:
        got = {}
        for _, b in cells.legs():
            for c in read(cells.twin_name(arm, seed, b))["checks"]:
                got[str(c["update"])] = {"batches": c["batches"], "walk": c["hash"]["walk"]}
        if set(got) != set(checks):
            bad.append(f"{arm}: checkpoints missing")
        bad += [f"{arm} update {u}: cubes differ" for u in checks if got.get(u) != checks[u]]
    return {"seed": seed, "pass": not bad, "bad": bad}


def replay_cell(rec) -> list[str]:
    """Everything wrong with one cell's recorded moves, from the VPS's own cubes."""
    states, dist, depth = search.cell_states(rec["kind"], rec["seed"])
    budget, n = 2 * depth + 3, len(states)
    if rec["set_sha256"] != inputs.json_sha([list(s) for s in states]) or rec["n"] != n:
        return ["searched other cubes than the VPS's set"]
    if len(rec["moves"]) != n or len(rec["per_state_steps"]) != n or rec["budget"] != budget:
        return ["wrong number of cubes, or budget"]
    bad, solved = [], 0
    for i, (s, moves, claimed) in enumerate(zip(states, rec["moves"], rec["per_state_steps"])):
        got = None
        for t, m in enumerate(moves, 1):
            if not m.isdigit() or int(m) >= N_ACTIONS:
                break
            s = apply_move(s, int(m))
            if s == SOLVED:
                got = t
                break
        solved += got is not None
        if got != claimed:
            bad.append(f"cube {i}: claims {claimed}, the moves give {got}")
        elif len(moves) != (claimed or budget):
            bad.append(f"cube {i}: {len(moves)} moves recorded")
        elif claimed is not None and claimed < dist[i]:
            bad.append(f"cube {i}: solved in {claimed}, closer than its distance {dist[i]}")
    if solved != rec["solved"] or abs(rec["success_rate"] - solved / n) > 1e-12:
        bad.append(f"claims {rec['solved']} solved, the moves give {solved}")
    return bad


def gate_h() -> list[str]:
    bad = []
    for judge, kind, seed, name in search.jobs():
        rec = read(name)
        if (rec["judge"], rec["kind"], rec["seed"]) != (judge, kind, seed):
            bad.append(f"{name}: holds another cell")
            continue
        bad += [f"{name}: {x}" for x in replay_cell(rec)[:2]]
        if name == cells.repeat_name(judge, seed):
            first = read(cells.search_name(judge, kind, seed))
            bad += [f"{name}: {x} differs from the first run"
                    for x in search.differences(first, rec)]
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-v", action="store_true", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cells.SEEDS))
    for s in ap.parse_args().seeds:
        rec = gate_v(s)
        proc.write_json(Path(cells.OUT) / gatev_name(s), rec)
        print(f"  Gate V seed {s} {'PASS' if rec['pass'] else rec['bad'][:3]}", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
