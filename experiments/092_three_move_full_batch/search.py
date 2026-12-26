"""EXP-092: one search cell, in its own process (spec section 7): EXP-091's J4V search (mode C, k 4,
goal check at 4, no-revisit), unchanged, with every state's moves recorded so the VPS can replay
the claimed solutions (Gate H).

Kinds: rand (the seed's 800 cubes, 31 moves), rand200 (the first 200, which are EXP-087's), d9 and
d11 (EXP-075's held-out sets, from the bundle), u9 (EXP-083's unseen depth-9 cubes, Gate E). Every
kind uses the seed's depth-9 policy agent, head and stream, as EXP-075 to EXP-091 did.
`policy` is EXP-070's load_cell without its cube-table build.

Usage: python search.py --judge D3g-40k --kind rand --seed 0 --device cuda [--name RECORD]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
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
import torch.nn as nn  # noqa: E402

from neuromorphic.analysis.ablate import AblatedConcept  # noqa: E402
from neuromorphic.training.cube_baseline import (  # noqa: E402
    feature_width, make_agent, resolve_seed,
)
from neuromorphic.training.lookahead import evaluate_lookahead  # noqa: E402

e87 = cells.load("exp087_evaluate_for_92", cells.c88.E87 / "evaluate.py")
e75 = e87.e75
outcomes, true_optimality = e87.outcomes, e87.true_optimality
KINDS = ("rand", "rand200", "d9", "d11", "u9")


def policy(seed):
    """(agent, head, train seed) of the published depth-9 policy cell."""
    c70 = cells.c75.c70
    cfg = c70.published_config(9, seed)
    agent = make_agent(cfg)
    width = feature_width(cfg)
    head = AblatedConcept(nn.Linear(width, cfg.n_actions), None, width=width)
    head.load_state_dict(torch.load(c70.head_path(9, seed), map_location="cpu"))
    return agent, head, resolve_seed(cfg, "train")


def cell_states(kind, seed) -> tuple[list, list, int]:
    """(states, true distances, the depth that sets the move budget 2*depth + 3)."""
    if kind in ("rand", "rand200"):
        states, dist = inputs.cubes(seed)
        n = cells.N_FIRST if kind == "rand200" else cells.N_RANDOM
        return states[:n], dist[:n], cells.BUDGET_DEPTH
    if kind in ("d9", "d11"):
        d = int(kind[1:])
        states = inputs.Bundle(seed).heldout[d]
        return states, [d] * len(states), d
    if kind == "u9":
        rec = json.loads(inputs.set_file(kind, seed).read_text())
        states = [tuple(s) for s in rec["sets"]["9"]]
        return states, [9] * len(states), 9
    raise ValueError(f"unknown cell kind {kind!r}; valid: {KINDS}")


def _judge_ok(judge, seed) -> None:
    """The judge file against the manifest, or (an arm of this run) its training record."""
    if judge not in cells.ARM_JUDGE.values():
        inputs.check(inputs.judge_files(judge, seed))
        return
    arm = judge[:3]
    rec = json.loads((Path(cells.OUT) / cells.train_name(arm, seed)).read_text())
    path = inputs.judge_files(judge, seed)[0]
    if inputs.file_sha(path) != rec["judge_sha256"]:
        raise inputs.InputMismatch(f"{judge} s{seed}: judge.pt differs from its training record")


def run_cell(judge, kind, seed, device, *, name=None, limit=None) -> dict:
    proc.check_pause()
    dev = proc.setup(device)
    t0 = time.time()
    files = inputs.policy_files(seed) + [inputs.set_file(kind, seed)]
    inputs.check(files)
    _judge_ok(judge, seed)
    net = e75.load_judge(cells.SRC_ARM, seed, cells.judge_root(judge),
                         required_updates=cells.judge_updates(judge), device=dev)
    states, distances, depth = cell_states(kind, seed)
    if limit is not None:
        states, distances = states[:limit], distances[:limit]
    agent, head, train_seed = policy(seed)
    trace: list = []
    res = evaluate_lookahead(agent, head, states, depth=depth, mode="C", k=cells.K,
                             k_goal=cells.K, generator=torch.Generator().manual_seed(train_seed),
                             rng_seed=train_seed, imag_seed=train_seed,
                             critic=e75.JudgeCritic(net), no_revisit=True, trace=trace)
    steps = outcomes(states, trace)
    if sum(t is not None for t in steps) != res["solved"]:
        raise RuntimeError(f"replayed outcomes give {sum(t is not None for t in steps)} solved, "
                           f"the search {res['solved']}")
    rec = {**res, "optimality": true_optimality(steps, distances), "judge": judge, "kind": kind,
           "seed": seed, "budget": 2 * depth + 3, "limit": limit,
           "judge_updates": cells.judge_updates(judge),
           "judge_sha256": inputs.file_sha(inputs.judge_files(judge, seed)[0]),
           "per_state_steps": steps, "distances": distances,
           "moves": ["".join(str(a) for a, _f, _l in tr) for tr in trace],
           "set_sha256": inputs.json_sha([list(s) for s in states]),
           "wall_s": round(time.time() - t0, 1), **proc.stamp(dev)}
    inputs.check(files)
    _judge_ok(judge, seed)
    proc.write_json(Path(cells.OUT) / (name or cells.search_name(judge, kind, seed)), rec)
    return rec


SAME = ("moves", "per_state_steps", "solved", "set_sha256", "judge_sha256", "n", "budget")


def differences(a, b) -> list[str]:
    """The fields in which two runs of one cell differ (Gates D and H: cube for cube)."""
    return [k for k in SAME if a[k] != b[k]]


def jobs() -> list[tuple[str, str, int, str]]:
    """Every search cell, longest first: random cells, Gate H's repeats, depth 11, depth 9."""
    both = [(cells.ARM_JUDGE[a], a) for a in cells.ARMS]
    out = [(j, "rand", s, cells.search_name(j, "rand", s)) for s in cells.SEEDS for j, _ in both]
    out += [(j, "rand", s, cells.repeat_name(j, s)) for j, a in both for s in cells.repeat_picks(a)]
    for kind in ("d11", "d9"):
        out += [(j, kind, s, cells.search_name(j, kind, s)) for s in cells.SEEDS for j, _ in both]
    return out


def spawn_cell(judge, kind, seed, device, name) -> dict:
    """The cell's record, from a new process unless it exists."""
    path = Path(cells.OUT) / name
    if not path.exists():
        proc.check_pause()
        proc.raise_for(proc.spawn("search.py", "--judge", judge, "--kind", kind, "--seed", seed,
                                  "--device", device, "--name", name), f"{judge} {kind} s{seed}")
    return json.loads(path.read_text())


def run(device) -> None:
    todo = jobs()
    for i, (judge, kind, seed, name) in enumerate(todo, 1):
        done = (Path(cells.OUT) / name).exists()
        if done and not name.startswith("exp092_H_"):
            continue  # an existing repeat is still compared: a restart may have skipped that
        r = spawn_cell(judge, kind, seed, device, name)
        if not done:
            print(f"  {i}/{len(todo)} {judge} {kind} s{seed} solved {r['solved']}/{r['n']} "
                  f"wall {r['wall_s']} s", flush=True)
        if name.startswith("exp092_H_"):
            first = json.loads((Path(cells.OUT) / cells.search_name(judge, kind, seed)).read_text())
            bad = differences(first, r)
            if bad:
                raise proc.mismatch(f"{judge} s{seed}: the repeated random cell differs in {bad}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, choices=cells.JUDGES)
    ap.add_argument("--kind", required=True, choices=KINDS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    run_cell(a.judge, a.kind, a.seed, a.device, name=a.name)


if __name__ == "__main__":
    proc.main_guard(main)
