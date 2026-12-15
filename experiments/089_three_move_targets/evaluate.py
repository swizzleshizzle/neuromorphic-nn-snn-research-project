"""EXP-089 search cells.

Fixed depth: EXP-088's J4V cell (mode C, k 4, goal check at 4, no-revisit, EXP-075's held-out
sets and streams, 200 scrambles, budget 2*depth + 3), unchanged except for the judge. Run for
D3-40k at depths 9 and 11, and by Gate R for D40k (EXP-088's judge, never re-searched otherwise).

Set cells: EXP-088's set search (the seed's depth-9 policy agent, head and stream, one 31-move
budget, per-state outcomes replayed from the trace, true-distance optimality) over: `rand`,
EXP-087's random set for the seed; `U` and `K`, EXP-088's never-seen and seen sets (from
EXP-088's tracked `exp088_sets_s<seed>.json`, which must have passed).

Spec: docs/superpowers/specs/2026-12-15-exp089-three-move-targets-design.md, sections 3 and 7.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/089_three_move_targets/evaluate.py --device cpu --workers 12
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One chain of module objects (evaluate -> train -> gatec -> gatev -> cells), so a patched
# constant reaches every module.
train = _load("exp089_train", HERE / "train.py")
gatec = train.gatec
cells, g81 = gatec.cells, gatec.g81
sets88 = gatec.gatec88.sets_mod
e87 = _load("exp087_evaluate_for_89", cells.c88.E87 / "evaluate.py")
e75 = e87.e75
outcomes, true_optimality = e87.outcomes, e87.true_optimality

from neuromorphic.training.device import setup_device  # noqa: E402
from neuromorphic.training.lookahead import evaluate_lookahead  # noqa: E402

K = 4
# Spec section 11: 60 cells. Set cells (about 3 h each) first, then depth 11, then depth 9.
SET_CELLS = (("D3-40k", "rand"), ("D3-40k", "U"), ("D3-40k", "K"))
FIXED_CELLS = (("D3-40k", 11), ("D3-40k", 9))


def _common(judge, seed, device, res, state, t0, limit_states) -> dict:
    dev = torch.device(device)
    return {"seed": seed, "judge_seed": seed, "arm": f"J4V-{judge}", "judge": judge, "k": K,
            "k_goal": K, "mode": "C", "no_revisit": True,
            "fired4": res["first_fire_len"].get("4", 0), "judge_updates": int(state["update"]),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "torch_version": torch.__version__, "limit_states": limit_states,
            "wall_s": round(time.time() - t0, 1), "git_commit": g81._git_commit()}


def _judge(judge, seed, device, out, root):
    if judge not in cells.JUDGES:
        raise SystemExit(f"unknown judge {judge!r}; valid: {cells.JUDGES}")
    root = Path(root) if root is not None else cells.judge_root(judge, out)
    net = e75.load_judge(cells.SRC_ARM, seed, root, required_updates=cells.judge_updates(judge),
                         device=device)
    return net, root


def _state(root, seed) -> dict:
    return json.loads((cells.c75.ckpt_dir(cells.SRC_ARM, seed, root) / "state.json").read_text())


def run_fixed(judge, depth, seed, device, out=cells.OUT, *, name=None, root=None) -> dict:
    torch.set_num_threads(1)
    if depth not in cells.DEPTHS:
        raise SystemExit(f"depth {depth} is not one of the registered depths {cells.DEPTHS}")
    t0 = time.time()
    out = Path(out)
    net, root = _judge(judge, seed, device, out, root)
    agent, head, states, train_seed = e75.load_cell(depth, seed)
    res = evaluate_lookahead(agent, head, states, depth=depth, mode="C", k=K, k_goal=K,
                             generator=torch.Generator().manual_seed(train_seed),
                             rng_seed=train_seed, imag_seed=train_seed,
                             critic=e75.JudgeCritic(net), no_revisit=True)
    rec = {**res, "depth": depth, **_common(judge, seed, device, res, _state(root, seed), t0, None),
           "set": "fixed", "budget": 2 * depth + 3}
    out.mkdir(parents=True, exist_ok=True)
    g81._write_json(out / (name or cells.search_name(judge, depth, seed)), rec)
    return rec


def set_states(kind, seed) -> tuple[list, list, str]:
    """(states, true distances, record label) of the seed's set of this kind."""
    if kind == "rand":
        rs = json.loads((Path(cells.E87_OUT) / cells.c87.set_name(seed)).read_text())
        return [tuple(s) for s in rs["states"]], list(rs["distances"]), "random"
    if kind in ("U", "K"):
        rs = json.loads((Path(cells.E88_OUT) / cells.c88.sets_name(seed)).read_text())
        if rs.get("pass") is not True:
            raise SystemExit(f"{cells.c88.sets_name(seed)} failed EXP-088's Gate V or Gate S; "
                             f"no {kind} cell")
        return [tuple(s) for s in rs[kind]], list(rs["distances"][kind]), kind
    raise SystemExit(f"unknown set kind {kind!r}; valid: {cells.SET_KINDS}")


def run_set(judge, kind, seed, device, out=cells.OUT, *, name=None, root=None,
            limit_states=None) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    out = Path(out)
    states, distances, label = set_states(kind, seed)
    if limit_states is not None:
        states, distances = states[:limit_states], distances[:limit_states]
    net, root = _judge(judge, seed, device, out, root)
    agent, head, _states, train_seed = e75.load_cell(9, seed)
    trace: list = []
    res = evaluate_lookahead(agent, head, states, depth=cells.BUDGET_DEPTH, mode="C", k=K,
                             k_goal=K, generator=torch.Generator().manual_seed(train_seed),
                             rng_seed=train_seed, imag_seed=train_seed,
                             critic=e75.JudgeCritic(net), no_revisit=True, trace=trace)
    steps = outcomes(states, trace)
    if sum(t is not None for t in steps) != res["solved"]:
        raise SystemExit(f"{kind} cell {judge} s{seed}: replayed outcomes give "
                         f"{sum(t is not None for t in steps)} solved, the search {res['solved']}")
    rec = {**res, "optimality": true_optimality(steps, distances), "depth": None,
           **_common(judge, seed, device, res, _state(root, seed), t0, limit_states),
           "set": label, "budget": cells.BUDGET, "per_state_steps": steps,
           "distances": distances, "set_sha256": sets88.sets_sha(states)}
    out.mkdir(parents=True, exist_ok=True)
    g81._write_json(out / (name or cells.set_cell_name(judge, kind, seed)), rec)
    return rec


def pending(out=cells.OUT) -> list[tuple]:
    """Cells without a record, longest first: set cells, then depth 11, then depth 9."""
    out = Path(out)
    jobs = [("set", j, k, s) for j, k in SET_CELLS for s in cells.SEEDS
            if not (out / cells.set_cell_name(j, k, s)).exists()]
    for depth in sorted(cells.DEPTHS, reverse=True):
        jobs += [("fixed", j, d, s) for j, d in FIXED_CELLS if d == depth for s in cells.SEEDS
                 if not (out / cells.search_name(j, d, s)).exists()]
    return jobs


def run_job(job, device, out):
    kind, judge, what, seed = job
    if kind == "set":
        return run_set(judge, what, seed, device, out)
    return run_fixed(judge, what, seed, device, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    jobs = pending(args.out_dir)
    print(f"EXP-089 search: {len(jobs)} cells, {args.workers} workers, on {args.device}",
          flush=True)
    # Spawn on every platform, so the VPS tests run the laptop's (Windows) start-up path.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_job, j, args.device, args.out_dir): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            kind, judge, what, seed = futs[f]
            r = f.result()
            where = what if kind == "set" else f"d{what}"
            print(f"  {i}/{len(jobs)}  J4V-{judge} {where} s{seed} solved {r['solved']}/{r['n']} "
                  f"wall {r['wall_s']}s", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
