"""EXP-087 search cells.

Fixed depth: EXP-086's J4V cell (mode C, k 4, goal check at 4, no-revisit, EXP-075's held-out
sets and streams, 200 scrambles, budget 2*depth + 3), unchanged except for the judge. Run for
D32k at depths 9 and 11, and by Gate R for D24k.

Random cubes: the same search over the seed's 200 uniformly drawn states (randset.py), with the
seed's depth-9 policy agent, head and stream (the ones EXP-075's depth-11 cell uses), and one
budget for every state: `evaluate_lookahead(depth=14)`, whose limit is 2*14 + 3 = 31 moves. The
returned optimality uses that depth, so the record replaces it with sum(true distance) /
sum(steps) over solved states; per-state outcomes come from replaying the recorded trace.

Spec: docs/superpowers/specs/2026-12-05-exp087-two-move-longer-random-cubes-design.md, sections
2 and 6.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/087_two_move_longer/evaluate.py --device cpu --workers 12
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


gatec = _load("exp087_gatec", HERE / "gatec.py")
cells, randset, g81 = gatec.cells, gatec.randset, gatec.g81
e86 = _load("exp086_evaluate", cells.E86 / "evaluate.py")
e75 = e86.e75

from neuromorphic.envs.cube import SOLVED, apply_move  # noqa: E402
from neuromorphic.training.device import setup_device  # noqa: E402
from neuromorphic.training.lookahead import evaluate_lookahead  # noqa: E402

K = 4


def outcomes(states, trace) -> list:
    """Per state: the step on which the recorded moves reach solved, or None."""
    out = []
    for st, tr in zip(states, trace):
        s, got = tuple(st), None
        for t, (action, _fired, _logits) in enumerate(tr, 1):
            s = apply_move(s, int(action))
            if s == SOLVED:
                got = t
                break
        out.append(got)
    return out


def true_optimality(steps, distances) -> float:
    pairs = [(d, t) for t, d in zip(steps, distances) if t is not None]
    total = sum(t for _, t in pairs)
    return sum(d for d, _ in pairs) / total if total else 0.0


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
    g81._write_json(out / (name or cells.search_name(judge, depth, seed)), rec)
    return rec


def run_random(judge, seed, device, out=cells.OUT, *, name=None, limit_states=None,
               root=None) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    out = Path(out)
    rs = json.loads((out / cells.set_name(seed)).read_text())
    states = [tuple(s) for s in rs["states"]]
    distances = list(rs["distances"])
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
        raise SystemExit(f"random cell {judge} s{seed}: replayed outcomes give "
                         f"{sum(t is not None for t in steps)} solved, the search {res['solved']}")
    rec = {**res, "optimality": true_optimality(steps, distances), "depth": None,
           **_common(judge, seed, device, res, _state(root, seed), t0, limit_states),
           "set": "random", "budget": cells.BUDGET, "per_state_steps": steps,
           "distances": distances, "set_sha256": randset.states_sha(states)}
    g81._write_json(out / (name or cells.random_name(judge, seed)), rec)
    return rec


def pending(out=cells.OUT) -> list[tuple]:
    """Cells without a record, longest first: random cells, then depth 11, then depth 9."""
    out = Path(out)
    jobs = [("rand", j, None, s) for j in cells.JUDGES for s in cells.SEEDS
            if not (out / cells.random_name(j, s)).exists()]
    jobs += [("fixed", "D32k", d, s) for d in sorted(cells.DEPTHS, reverse=True)
             for s in cells.SEEDS if not (out / cells.search_name("D32k", d, s)).exists()]
    return jobs


def run_job(job, device, out):
    kind, judge, depth, seed = job
    if kind == "rand":
        return run_random(judge, seed, device, out)
    return run_fixed(judge, depth, seed, device, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cells.DEVICE)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    setup_device(args.device)
    jobs = pending(args.out_dir)
    print(f"EXP-087 search: {len(jobs)} cells, {args.workers} workers, on {args.device}",
          flush=True)
    # Spawn on every platform, so the VPS tests run the laptop's (Windows) start-up path.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_job, j, args.device, args.out_dir): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            kind, judge, depth, seed = futs[f]
            r = f.result()
            where = "rand" if kind == "rand" else f"d{depth}"
            print(f"  {i}/{len(jobs)}  J4V-{judge} {where} s{seed} solved {r['solved']}/{r['n']} "
                  f"wall {r['wall_s']}s", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
