"""EXP-088 sets: replay arm D's whole training walk stream from update 0 to 40,000, check it
against the tracked checkpoints (Gate V), and draw each seed's never-seen (U) and seen (K) sets
(Gate S's membership half).

`vi.train_judge` draws every walk from one `random.Random(seed)` that nothing else draws from, and
the walks do not depend on the model, so replaying the batches gives every state any training
batch will ever hold, including the 8000 updates this experiment has not yet run. The stream has
two stages (cells.walk_plan): updates 0 to 16,000 at batch 1000 and walks up to 14 moves with
EXP-075's exclusion set; 16,000 to 40,000 at batch 222 on O's schedule with the exclusion set plus
the seed's probe states. Gate V proves the replay is the training stream: its random state must
equal the tracked state.json at 4000 (EXP-075), 16,000 (EXP-082), 24,000 (EXP-086) and 32,000
(EXP-087), and, after training, D40k's own at 40,000 (gatev.py, from `replay_state_u40000`).

"Seen" means appeared as a batch state (the states that get a gradient). The seen sets are held
in memory only, never written: `seen_k` holds states seen by update 32,000 and `late` the states
first seen after it. U: no batch through 40,000. K: a batch by 32,000. Both: outside the exclusion
set and the probe, not solved, distances 9 to 13 by quota.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md, sections 2
and 5.

Usage (repo root, PYTHONPATH=src):
    python -u experiments/088_two_move_40k/sets.py --workers 4
    python -u experiments/088_two_move_40k/sets.py --sha 0    # the pre-flight's fresh build
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cells = _load("exp088_cells", HERE / "cells.py")
c75 = cells.c75

from neuromorphic.envs.cube import N_ACTIONS, SOLVED  # noqa: E402
from neuromorphic.training import value_iteration as vi  # noqa: E402

KINDS = ("U", "K")
BASES = {"U": cells.U_BASE, "K": cells.K_BASE}
RNG_FORMULA = {k: f"random.Random({BASES[k]} + 1000 * distance + seed).shuffle(sorted "
                  f"candidates), first quota" for k in KINDS}


def _rstate(rng) -> list:
    """A random state in state.json's JSON form."""
    v, internal, gauss = rng.getstate()
    return [v, list(internal), gauss]


def replay(seed, base_exclude, full_exclude, ends, *, k_by=cells.K_BY, plan=cells.walk_plan,
           walk=vi.random_walk_states):
    """Replay updates 0 to max(ends). Returns (seen_k, late, at): batch states through update
    k_by, batch states first seen after it, and the random state after each update in `ends`."""
    rng, seen_k, late, at = random.Random(seed), set(), set(), {}
    for u in range(max(ends)):
        batch, max_len, stage = plan(u)
        states = walk(batch, max_len, rng, N_ACTIONS,
                      base_exclude if stage == "base" else full_exclude)
        if u < k_by:
            seen_k.update(states)
        else:
            late.update(s for s in states if s not in seen_k)
        if u + 1 in ends:
            at[u + 1] = _rstate(rng)
    return seen_k, late, at


def pick(cands, kind, depth, seed, k) -> list:
    """Sort, shuffle by the registered seed of this kind and distance, keep the first k."""
    out = sorted(cands)
    random.Random(BASES[kind] + 1000 * depth + seed).shuffle(out)
    return out[:k]


def choose(table, seen_k, late, full_exclude, seed, quotas=cells.QUOTAS) -> dict:
    """U and K by quota, ordered by distance then pick order."""
    cand = {k: {d: [] for d in quotas} for k in KINDS}
    for s, d in table.items():
        if d not in quotas or s == SOLVED or s in full_exclude:
            continue
        if s in seen_k:
            cand["K"][d].append(s)
        elif s not in late:
            cand["U"][d].append(s)
    return {k: [s for d in sorted(quotas) for s in pick(cand[k][d], k, d, seed, quotas[d])]
            for k in KINDS}


def candidates(table, seen_k, late, full_exclude, quotas=cells.QUOTAS) -> dict:
    out = {k: {str(d): 0 for d in quotas} for k in KINDS}
    for s, d in table.items():
        if d in quotas and s != SOLVED and s not in full_exclude:
            if s in seen_k:
                out["K"][str(d)] += 1
            elif s not in late:
                out["U"][str(d)] += 1
    return out


def check_sets(chosen, table, seen_k, late, full_exclude, quotas=cells.QUOTAS) -> dict:
    """Gate S's membership half, independent of the picker: quotas by true distance, no repeats,
    no U-K overlap, no solved or excluded state, every U state unseen through 40,000 (neither in
    seen_k nor in late), every K state seen by 32,000."""
    bad = []
    for k in KINDS:
        states = [tuple(s) for s in chosen[k]]
        got = {d: 0 for d in quotas}
        for s in states:
            d = table.get(s)
            if d in got:
                got[d] += 1
            else:
                bad.append(f"{k}: {s} at distance {d}, outside {sorted(quotas)}")
        if got != dict(quotas):
            bad.append(f"{k}: counts by distance {got}, quotas {dict(quotas)}")
        if len(set(states)) != len(states):
            bad.append(f"{k}: repeated states")
        for s in states:
            if s == SOLVED:
                bad.append(f"{k}: holds the solved state")
            if s in full_exclude:
                bad.append(f"{k}: {s} is in the exclusion set or probe")
            if k == "U" and (s in seen_k or s in late):
                bad.append(f"U: {s} was in a training batch by 40,000")
            if k == "K" and s not in seen_k:
                bad.append(f"K: {s} was not in a training batch by 32,000")
    overlap = {tuple(s) for s in chosen["U"]} & {tuple(s) for s in chosen["K"]}
    if overlap:
        bad.append(f"U and K share {len(overlap)} states")
    return {"pass": not bad, "bad": bad}


def sets_sha(states) -> str:
    return hashlib.sha256(json.dumps([list(s) for s in states]).encode()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=cells.REPO, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _state_matches(ck: Path, update: int, want: list) -> bool:
    p = Path(ck) / "state.json"
    if not p.exists():
        return False
    st = json.loads(p.read_text())
    return st.get("update") == update and st.get("random_state") == want


def _default_provider():
    from neuromorphic.envs.cube_distance import ExactBFSDistance
    return ExactBFSDistance(max_depth=None)


def _default_sets(seed, provider):
    """EXP-075's exclusion set, and that set plus the seed's probe states (EXP-085's `sets`)."""
    base = c75.exclusion_set(seed, provider)
    probe = c75.probe_set(seed, provider)
    return base, base | {s for s, _ in probe}


def _default_rand(seed) -> list:
    rs = json.loads((cells.E87_OUT / cells.c87.set_name(seed)).read_text())
    return [tuple(s) for s in rs["states"]]


def compute(seed, *, provider_fn=_default_provider, sets_fn=_default_sets,
            table_fn=lambda prov: prov._table, v_dir=cells.v_dir, rand_fn=_default_rand,
            ends=cells.V_POINTS + (cells.U_UNTIL,), v_points=cells.V_POINTS,
            k_by=cells.K_BY, plan=cells.walk_plan, quotas=cells.QUOTAS) -> dict:
    provider = provider_fn()
    base, full = sets_fn(seed, provider)
    seen_k, late, at = replay(seed, base, full, ends, k_by=k_by, plan=plan)
    gate_v = {f"u{u}": _state_matches(v_dir(u, seed), u, at[u]) for u in v_points}
    table = table_fn(provider)
    chosen = (choose(table, seen_k, late, full, seed, quotas) if all(gate_v.values())
              else {k: [] for k in KINDS})
    gate_s = (check_sets(chosen, table, seen_k, late, full, quotas) if all(gate_v.values())
              else {"pass": False, "bad": ["Gate V failed; no sets drawn"]})
    unseen = {}
    for s, d in table.items():
        if d > 0 and s not in full and s not in seen_k and s not in late:
            unseen[str(d)] = unseen.get(str(d), 0) + 1
    rand = rand_fn(seed)
    return {"seed": seed, "gate_v": gate_v, "gate_s": gate_s,
            "pass": all(gate_v.values()) and gate_s["pass"],
            "replay_state_u40000": at[max(ends)],
            "n_seen": {"32000": len(seen_k), "40000": len(seen_k) + len(late)},
            "unseen_by_distance": dict(sorted(unseen.items(), key=lambda kv: int(kv[0]))),
            "candidates": candidates(table, seen_k, late, full, quotas),
            "U": [list(s) for s in chosen["U"]], "K": [list(s) for s in chosen["K"]],
            "distances": {k: [table[s] for s in chosen[k]] for k in KINDS},
            "sha256": {k: sets_sha(chosen[k]) for k in KINDS},
            "rand_seen": {"32000": [s in seen_k for s in rand],
                          "40000": [s in seen_k or s in late for s in rand]},
            "n_exclude": len(base), "n_exclude_probe": len(full), "rng": RNG_FORMULA,
            "git_commit": _git_commit()}


def build(seed, out=cells.OUT, **kw) -> dict:
    rec = compute(seed, **kw)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (cells.sets_name(seed) + ".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(out / cells.sets_name(seed))
    return rec


def fresh_sha(seed: int, **kw) -> str:
    """Seed's U and K shas from a build from scratch, joined by a colon (the pre-flight runs this
    in a new process and compares it with the record)."""
    rec = compute(seed, **kw)
    return f"{rec['sha256']['U']}:{rec['sha256']['K']}"


def pending(seeds, out=cells.OUT) -> list[int]:
    return [s for s in seeds if not (Path(out) / cells.sets_name(s)).exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cells.SEEDS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    ap.add_argument("--sha", type=int, default=None, help="print one seed's U:K sha and exit")
    args = ap.parse_args()
    if args.sha is not None:
        print(fresh_sha(args.sha), flush=True)
        return
    jobs = pending(args.seeds, args.out_dir)
    print(f"EXP-088 sets: {len(jobs)} seeds, {args.workers} workers", flush=True)
    # Spawn on every platform, so the VPS runs the laptop's (Windows) start-up path.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(build, s, args.out_dir): s for s in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            print(f"  {i}/{len(jobs)}  seed {r['seed']}  gate_v {r['gate_v']}  gate_s "
                  f"{r['gate_s']['pass']}  seen {r['n_seen']}  candidates {r['candidates']}",
                  flush=True)
    bad = []
    for s in args.seeds:
        r = json.loads((args.out_dir / cells.sets_name(s)).read_text())
        if not r["pass"]:
            bad.append((s, r["gate_v"], r["gate_s"]["bad"][:3]))
    if bad:
        print(f"Gate V or Gate S FAILED: {bad}", flush=True)
        raise SystemExit(1)
    print("done.")


if __name__ == "__main__":
    main()
