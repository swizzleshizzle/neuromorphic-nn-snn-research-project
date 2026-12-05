"""EXP-087 random cubes and Gate S (spec sections 2 and 5).

Per seed, 200 states drawn uniformly from every state of the 6-move 2x2 except solved, with
`random.Random(87_000_000 + seed)` over the states SORTED, so the BFS table's insertion order can
never leak into the draw. This is the only stage that builds the unbounded BFS table (about a
minute); the search workers read the sets from their records. Gate S checks the pooled share in
each distance band against the cube's within 0.03, and that no seed repeats a state or holds the
solved one. Distance labels the draw; it never enters the search.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/087_two_move_longer/randset.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cells = _load("exp087_cells", HERE / "cells.py")

from neuromorphic.envs.cube import SOLVED  # noqa: E402

RNG_FORMULA = f"random.Random({cells.RANDOM_BASE} + seed).sample(sorted states, {cells.N_RANDOM})"


def all_states(table) -> list[tuple]:
    """Every state in the table except solved, sorted."""
    return sorted(s for s in table if tuple(s) != SOLVED)


def draw(seed: int, states) -> list[tuple]:
    return [tuple(s) for s in random.Random(cells.RANDOM_BASE + seed).sample(states,
                                                                             cells.N_RANDOM)]


def states_sha(states) -> str:
    return hashlib.sha256(json.dumps([list(s) for s in states]).encode()).hexdigest()


def band(d: int) -> str:
    if d <= 9:
        return "<=9"
    if d >= 13:
        return ">=13"
    return str(d)


def _shares(distances) -> dict[str, float]:
    n = len(distances)
    out = {b: 0 for b in cells.BANDS}
    for d in distances:
        out[band(d)] += 1
    return {b: out[b] / n for b in cells.BANDS}


def cube_shares() -> dict[str, float]:
    total = sum(v for d, v in cells.CUBE_COUNTS.items() if d > 0)
    out = {b: 0 for b in cells.BANDS}
    for d, v in cells.CUBE_COUNTS.items():
        if d > 0:
            out[band(d)] += v
    return {b: out[b] / total for b in cells.BANDS}


def gate_s(records) -> dict:
    pooled = [d for r in records for d in r["distances"]]
    shares, cube = _shares(pooled), cube_shares()
    worst = max(abs(shares[b] - cube[b]) for b in cells.BANDS)
    repeats = [r["seed"] for r in records
               if len({tuple(s) for s in r["states"]}) != len(r["states"])]
    solved = [r["seed"] for r in records if any(tuple(s) == SOLVED for s in r["states"])]
    ok = worst <= cells.GATE_S_TOL and not repeats and not solved
    return {"pass": ok, "shares": shares, "cube": cube, "worst": worst, "repeats": repeats,
            "solved_present": solved, "n": len(pooled), "tol": cells.GATE_S_TOL}


def write_sets(out, seeds, table=None) -> list[dict]:
    if table is None:
        from neuromorphic.envs.cube_distance import ExactBFSDistance
        table = ExactBFSDistance(max_depth=None)._table
    states = all_states(table)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in seeds:
        got = draw(s, states)
        rec = {"seed": s, "states": [list(x) for x in got], "distances": [table[x] for x in got],
               "sha256": states_sha(got), "rng": RNG_FORMULA, "git_commit": _git_commit()}
        _write_json(out / cells.set_name(s), rec)
        recs.append(json.loads((out / cells.set_name(s)).read_text()))
    return recs


def _git_commit():
    return _g81()._git_commit()


def _write_json(path, rec):
    _g81()._write_json(path, rec)


_G81 = []


def _g81():
    """EXP-081's record helpers (git commit, atomic JSON write), loaded once on first use."""
    if not _G81:
        _G81.append(_load("exp085_gatec", cells.c86.E85 / "gatec.py").g81)
    return _G81[0]


def fresh_sha(seed: int, table=None) -> str:
    """The sha of seed's draw, computed from scratch (the pre-flight runs this in a new process
    and compares it with the record write_sets wrote)."""
    if table is None:
        from neuromorphic.envs.cube_distance import ExactBFSDistance
        table = ExactBFSDistance(max_depth=None)._table
    return states_sha(draw(seed, all_states(table)))


def read_sets(out=cells.OUT) -> list[dict]:
    return [json.loads((Path(out) / cells.set_name(s)).read_text()) for s in cells.SEEDS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    ap.add_argument("--sha", type=int, default=None, help="print one seed's draw sha and exit")
    args = ap.parse_args()
    if args.sha is not None:
        print(fresh_sha(args.sha), flush=True)
        return
    missing = [s for s in cells.SEEDS if not (args.out_dir / cells.set_name(s)).exists()]
    if missing:
        print(f"EXP-087 random sets: drawing {len(missing)} seeds", flush=True)
        write_sets(args.out_dir, missing)
    g = gate_s(read_sets(args.out_dir))
    _write_json(args.out_dir / cells.GATE_S_NAME, {**g, "git_commit": _git_commit()})
    print(f"Gate S {'PASS' if g['pass'] else 'FAIL'}: worst share gap {g['worst']:.4f}, "
          f"repeats {g['repeats']}, solved {g['solved_present']}", flush=True)
    if not g["pass"]:
        raise SystemExit(1)
    print("done.")


if __name__ == "__main__":
    main()
