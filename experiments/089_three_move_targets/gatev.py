"""EXP-089 Gate V (voiding): D3's training stream holds none of EXP-088's never-seen cubes.

`vi.train_judge` draws every walk, one at a time, from one `random.Random(seed)` that nothing
else draws from, and the walks do not depend on the model. From update 32,000 the walk length is
constant (30), so a smaller batch only moves the update boundaries: D3's 400,000 walk states
(8000 updates of 50) are the first 400,000 of D's leg (8000 of 222). So, per seed, before
training (`--stage pre`, spec section 6 as amended):

- replay D3's leg from the update-32,000 random state in EXP-087's tracked `state.json` (Gate C
  proves D3 starts from exactly that file) and store the predicted random state at 40,000;
- replay D's leg from the same state: its first 400,000 states must equal D3's in order, and it
  must end at EXP-088's `replay_state_u40000` (so the replay is D's stream);
- no U state from EXP-088's sets record may appear among D3's states.

After training (`--stage post`), each D3 `state.json` must be at 40,000 holding the predicted
random state. Label VOID (REPLAY NOT THE TRAINING STREAM).

Spec: docs/superpowers/specs/2026-12-15-exp089-three-move-targets-design.md, sections 3 and 6.

Usage (repo root, PYTHONPATH=src):
    python -u experiments/089_three_move_targets/gatev.py --stage pre --workers 4
    python -u experiments/089_three_move_targets/gatev.py --stage post
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cells = _load("exp089_cells", HERE / "cells.py")
# EXP-088's Gate C module: its `sets(seed)` is EXP-075's exclusion plus the seed's probe (from
# the full BFS table, about 65 s per call), and its `g81` holds the shared record helpers.
gatec88 = _load("exp088_gatec_for_89", cells.E88 / "gatec.py")
g81 = gatec88.g81

from neuromorphic.envs.cube import N_ACTIONS  # noqa: E402
from neuromorphic.training import value_iteration as vi  # noqa: E402

WALK = vi.random_walk_states


def _rstate(rng) -> list:
    """A random state in state.json's JSON form."""
    v, internal, gauss = rng.getstate()
    return [v, list(internal), gauss]


def _rng(rstate) -> random.Random:
    rng = random.Random()
    rng.setstate((rstate[0], tuple(rstate[1]), rstate[2]))
    return rng


def replay_leg(rstate, n_updates, batch, max_len, exclude, *, keep=None, start_update=None,
               walk=None) -> tuple[list, list, int]:
    """Draw `n_updates` batches from `rstate` as train_judge does. Returns the first `keep`
    states in draw order (all when None), the end random state, and the count of distinct
    states. `max_len` is an int or a callable of the absolute update (from `start_update`,
    default cells.START)."""
    walk = walk or WALK
    start_update = cells.START if start_update is None else start_update
    rng, kept, distinct = _rng(rstate), [], set()
    for u in range(n_updates):
        ml = max_len(start_update + u) if callable(max_len) else max_len
        states = walk(batch, ml, rng, N_ACTIONS, exclude)
        distinct.update(states)
        if keep is None or len(kept) < keep:
            kept.extend(states if keep is None else states[:keep - len(kept)])
    return kept, _rstate(rng), len(distinct)


def _tracked_start(seed) -> list:
    st = json.loads((cells.c87.ckpt_dir(seed, cells.E87_OUT) / "state.json").read_text())
    if st["update"] != cells.START:
        raise SystemExit(f"EXP-087 arm D seed {seed} is at update {st['update']}, not "
                         f"{cells.START}")
    return st["random_state"]


def _e88_sets(seed) -> dict:
    return json.loads((Path(cells.E88_OUT) / cells.c88.sets_name(seed)).read_text())


def predict(seed, *, start_state=None, u_states=None, d_end=None, exclude=None) -> dict:
    """Gate V's pre-training half for one seed (see the module docstring)."""
    start_state = _tracked_start(seed) if start_state is None else start_state
    if u_states is None or d_end is None:
        rec = _e88_sets(seed)
        u_states = [tuple(s) for s in rec["U"]] if u_states is None else u_states
        d_end = rec["replay_state_u40000"] if d_end is None else d_end
    if exclude is None:
        exclude = gatec88.sets(seed)[0]
    n = cells.END - cells.START
    sched = cells.max_len_schedule()
    d3, pred, n_d3 = replay_leg(start_state, n, cells.BATCH, sched, exclude)
    d_prefix, d_got, n_d = replay_leg(start_state, n, cells.D_BATCH, sched, exclude,
                                      keep=len(d3))
    mine = set(d3)
    u_hits = sum(tuple(s) in mine for s in u_states)
    prefix_ok = d_prefix == d3
    d_end_ok = d_got == d_end
    return {"seed": seed, "start_update": cells.START, "end_update": cells.END,
            "batch": cells.BATCH, "d_batch": cells.D_BATCH, "pred_u40000": pred,
            "prefix_ok": prefix_ok, "d_end_ok": d_end_ok, "u_hits": u_hits,
            "n_u": len(u_states), "n_d3_states": len(d3), "n_distinct_d3": n_d3,
            "n_distinct_d": n_d, "pass": prefix_ok and d_end_ok and u_hits == 0,
            "git_commit": g81._git_commit()}


def run_seed(seed, out) -> dict:
    rec = predict(seed)
    Path(out).mkdir(parents=True, exist_ok=True)
    g81._write_json(Path(out) / cells.gatev_name(seed), rec)
    return rec


def check40(out=cells.OUT, *, write=True) -> dict:
    """Gate V's post-training half: each D3 state.json is at 40,000 holding the prediction."""
    out = Path(out)
    per = {}
    for s in cells.SEEDS:
        st_path, pre_path = cells.ckpt_dir(s, out) / "state.json", out / cells.gatev_name(s)
        ok = st_path.exists() and pre_path.exists()
        if ok:
            st, pre = json.loads(st_path.read_text()), json.loads(pre_path.read_text())
            ok = (pre.get("pass") is True and st.get("update") == cells.END
                  and st.get("random_state") == pre.get("pred_u40000"))
        per[str(s)] = ok
    rec = {"pass": all(per.values()), "per_seed": per, "git_commit": g81._git_commit()}
    if write:
        g81._write_json(out / cells.GATE_V40_NAME, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("pre", "post"), required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(cells.SEEDS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    if args.stage == "post":
        r = check40(args.out_dir)
        print(f"Gate V at 40,000: {'PASS' if r['pass'] else 'FAIL'} {r['per_seed']}", flush=True)
        if not r["pass"]:
            raise SystemExit(1)
        print("done.")
        return
    jobs = [s for s in args.seeds if not (args.out_dir / cells.gatev_name(s)).exists()]
    print(f"EXP-089 Gate V (before training): {len(jobs)} seeds, {args.workers} workers",
          flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_seed, s, args.out_dir): s for s in jobs}
        for f in as_completed(futs):
            r = f.result()
            print(f"  seed {r['seed']}  pass {r['pass']}  prefix {r['prefix_ok']}  D end "
                  f"{r['d_end_ok']}  U hits {r['u_hits']}  distinct D3 {r['n_distinct_d3']} "
                  f"D {r['n_distinct_d']}", flush=True)
    recs = [json.loads((args.out_dir / cells.gatev_name(s)).read_text()) for s in args.seeds]
    if not all(r["pass"] for r in recs):
        raise SystemExit(f"Gate V failed on seeds {[r['seed'] for r in recs if not r['pass']]}")
    print("done.")


if __name__ == "__main__":
    main()
