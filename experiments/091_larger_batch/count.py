"""EXP-091 distinct-state count (reported, never a gate; spec sections 5 and 8).

`vi.train_judge` draws every walk, one at a time, from one `random.Random(seed)` that nothing
else draws from, and the walks do not depend on the model. Replaying that stream from the
update-32,000 random state (EXP-087's tracked `state.json`; Gate C proves the copy) for 8000
updates of 444 gives the states D444 trained on. Per seed this records the number of distinct
states and whether the replay's end random state equals D444's own `state.json` at 40,000 (so the
count is of the batches D444 actually drew). Run after training.

Usage (repo root, PYTHONPATH=src):
    python -u experiments/091_larger_batch/count.py --workers 4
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


cells = _load("exp091_cells", HERE / "cells.py")
# EXP-088's Gate C module: its `sets(seed)` is EXP-075's exclusion plus the seed's probe (from
# the full BFS table, about 65 s per call), and its `g81` holds the shared record helpers.
gatec88 = _load("exp088_gatec_for_91", cells.E88 / "gatec.py")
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


def count(seed, out=cells.OUT, *, start_state=None, exclude=None, batch=None) -> dict:
    """The replay for one seed, compared with D444's state.json at 40,000."""
    start_state = _tracked_start(seed) if start_state is None else start_state
    if exclude is None:
        exclude = gatec88.sets(seed)[0]
    batch = cells.BATCH if batch is None else batch
    n = cells.END - cells.START
    _, end, n_distinct = replay_leg(start_state, n, batch, cells.max_len_schedule(), exclude,
                                    keep=0)
    st_path = cells.ckpt_dir(seed, out) / "state.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {}
    matches = st.get("update") == cells.END and st.get("random_state") == end
    return {"seed": seed, "start_update": cells.START, "end_update": cells.END, "batch": batch,
            "n_drawn": n * batch, "n_distinct": n_distinct, "end_matches_d444": matches,
            "git_commit": g81._git_commit()}


def run_seed(seed, out) -> dict:
    rec = count(seed, out)
    Path(out).mkdir(parents=True, exist_ok=True)
    g81._write_json(Path(out) / cells.count_name(seed), rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(cells.SEEDS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    jobs = [s for s in args.seeds if not (args.out_dir / cells.count_name(s)).exists()]
    print(f"EXP-091 count: {len(jobs)} seeds, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_seed, s, args.out_dir): s for s in jobs}
        for f in as_completed(futs):
            r = f.result()
            print(f"  seed {r['seed']}  distinct {r['n_distinct']}  end matches "
                  f"{r['end_matches_d444']}", flush=True)
    print("done.")


if __name__ == "__main__":
    main()
