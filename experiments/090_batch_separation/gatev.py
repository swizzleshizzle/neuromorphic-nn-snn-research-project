"""EXP-090 Gate V (voiding): D2s trains on exactly EXP-089's D3 batches.

`vi.train_judge` draws every walk, one at a time, from one `random.Random(seed)` that nothing
else draws from, and the walks do not depend on the model. D2s and D3 start from the same
update-32,000 random state (EXP-087's tracked `state.json`; Gate C proves the copy), use the same
batch (50) and the same 30-move walk length, so they draw the same 50 states per update in the
same order. Per seed, before training (`--stage pre`): replay the leg from the update-32,000
random state and require its end random state to equal D3's tracked `state.json` at 40,000
(EXP-089, whose own Gate V tied D3's stream to D's). After training (`--stage post`): each D2s
`state.json` must be at 40,000 holding that same random state. Label VOID (NOT D3'S BATCHES).

Spec: docs/superpowers/specs/2026-12-19-exp090-batch-separation-design.md, section 5.

Usage (repo root, PYTHONPATH=src):
    python -u experiments/090_batch_separation/gatev.py --stage pre --workers 4
    python -u experiments/090_batch_separation/gatev.py --stage post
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


cells = _load("exp090_cells", HERE / "cells.py")
# EXP-088's Gate C module: its `sets(seed)` is EXP-075's exclusion plus the seed's probe (from
# the full BFS table, about 65 s per call), and its `g81` holds the shared record helpers.
gatec88 = _load("exp088_gatec_for_90", cells.E88 / "gatec.py")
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


def d3_end(seed, e89_out=None) -> list:
    """D3's random state at 40,000 from EXP-089's tracked state.json."""
    e89_out = cells.E89_OUT if e89_out is None else Path(e89_out)
    st = json.loads((cells.c89.ckpt_dir(seed, e89_out) / "state.json").read_text())
    if st["update"] != cells.END:
        raise SystemExit(f"EXP-089 arm D3 seed {seed} is at update {st['update']}, not "
                         f"{cells.END}")
    return st["random_state"]


def predict(seed, *, start_state=None, d3_end_state=None, exclude=None, batch=None) -> dict:
    """Gate V's pre-training half for one seed (see the module docstring)."""
    start_state = _tracked_start(seed) if start_state is None else start_state
    d3_end_state = d3_end(seed) if d3_end_state is None else d3_end_state
    if exclude is None:
        exclude = gatec88.sets(seed)[0]
    batch = cells.BATCH if batch is None else batch
    n = cells.END - cells.START
    kept, pred, n_distinct = replay_leg(start_state, n, batch, cells.max_len_schedule(),
                                        exclude, keep=0)
    ok = pred == d3_end_state
    return {"seed": seed, "start_update": cells.START, "end_update": cells.END, "batch": batch,
            "pred_u40000": pred, "d3_end_ok": ok, "n_d2s_states": n * batch,
            "n_distinct": n_distinct, "pass": ok, "git_commit": g81._git_commit()}


def run_seed(seed, out) -> dict:
    rec = predict(seed)
    Path(out).mkdir(parents=True, exist_ok=True)
    g81._write_json(Path(out) / cells.gatev_name(seed), rec)
    return rec


def check40(out=cells.OUT, *, write=True) -> dict:
    """Gate V's post-training half: each D2s state.json is at 40,000 holding the prediction."""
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
    print(f"EXP-090 Gate V (before training): {len(jobs)} seeds, {args.workers} workers",
          flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_seed, s, args.out_dir): s for s in jobs}
        for f in as_completed(futs):
            r = f.result()
            print(f"  seed {r['seed']}  pass {r['pass']}  distinct {r['n_distinct']}", flush=True)
    recs = [json.loads((args.out_dir / cells.gatev_name(s)).read_text()) for s in args.seeds]
    if not all(r["pass"] for r in recs):
        raise SystemExit(f"Gate V failed on seeds {[r['seed'] for r in recs if not r['pass']]}")
    print("done.")


if __name__ == "__main__":
    main()
