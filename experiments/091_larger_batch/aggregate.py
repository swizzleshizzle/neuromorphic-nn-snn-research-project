"""EXP-091 aggregator: Gates C, R, H and T, the three claims on B = D444-40k minus D40k (random
cubes, depth 11, depth 9), and the one-line verdict of spec section 7 from claim 1, rows applied
top to bottom. Exact sign-flip over all 4096 flips, paired by seed (and state). D40k is read from
EXP-088's tracked records under EXP-088's own checks.

Spec: docs/superpowers/specs/2026-12-22-exp091-larger-batch-design.md, sections 5 to 8.

Usage (repo root, PYTHONPATH=src):
    python experiments/091_larger_batch/aggregate.py
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


preflight = _load("exp091_preflight", HERE / "preflight.py")
gateh, gater = preflight.gateh, preflight.gater
evaluate = gater.evaluate
cells = gater.cells
c88, c87 = cells.c88, cells.c87
agg88 = _load("exp088_aggregate_for_91", cells.E88 / "aggregate.py")
agg87, a80 = agg88.agg87, agg88.a80
one_sided_p, far, overall = a80.one_sided_p, a80.far, a80.overall
_read, _expect, check_one_checkout = agg88._read, agg88._expect, agg88.check_one_checkout

SEEDS = list(cells.SEEDS)
GATE_T_THRESHOLD = a80.GATE_T_THRESHOLD
EPS = agg88.EPS  # a mean exactly on a bar lands one ULP off it in float; the bar is included


def claim(diffs) -> dict:
    """Spec section 6: a claim holds at mean >= 0.02 (bar included) and one-sided p < 0.025.
    `drop_p` is the one-sided p of the reverse direction."""
    m, p = st.mean(diffs), one_sided_p(diffs)
    return {"holds": m >= cells.CLAIM_MIN - EPS and p < cells.ALPHA, "mean": m, "p": p,
            "drop_p": one_sided_p([-x for x in diffs]),
            "ahead": sum(x > 0 for x in diffs)}


def verdict(c_ok, r_ok, h_ok, t_ok, m, p, drop_p) -> str:
    """Spec section 7, from claim 1's mean and p values; the first row that matches wins."""
    if not c_ok:
        return "VOID"
    if not r_ok:
        return "VOID (REFERENCE NOT REPRODUCED)"
    if not h_ok:
        return "VOID (NOT REPRODUCIBLE)"
    if not t_ok:
        return "UNRESOLVED (ARM UNTRAINED)"
    if m >= cells.CLAIM_MIN - EPS and p < cells.ALPHA:
        return "A LARGER BATCH KEEPS PAYING"
    if p < cells.ALPHA:
        return "A LARGER BATCH PAYS, BY LESS THAN 0.02"
    if m <= -cells.CLAIM_MIN + EPS and drop_p < cells.ALPHA:
        return "A LARGER BATCH HURTS"
    if drop_p < cells.ALPHA:
        return "A LARGER BATCH HURTS, BY LESS THAN 0.02"
    return "NO RESOLVED GAIN FROM A LARGER BATCH"


def read_train(out, seed) -> dict:
    name = cells.record_name(cells.END, seed)
    return _expect(_read(Path(out) / name), name, (
        ("arm", cells.ARM), ("seed", seed), ("n_updates", cells.END), ("device", cells.DEVICE),
        ("max_len_schedule", cells.SCHEDULE_LABEL), ("target_depth", cells.TARGET_DEPTH),
        ("batch", cells.BATCH)))


def _cell_checks(judge, seed):
    return (("arm", f"J4V-{judge}"), ("judge", judge), ("seed", seed), ("judge_seed", seed),
            ("k", 4), ("k_goal", 4), ("mode", "C"), ("no_revisit", True),
            ("judge_updates", cells.judge_updates(judge)), ("device", cells.DEVICE),
            ("limit_states", None), ("n", 200))


def read_fixed(out, judge, depth, seed, name=None) -> dict:
    name = name or cells.search_name(judge, depth, seed)
    return _expect(_read(Path(out) / name), name, _cell_checks(judge, seed) + (
        ("depth", depth), ("set", "fixed"), ("budget", 2 * depth + 3)))


def read_rand(out, judge, seed, name=None) -> dict:
    """A random-cube cell, which must have searched exactly EXP-087's random set (by sha and
    distances)."""
    name = name or cells.set_cell_name(judge, "rand", seed)
    rec = _expect(_read(Path(out) / name), name, _cell_checks(judge, seed) + (
        ("depth", None), ("set", "random"), ("budget", cells.BUDGET)))
    ref = _read(Path(cells.E87_OUT) / c87.set_name(seed))
    if rec.get("set_sha256") != ref["sha256"] or rec.get("distances") != ref["distances"]:
        raise SystemExit(f"{name}: set_sha256 or distances do not match the random set")
    return rec


def _ref(kind, seed, e88_out) -> dict:
    """D40k's tracked EXP-088 record for a cell kind ('rand', 9 or 11)."""
    if kind == "rand":
        return agg88.read_set(e88_out, "D40k", "rand", seed)
    return agg88.read_fixed(e88_out, "D40k", kind, seed)


def _mine(out, kind, seed) -> dict:
    if kind == "rand":
        return read_rand(out, "D444-40k", seed)
    return read_fixed(out, "D444-40k", kind, seed)


def _diffs(a: dict, b: dict) -> list:
    return [a[s] - b[s] for s in SEEDS]


def _rate(recs: dict) -> dict:
    return {s: recs[s]["success_rate"] for s in SEEDS}


def gate_r(out, e88_out) -> dict:
    out = Path(out)
    t = [_expect(_read(out / cells.r_train_name(s)), cells.r_train_name(s),
                 (("arm", "D"), ("seed", s), ("device", cells.DEVICE),
                  ("target_depth", cells.R_TARGET_DEPTH), ("batch", cells.R_BATCH)))
         for s in gater.train_picks()]
    s_recs, s_bad = [], []
    for judge, kind, s in gater.search_picks():
        name = cells.r_search_name(judge, kind, s)
        if kind == "d9":
            mine, ref = read_fixed(out, judge, 9, s, name), _ref(9, s, e88_out)
        else:
            mine, ref = read_rand(out, judge, s, name), _ref(kind, s, e88_out)
        s_recs.append(mine)
        if not gater.same_cell(mine, ref):
            s_bad.append((judge, kind, s))
    t_bad = [r["seed"] for r in t if r.get("equal") is not True]
    return {"ok": not t_bad and not s_bad, "t_bad": t_bad, "s_bad": s_bad, "records": t + s_recs}


def gate_h(out) -> dict:
    a_bad, hs = [], []
    for s in gateh.search_picks():
        a = read_rand(out, "D444-40k", s)
        b = read_rand(out, "D444-40k", s, cells.h_search_name("rand", s))
        hs.append(b)
        if not gater.same_cell(a, b):
            a_bad.append(s)
    b = [_expect(_read(out / cells.h_train_name(s)), cells.h_train_name(s),
                 (("arm", cells.ARM), ("seed", s), ("device", cells.DEVICE)))
         for s in gateh.train_picks()]
    b_bad = [r["seed"] for r in b if r.get("equal") is not True]
    return {"ok": not a_bad and not b_bad, "a_bad": a_bad, "b_bad": b_bad, "records": hs + b}


def _r_line(r) -> str:
    return (f"GATE R (reuse of D40k): (train) "
            f"{'PASS' if not r['t_bad'] else 'FAIL on seeds ' + str(r['t_bad'])}; (search) "
            f"{'PASS' if not r['s_bad'] else 'FAIL on ' + str(r['s_bad'])}")


def _kind_label(kind) -> str:
    return "random cubes" if kind == "rand" else f"depth {kind}"


def _claim_line(num, kind, a, b, res) -> str:
    return (f"CLAIM {num} D444-40k - D40k, {_kind_label(kind)}: {st.mean(a.values()):.4f} vs "
            f"{st.mean(b.values()):.4f}, diff {res['mean']:+.4f}, ahead on {res['ahead']} of 12, "
            f"p {res['p']:.4f}, drop p {res['drop_p']:.4f} -> "
            f"{'HOLDS' if res['holds'] else 'does not hold'}")


def _void(lines, v) -> dict:
    return {"verdict": v, "lines": lines + [f"VERDICT: {v}"], "claims": {}, "reported": []}


def run_all(out=cells.OUT, e88_out=cells.E88_OUT, e87_out=cells.E87_OUT) -> dict:
    out, e88_out, e87_out = Path(out), Path(e88_out), Path(e87_out)
    gc = [_read(out / cells.gatec_name(s)) for s in SEEDS]
    gc_fail = [s for s, r in zip(SEEDS, gc) if r.get("pass") is not True]
    if gc_fail:
        return _void([f"GATE C (continuity): FAIL on seeds {gc_fail}"], "VOID")
    gc_line = f"GATE C (continuity): PASS on {len(SEEDS)} of {len(SEEDS)}"
    r = gate_r(out, e88_out)
    if not r["ok"]:
        return _void([gc_line, _r_line(r)], "VOID (REFERENCE NOT REPRODUCED)")
    tr = {s: read_train(out, s) for s in SEEDS}
    kinds = [k for _, k in cells.CLAIMS]
    mine = {k: {s: _mine(out, k, s) for s in SEEDS} for k in kinds}
    ref = {k: {s: _ref(k, s, e88_out) for s in SEEDS} for k in kinds}
    h = gate_h(out)
    pre = _read(out / cells.PREFLIGHT_NAME)
    counts = [_read(out / cells.count_name(s)) for s in SEEDS]
    # Spec section 5: one git_commit across every EXP-091 record; the reference keeps its own.
    check_one_checkout(gc + [pre] + counts + list(tr.values())
                       + [x for c in mine.values() for x in c.values()]
                       + r["records"] + h["records"])
    t_ok = a80.gate_t([overall(tr[s]) for s in SEEDS])
    res = {k: claim(_diffs(_rate(mine[k]), _rate(ref[k]))) for k in kinds}
    c1 = res[cells.CLAIMS[0][1]]
    vd = verdict(True, True, h["ok"], t_ok, c1["mean"], c1["p"], c1["drop_p"])
    lines = [
        gc_line, _r_line(r),
        f"GATE H (reproducibility): (a) search replay "
        f"{'PASS' if not h['a_bad'] else 'FAIL on seeds ' + str(h['a_bad'])}; (b) training "
        f"replay {'PASS' if not h['b_bad'] else 'FAIL on seeds ' + str(h['b_bad'])}",
        f"GATE T (trained): D444-40k {'PASS' if t_ok else 'FAIL'} mean overall "
        f"{st.mean(overall(tr[s]) for s in SEEDS):.4f} vs {GATE_T_THRESHOLD:.5f}"]
    lines += [_claim_line(num, k, _rate(mine[k]), _rate(ref[k]), res[k])
              for num, k in cells.CLAIMS]
    lines.append(f"VERDICT: {vd}")
    return {"verdict": vd, "lines": lines, "claims": res,
            "reported": reported(e87_out, e88_out, tr, mine, counts, pre)}


def _pair_line(label, a, b) -> str:
    d = _diffs(a, b)
    return (f"  {label}: {st.mean(d):+.4f}, ahead on {sum(x > 0 for x in d)} of 12, p "
            f"{one_sided_p(d):.4f}, drop p {one_sided_p([-x for x in d]):.4f}")


def reported(e87_out, e88_out, tr, mine, counts, pre) -> list[str]:
    lines = ["REPORTED (never confirmations):"]
    d32 = {"rand": {s: agg87.read_random(e87_out, "D32k", s) for s in SEEDS},
           9: {s: agg87.read_fixed(e87_out, 9, s) for s in SEEDS},
           11: {s: agg87.read_fixed(e87_out, 11, s) for s in SEEDS}}
    for _, k in cells.CLAIMS:
        lines.append(_pair_line(f"{_kind_label(k)} D444-40k - D32k (did batch 444 move it?)",
                                _rate(mine[k]), _rate(d32[k])))
    lines.append("    random by distance: D444-40k " + agg88._by_distance(mine["rand"]))
    d40t = {s: agg88.read_train(e88_out, cells.END, s) for s in SEEDS}
    for dist in (7, 8, 9, 10, 11):
        lines.append(f"  margin at distance {dist}: D444-40k "
                     f"{st.mean(agg87._band(tr[s], dist) for s in SEEDS):.4f}  D40k "
                     f"{st.mean(agg87._band(d40t[s], dist) for s in SEEDS):.4f}")
    fb = _diffs({s: far(tr[s]) for s in SEEDS}, {s: far(d40t[s]) for s in SEEDS})
    lines.append(f"  far band D444-40k - D40k: {st.mean(fb):+.4f}, p {one_sided_p(fb):.4f}")
    lines.append(f"  distinct states trained on, 32,000 to 40,000 (walk replay): "
                 f"{st.mean(r['n_distinct'] for r in counts):.0f} (mean of 12; D 951912); "
                 f"replay ends at D444's state on {sum(r['end_matches_d444'] is True for r in counts)}"
                 f" of 12")
    for _, k in cells.CLAIMS:
        lines.append(f"  {_kind_label(k)} optimality {st.mean(mine[k][s]['optimality'] for s in SEEDS):.4f}"
                     f"  mean steps {st.mean(mine[k][s]['mean_steps'] for s in SEEDS):.2f}")
    # A seed killed between its last checkpoint and its record resumes with no loss to report.
    loss = [tr[s]["loss_last"] for s in SEEDS if tr[s]["loss_last"] is not None]
    lines.append(f"  training: loss_last {st.mean(loss or [float('nan')]):.4f} ({len(loss)} of 12)  "
                 f"encoder drift {st.mean(float(tr[s]['encoder_drift']) for s in SEEDS):.4f}  "
                 f"s/update {st.mean(tr[s]['s_per_update'] for s in SEEDS):.3f} (D40k "
                 f"{st.mean(d40t[s]['s_per_update'] for s in SEEDS):.3f}); pre-flight "
                 f"{pre.get('s_per_update')} s/update, launch_ok {pre.get('launch_ok')}")
    for _, k in cells.CLAIMS:
        w = [mine[k][s]["wall_s"] for s in SEEDS]
        lines.append(f"  search wall per cell, {_kind_label(k)}: {min(w):.0f} to {max(w):.0f} s")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    ap.add_argument("--gate-r", action="store_true",
                    help="only Gate R, before training; exit 1 when it fails")
    args = ap.parse_args()
    if args.gate_r:
        r = gate_r(Path(args.out_dir), cells.E88_OUT)
        print(_r_line(r), flush=True)
        if not r["ok"]:
            raise SystemExit(1)
        return
    res = run_all(args.out_dir)
    for line in res["lines"] + res["reported"]:
        print(line)


if __name__ == "__main__":
    main()
