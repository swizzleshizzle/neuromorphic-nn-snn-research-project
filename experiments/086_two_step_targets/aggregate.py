"""EXP-086 aggregator: Gates C, R, H and T, Claims 1 and 2, the depth-9 guard, and the one-line
verdict of spec section 8, including its unresolved band. One-sided exact sign-flip over all
4096 flips, paired by seed. The control is EXP-085's arm O, read from EXP-085's tracked records
under EXP-085's own checks.

Spec: docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md, sections 6 to 9.

Usage (repo root, PYTHONPATH=src):
    python experiments/086_two_step_targets/aggregate.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cells = _load("exp086_cells", HERE / "cells.py")
c85 = cells.c85
agg85 = _load("exp085_aggregate", cells.E85 / "aggregate.py")
a80 = agg85.a80
gateh = _load("exp086_gateh", HERE / "gateh.py")
gater = gateh.gater
one_sided_p, far, overall = a80.one_sided_p, a80.far, a80.overall
claim1_verdict, guard_trips = agg85.claim1_verdict, agg85.guard_trips
_read, _expect, check_one_checkout = agg85._read, agg85._expect, agg85.check_one_checkout

SEEDS = list(cells.SEEDS)
CLAIM_ALPHA = a80.CLAIM_ALPHA
C1_MIN = agg85.C1_MIN
GUARD_DROP = agg85.GUARD_DROP
GATE_T_THRESHOLD = a80.GATE_T_THRESHOLD
D, O = cells.ARM, cells.CONTROL


def verdict(c_ok, r_ok, h_ok, t_ok, c1, p1, m1, c2, guard) -> str:
    """Spec section 8, one line. CONFIRMED (SMALL) falls through to the next row."""
    if not c_ok:
        return "VOID"
    if not r_ok:
        return "VOID (CONTROL NOT REPRODUCED)"
    if not h_ok:
        return "VOID (NOT REPRODUCIBLE)"
    if not t_ok:
        return "UNRESOLVED (ARM UNTRAINED)"
    if c1 == "CONFIRMED" and guard:
        return "TWO-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9"
    if c1 == "CONFIRMED":
        return "TWO-MOVE TARGETS PAY AT DEPTH 11"
    if m1 >= C1_MIN and p1 >= CLAIM_ALPHA:
        return "UNRESOLVED (GAIN BELOW RESOLUTION)"
    if guard:
        return "TWO-MOVE TARGETS COST DEPTH 9"
    if c2 == "CONFIRMED":
        return "ORDERING IMPROVES FAR OUT, SEARCH DOES NOT PAY"
    return "TWO-MOVE TARGETS DO NOT MOVE DEPTH 11"


def read_train(out, update, seed) -> dict:
    name = cells.record_name(update, seed)
    return _expect(_read(out / name), name, (
        ("arm", D), ("seed", seed), ("n_updates", update), ("device", cells.DEVICE),
        ("max_len_schedule", cells.SCHEDULE_LABEL), ("target_depth", cells.TARGET_DEPTH),
        ("batch", cells.BATCH)))


def _search_checks(arm, depth, seed):
    return (("arm", f"J4V-{arm}"), ("judge", arm), ("depth", depth), ("seed", seed),
            ("judge_seed", seed), ("k", 4), ("k_goal", 4), ("mode", "C"), ("no_revisit", True),
            ("judge_updates", cells.END), ("device", cells.DEVICE), ("limit_states", None),
            ("n", 200))


def read_search(out, depth, seed, name=None) -> dict:
    name = name or cells.search_name(D, depth, seed)
    return _expect(_read(out / name), name, _search_checks(D, depth, seed))


def _diffs(a: dict, b: dict) -> list:
    return [a[s] - b[s] for s in SEEDS]


def gate_r(out, e85_out) -> dict:
    t = [_expect(_read(out / cells.r_train_name(s)), cells.r_train_name(s),
                 (("arm", O), ("seed", s), ("device", cells.DEVICE)))
         for s in gater.train_picks()]
    s_recs = [_expect(_read(out / cells.r_search_name(d, s)), cells.r_search_name(d, s),
                      _search_checks(O, d, s)) for d, s in gater.search_picks()]
    t_bad = [r["seed"] for r in t if r.get("equal") is not True]
    s_bad = [(d, s) for (d, s), r in zip(gater.search_picks(), s_recs)
             if not gater.same(r, agg85.read_search(e85_out, O, d, s))]
    return {"ok": not t_bad and not s_bad, "t_bad": t_bad, "s_bad": s_bad, "records": t + s_recs}


def gate_h(out) -> dict:
    a_bad = [(d, s) for d, s in gateh.search_picks()
             if not gater.same(read_search(out, d, s),
                               read_search(out, d, s, cells.h_search_name(d, s)))]
    pre = _read(out / cells.PREFLIGHT_NAME)
    b = [_expect(_read(out / cells.h_train_name(s)), cells.h_train_name(s),
                 (("arm", D), ("seed", s), ("device", cells.DEVICE),
                  ("available", pre.get("deterministic") is True)))
         for s in gateh.train_picks()]
    b_available = all(r.get("available") is True for r in b)
    b_bad = [r for r in b if r.get("available") is True and r.get("equal") is not True]
    hs = [read_search(out, d, s, cells.h_search_name(d, s)) for d, s in gateh.search_picks()]
    return {"ok": not a_bad and not b_bad, "a_bad": a_bad, "b_available": b_available,
            "b_bad": len(b_bad), "records": hs + b + [pre]}


def _h_line(h) -> str:
    a = "PASS" if not h["a_bad"] else f"FAIL on {h['a_bad']}"
    if h["b_available"]:
        b = "PASS" if not h["b_bad"] else f"FAIL on {h['b_bad']} of 2"
    else:
        b = "unavailable (pre-flight found training not deterministic)"
    return f"GATE H (reproducibility): (a) search replay {a}; (b) {b}"


def _r_line(r) -> str:
    t = "PASS" if not r["t_bad"] else f"FAIL on seeds {r['t_bad']}"
    s = "PASS" if not r["s_bad"] else f"FAIL on {r['s_bad']}"
    return f"GATE R (reuse of EXP-085 arm O): (train) {t}; (search) {s}"


def run_all(out=cells.OUT, e85_out=cells.E85_OUT, e82_root=cells.E82_OUT) -> dict:
    out, e85_out, e82_root = Path(out), Path(e85_out), Path(e82_root)
    gc = [_read(out / cells.gatec_name(s)) for s in SEEDS]
    gc_fail = [s for s, r in zip(SEEDS, gc) if r.get("pass") is not True]
    if gc_fail:
        return {"verdict": verdict(False, False, False, False, "VOID", 1.0, 0.0, "VOID", False),
                "lines": [f"GATE C (continuity): FAIL on seeds {gc_fail}"], "reported": []}
    tr = {u: {s: read_train(out, u, s) for s in SEEDS} for u in cells.RECORD_LEGS}
    sr = {d: {s: read_search(out, d, s) for s in SEEDS} for d in cells.DEPTHS}
    o_tr = {u: {s: agg85.read_train(e85_out, O, u, s) for s in SEEDS} for u in cells.RECORD_LEGS}
    o_sr = {d: {s: agg85.read_search(e85_out, O, d, s) for s in SEEDS} for d in cells.DEPTHS}
    r, h = gate_r(out, e85_out), gate_h(out)
    # Spec section 6: one git_commit across every EXP-086 record; EXP-085's keep their own.
    check_one_checkout(gc + [x for u in tr for x in tr[u].values()]
                       + [x for d in sr for x in sr[d].values()] + r["records"] + h["records"])
    end, o_end = tr[cells.END], o_tr[cells.END]
    t_ok = a80.gate_t([overall(end[s]) for s in SEEDS])
    rate = {d: {s: sr[d][s]["success_rate"] for s in SEEDS} for d in cells.DEPTHS}
    o_rate = {d: {s: o_sr[d][s]["success_rate"] for s in SEEDS} for d in cells.DEPTHS}
    d11, d9 = _diffs(rate[11], o_rate[11]), _diffs(rate[9], o_rate[9])
    c1, p1, m1 = claim1_verdict(d11)
    d2 = _diffs({s: far(end[s]) for s in SEEDS}, {s: far(o_end[s]) for s in SEEDS})
    c2, p2, m2 = a80.claim_verdict(d2, True)
    guard = guard_trips(d9)
    v = verdict(True, r["ok"], h["ok"], t_ok, c1, p1, m1, c2, guard)
    ahead = lambda d: sum(x > 0 for x in d)  # noqa: E731
    lines = [
        f"GATE C (continuity): PASS on {len(SEEDS)} of {len(SEEDS)}",
        _r_line(r),
        _h_line(h),
        f"GATE T (trained): D {'PASS' if t_ok else 'FAIL'} mean overall "
        f"{st.mean(overall(end[s]) for s in SEEDS):.4f} vs {GATE_T_THRESHOLD:.5f}",
        f"CLAIM 1 J4V-D - J4V-O d11: {st.mean(rate[11].values()):.4f} vs "
        f"{st.mean(o_rate[11].values()):.4f}, diff {m1:+.4f}, ahead on {ahead(d11)} of 12, "
        f"p {p1:.4f} -> {c1}",
        f"CLAIM 2 D - O far band: diff {m2:+.4f}, ahead on {ahead(d2)} of 12, p {p2:.4f} -> {c2}",
        f"GUARD J4V-D - J4V-O d9: diff {st.mean(d9):+.4f}, drop p "
        f"{one_sided_p([-x for x in d9]):.4f} -> {'TRIPPED' if guard else 'not tripped'}",
        f"VERDICT: {v}" + ("" if h["b_available"] else " (GATE H (b) UNAVAILABLE)")]
    return {"verdict": v, "lines": lines,
            "reported": reported(tr, o_tr, sr, rate, o_rate, out, e85_out, e82_root)}


def _band(rec, d) -> float:
    b = rec["gate_l"]["by_distance"][str(d)]
    return b["hit"] - b["chance"]


def reported(tr, o_tr, sr, rate, o_rate, out, e85_out, e82_root) -> list[str]:
    lines = ["REPORTED (never confirmations):"]
    x16 = {s: _read(e82_root / f"exp082_X16k_u{cells.START}_s{s}.json") for s in SEEDS}
    for d in cells.DEPTHS:
        x = {s: _read(e82_root / f"exp082_J4V-X16k_d{d}_s{s}.json")["success_rate"]
             for s in SEEDS}
        c = {s: _read(e85_out / c85.search_name("C", d, s))["success_rate"] for s in SEEDS}
        lines.append(f"  d{d}: D {st.mean(rate[d].values()):.4f}  O {st.mean(o_rate[d].values()):.4f}"
                     f"  EXP-085 C {st.mean(c.values()):.4f} (D - C {st.mean(_diffs(rate[d], c)):+.4f})"
                     f"  EXP-082 X16k {st.mean(x.values()):.4f} (D - X16k "
                     f"{st.mean(_diffs(rate[d], x)):+.4f})")
    for d in (7, 8, 9, 10, 11):
        cols = [f"u{cells.START} {st.mean(_band(x16[s], d) for s in SEEDS):.4f}"]
        for name, recs in ((D, tr), (O, o_tr)):
            cols += [f"{name} u{u} {st.mean(_band(recs[u][s], d) for s in SEEDS):.4f}"
                     for u in cells.RECORD_LEGS]
        lines.append(f"  margin at distance {d}: " + "  ".join(cols))
    e = tr[cells.END]
    loss = [e[s]["loss_last"] for s in SEEDS if e[s].get("loss_last") is not None]
    sp = [tr[u][s]["s_per_update"] for u in cells.RECORD_LEGS for s in SEEDS]
    lines.append(f"  D: loss_last {st.mean(loss) if loss else None}  encoder drift "
                 f"{st.mean(e[s]['encoder_drift'] for s in SEEDS):.3f}  s/update {st.mean(sp):.3f}")
    for k in ("optimality", "mean_steps", "goal_fired_frac"):
        lines.append(f"  D d11 {k}: {st.mean(sr[11][s][k] for s in SEEDS):.4f}")
    w = [sr[d][s]["wall_s"] for d in cells.DEPTHS for s in SEEDS]
    lines.append(f"  D search wall per cell: {min(w):.0f} to {max(w):.0f} s")
    pre = _read(out / cells.PREFLIGHT_NAME)
    lines.append(f"  pre-flight: D {pre.get('s_per_update_d')} s/update, O "
                 f"{pre.get('s_per_update_o')}, ratio {pre.get('ratio')}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    res = run_all(args.out_dir)
    for line in res["lines"] + res["reported"]:
        print(line)


if __name__ == "__main__":
    main()
