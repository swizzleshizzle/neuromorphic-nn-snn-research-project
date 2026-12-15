"""EXP-089 aggregator: Gates C, R, V, H and T, Claims 1 to 3 (D3-40k minus EXP-088's D40k at
depth 11, on random cubes and on never-seen cubes), the depth-9 guard, and the one-line verdict
of spec section 8, including its unresolved bands and the two loss rows added before any number
existed. One-sided exact sign-flip over all 4096 flips, paired by seed. D40k is read from
EXP-088's tracked records under EXP-088's own checks.

Spec: docs/superpowers/specs/2026-12-15-exp089-three-move-targets-design.md, sections 6 to 9
(amended 2026-12-15).

Usage (repo root, PYTHONPATH=src):
    python experiments/089_three_move_targets/aggregate.py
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


preflight = _load("exp089_preflight", HERE / "preflight.py")
gateh, gater = preflight.gateh, preflight.gater
evaluate = gater.evaluate
gatev = evaluate.train.gatec.gatev
cells = gater.cells
c88, c87 = cells.c88, cells.c87
sets88 = evaluate.sets88
agg88 = _load("exp088_aggregate_for_89", cells.E88 / "aggregate.py")
agg87, agg86, agg85, a80 = agg88.agg87, agg88.agg86, agg88.agg85, agg88.a80
one_sided_p, far, overall = a80.one_sided_p, a80.far, a80.overall
_read, _expect, check_one_checkout = agg88._read, agg88._expect, agg88.check_one_checkout
claim_verdict, guard_trips = agg88.claim_verdict, agg88.guard_trips

SEEDS = list(cells.SEEDS)
CLAIM_ALPHA = a80.CLAIM_ALPHA
C_MIN = 0.03
GATE_T_THRESHOLD = a80.GATE_T_THRESHOLD
EPS = agg88.EPS  # a mean exactly on a bar lands one ULP off it in float; the bar is included


def verdict(c_ok, r_ok, v_ok, h_ok, t_ok, c1, p1, m1, drop_p1, guard) -> str:
    """Spec section 8, one line, rows in order (amended 2026-12-15: LOSE BY LESS THAN 0.03 and
    UNRESOLVED (LOSS BELOW RESOLUTION)). Claims 2 and 3 never change it."""
    if not c_ok:
        return "VOID"
    if not r_ok:
        return "VOID (REFERENCE NOT REPRODUCED)"
    if not v_ok:
        return "VOID (REPLAY NOT THE TRAINING STREAM)"
    if not h_ok:
        return "VOID (NOT REPRODUCIBLE)"
    if not t_ok:
        return "UNRESOLVED (ARM UNTRAINED)"
    if c1 in ("CONFIRMED", "CONFIRMED (SMALL)") and guard:
        return "THREE-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9"
    if c1 == "CONFIRMED":
        return "THREE-MOVE TARGETS PAY AT DEPTH 11"
    if c1 == "CONFIRMED (SMALL)":
        return "THREE-MOVE TARGETS PAY, BY LESS THAN 0.03"
    if m1 >= C_MIN - EPS and p1 >= CLAIM_ALPHA:
        return "UNRESOLVED (GAIN BELOW RESOLUTION)"
    if m1 <= -C_MIN + EPS and drop_p1 < CLAIM_ALPHA:
        return "THREE-MOVE TARGETS LOSE AT DEPTH 11"
    if drop_p1 < CLAIM_ALPHA and m1 < 0:
        return "THREE-MOVE TARGETS LOSE AT DEPTH 11, BY LESS THAN 0.03"
    if m1 <= -C_MIN + EPS:
        return "UNRESOLVED (LOSS BELOW RESOLUTION)"
    if guard:
        return "THREE-MOVE TARGETS COST DEPTH 9"
    return "THREE-MOVE TARGETS DO NOT MOVE DEPTH 11"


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


def read_set(out, judge, kind, seed, name=None) -> dict:
    """A set cell, which must have searched exactly the set it names: EXP-088's U or K sets, or
    EXP-087's random set (by sha and distances)."""
    name = name or cells.set_cell_name(judge, kind, seed)
    label = "random" if kind == "rand" else kind
    rec = _expect(_read(Path(out) / name), name, _cell_checks(judge, seed) + (
        ("depth", None), ("set", label), ("budget", cells.BUDGET)))
    if kind == "rand":
        ref = _read(Path(cells.E87_OUT) / c87.set_name(seed))
        sha, dist = ref["sha256"], ref["distances"]
    else:
        ref = _read(Path(cells.E88_OUT) / c88.sets_name(seed))
        sha, dist = ref["sha256"][kind], ref["distances"][kind]
    if rec.get("set_sha256") != sha or rec.get("distances") != dist:
        raise SystemExit(f"{name}: set_sha256 or distances do not match the {kind} set")
    return rec


def _diffs(a: dict, b: dict) -> list:
    return [a[s] - b[s] for s in SEEDS]


def _rate(recs: dict) -> dict:
    return {s: recs[s]["success_rate"] for s in SEEDS}


def gate_r(out, e88_out) -> dict:
    t = [_expect(_read(out / cells.r_train_name(s)), cells.r_train_name(s),
                 (("arm", "D"), ("seed", s), ("device", cells.DEVICE)))
         for s in gater.train_picks()]
    s_recs, s_bad = [], []
    for kind, s in gater.search_picks():
        if kind == "d11":
            mine = read_fixed(out, "D40k", 11, s, cells.r_search_name(kind, s))
            ref = agg88.read_fixed(e88_out, "D40k", 11, s)
        else:
            mine = read_set(out, "D40k", "U", s, cells.r_search_name(kind, s))
            ref = agg88.read_set(e88_out, "D40k", "U", s)
        s_recs.append(mine)
        if not gater.same_cell(mine, ref):
            s_bad.append((kind, s))
    t_bad = [r["seed"] for r in t if r.get("equal") is not True]
    return {"ok": not t_bad and not s_bad, "t_bad": t_bad, "s_bad": s_bad, "records": t + s_recs}


def gate_v(out) -> dict:
    pre = [_read(out / cells.gatev_name(s)) for s in SEEDS]
    pre_bad = [r["seed"] for r in pre if r.get("pass") is not True]
    post = gatev.check40(out, write=False)
    return {"ok": not pre_bad and post["pass"], "pre_bad": pre_bad, "post": post,
            "records": pre}


def gate_h(out) -> dict:
    a_bad, hs = [], []
    for kind, s in gateh.search_picks():
        if kind == "d11":
            a = read_fixed(out, "D3-40k", 11, s)
            b = read_fixed(out, "D3-40k", 11, s, cells.h_search_name(kind, s))
        else:
            a = read_set(out, "D3-40k", "U", s)
            b = read_set(out, "D3-40k", "U", s, cells.h_search_name(kind, s))
        hs.append(b)
        if not gater.same_cell(a, b):
            a_bad.append((kind, s))
    b = [_expect(_read(out / cells.h_train_name(s)), cells.h_train_name(s),
                 (("arm", cells.ARM), ("seed", s), ("device", cells.DEVICE)))
         for s in gateh.train_picks()]
    b_bad = [r["seed"] for r in b if r.get("equal") is not True]
    return {"ok": not a_bad and not b_bad, "a_bad": a_bad, "b_bad": b_bad, "records": hs + b}


def _claim_line(label, diffs, a, b, res) -> str:
    c, p, m = res
    return (f"{label}: {st.mean(a.values()):.4f} vs {st.mean(b.values()):.4f}, diff {m:+.4f}, "
            f"ahead on {sum(x > 0 for x in diffs)} of 12, p {p:.4f} -> {c}")


def _void(lines, v) -> dict:
    return {"verdict": v, "lines": lines + [f"VERDICT: {v}"], "claims": {}, "reported": []}


def run_all(out=cells.OUT, e88_out=cells.E88_OUT, e87_out=cells.E87_OUT, e86_out=cells.E86_OUT,
            e85_out=cells.E85_OUT, e82_root=cells.E82_OUT) -> dict:
    out, e88_out = Path(out), Path(e88_out)
    gc = [_read(out / cells.gatec_name(s)) for s in SEEDS]
    gc_fail = [s for s, r in zip(SEEDS, gc) if r.get("pass") is not True]
    if gc_fail:
        return _void([f"GATE C (continuity): FAIL on seeds {gc_fail}"], "VOID")
    gc_line = f"GATE C (continuity): PASS on {len(SEEDS)} of {len(SEEDS)}"
    r = gate_r(out, e88_out)
    r_line = (f"GATE R (reuse of EXP-088's D40k): (train) "
              f"{'PASS' if not r['t_bad'] else 'FAIL on seeds ' + str(r['t_bad'])}; (search) "
              f"{'PASS' if not r['s_bad'] else 'FAIL on ' + str(r['s_bad'])}")
    if not r["ok"]:
        return _void([gc_line, r_line], "VOID (REFERENCE NOT REPRODUCED)")
    v = gate_v(out)
    v_line = (f"GATE V (D3's stream holds no never-seen cube): before training "
              f"{'PASS' if not v['pre_bad'] else 'FAIL on seeds ' + str(v['pre_bad'])}; at "
              f"40,000 {'PASS' if v['post']['pass'] else 'FAIL ' + str(v['post']['per_seed'])}")
    if not v["ok"]:
        return _void([gc_line, r_line, v_line], "VOID (REPLAY NOT THE TRAINING STREAM)")
    tr = {s: read_train(out, s) for s in SEEDS}
    fx = {d: {s: read_fixed(out, "D3-40k", d, s) for s in SEEDS} for d in cells.DEPTHS}
    sc = {k: {s: read_set(out, "D3-40k", k, s) for s in SEEDS} for k in cells.SET_KINDS}
    ref_fx = {d: {s: agg88.read_fixed(e88_out, "D40k", d, s) for s in SEEDS} for d in cells.DEPTHS}
    ref_sc = {k: {s: agg88.read_set(e88_out, "D40k", k, s) for s in SEEDS}
              for k in cells.SET_KINDS}
    h = gate_h(out)
    pre = _read(out / cells.PREFLIGHT_NAME)
    # Spec section 6: one git_commit across every EXP-089 record; EXP-088's keep their own.
    check_one_checkout(gc + v["records"] + [pre] + list(tr.values())
                       + [x for c in fx.values() for x in c.values()]
                       + [x for c in sc.values() for x in c.values()]
                       + r["records"] + h["records"])
    t_ok = a80.gate_t([overall(tr[s]) for s in SEEDS])
    d11 = _diffs(_rate(fx[11]), _rate(ref_fx[11]))
    d9 = _diffs(_rate(fx[9]), _rate(ref_fx[9]))
    d2 = _diffs(_rate(sc["rand"]), _rate(ref_sc["rand"]))
    d3 = _diffs(_rate(sc["U"]), _rate(ref_sc["U"]))
    c1, c2, c3 = claim_verdict(d11, C_MIN), claim_verdict(d2, C_MIN), claim_verdict(d3, C_MIN)
    drop_p1 = one_sided_p([-x for x in d11])
    guard = guard_trips(d9)
    vd = verdict(True, True, True, h["ok"], t_ok, c1[0], c1[1], c1[2], drop_p1, guard)
    u_rate = st.mean(_rate(sc["U"]).values())
    lines = [
        gc_line, r_line, v_line,
        f"GATE H (reproducibility): (a) search replay "
        f"{'PASS' if not h['a_bad'] else 'FAIL on ' + str(h['a_bad'])}; (b) training replay "
        f"{'PASS' if not h['b_bad'] else 'FAIL on seeds ' + str(h['b_bad'])}",
        f"GATE T (trained): D3-40k {'PASS' if t_ok else 'FAIL'} mean overall "
        f"{st.mean(overall(tr[s]) for s in SEEDS):.4f} vs {GATE_T_THRESHOLD:.5f}",
        _claim_line("CLAIM 1 J4V-D3-40k - J4V-D40k d11", d11, _rate(fx[11]), _rate(ref_fx[11]),
                    c1) + f" (drop p {drop_p1:.4f})",
        _claim_line("CLAIM 2 D3-40k - D40k random cubes", d2, _rate(sc["rand"]),
                    _rate(ref_sc["rand"]), c2),
        _claim_line("CLAIM 3 D3-40k - D40k never-seen cubes (U)", d3, _rate(sc["U"]),
                    _rate(ref_sc["U"]), c3),
        f"GUARD J4V-D3-40k - J4V-D40k d9: diff {st.mean(d9):+.4f}, drop p "
        f"{one_sided_p([-x for x in d9]):.4f} -> {'TRIPPED' if guard else 'not tripped'}",
        f"VERDICT: {vd}  (D3-40k on never-seen cubes {u_rate:.4f})"]
    return {"verdict": vd, "lines": lines, "claims": {"1": c1, "2": c2, "3": c3},
            "reported": reported(e88_out, Path(e87_out), Path(e86_out), Path(e85_out),
                                 Path(e82_root), tr, fx, sc, ref_fx, ref_sc, v["records"], pre)}


def reported(e88_out, e87_out, e86_out, e85_out, e82_root, tr, fx, sc, ref_fx, ref_sc, vrecs,
             pre) -> list[str]:
    lines = ["REPORTED (never confirmations):"]
    for k, recs in sc.items():
        steps = [t for s in SEEDS for t in recs[s]["per_state_steps"] if t is not None]
        lines.append(f"  {k} D3-40k: {st.mean(_rate(recs).values()):.4f} (D40k "
                     f"{st.mean(_rate(ref_sc[k]).values()):.4f})  mean steps solved "
                     f"{st.mean(steps) if steps else 0:.2f}  optimality "
                     f"{st.mean(recs[s]['optimality'] for s in SEEDS):.4f}")
        lines.append(f"    {k} by distance: D3-40k " + agg88._by_distance(recs))
        lines.append(f"    {k} by distance: D40k   " + agg88._by_distance(ref_sc[k]))
    for name, a, b in (("D3-40k", sc["K"], sc["U"]), ("D40k", ref_sc["K"], ref_sc["U"])):
        d = _diffs(_rate(a), _rate(b))
        lines.append(f"  seen (K) - never seen (U), {name}: {st.mean(d):+.4f}, p "
                     f"{one_sided_p(d):.4f}")
    for depth in cells.DEPTHS:
        d32 = {s: agg87.read_fixed(e87_out, depth, s)["success_rate"] for s in SEEDS}
        d24 = {s: agg86.read_search(e86_out, depth, s)["success_rate"] for s in SEEDS}
        o = {s: agg85.read_search(e85_out, "O", depth, s)["success_rate"] for s in SEEDS}
        x = {s: _read(e82_root / f"exp082_J4V-X16k_d{depth}_s{s}.json")["success_rate"]
             for s in SEEDS}
        lines.append(f"  d{depth}: D3-40k {st.mean(_rate(fx[depth]).values()):.4f}  D40k "
                     f"{st.mean(_rate(ref_fx[depth]).values()):.4f}  D32k "
                     f"{st.mean(d32.values()):.4f}  D24k {st.mean(d24.values()):.4f}  O24k "
                     f"{st.mean(o.values()):.4f}  X16k {st.mean(x.values()):.4f}")
    d40 = {s: agg88.read_train(e88_out, cells.END, s) for s in SEEDS}
    for dist in (7, 8, 9, 10, 11):
        lines.append(f"  margin at distance {dist}: D3-40k "
                     f"{st.mean(agg87._band(tr[s], dist) for s in SEEDS):.4f}  D40k "
                     f"{st.mean(agg87._band(d40[s], dist) for s in SEEDS):.4f}")
    fb = _diffs({s: far(tr[s]) for s in SEEDS}, {s: far(d40[s]) for s in SEEDS})
    lines.append(f"  far band D3-40k - D40k: {st.mean(fb):+.4f}, p {one_sided_p(fb):.4f}")
    lines.append(f"  distinct states trained on, 32,000 to 40,000 (Gate V replay): D3 "
                 f"{st.mean(r['n_distinct_d3'] for r in vrecs):.0f}, D "
                 f"{st.mean(r['n_distinct_d'] for r in vrecs):.0f} (mean of 12)")
    lines.append(f"  training: loss_last {st.mean(tr[s]['loss_last'] for s in SEEDS):.4f}  "
                 f"encoder drift {st.mean(float(tr[s]['encoder_drift']) for s in SEEDS):.4f}  "
                 f"s/update {st.mean(tr[s]['s_per_update'] for s in SEEDS):.3f} (D40k "
                 f"{st.mean(d40[s]['s_per_update'] for s in SEEDS):.3f}); pre-flight "
                 f"{pre.get('s_per_update')} s/update, launch_ok {pre.get('launch_ok')}")
    wf = [r["wall_s"] for c in fx.values() for r in c.values()]
    ws = [r["wall_s"] for c in sc.values() for r in c.values()]
    lines.append(f"  search wall per cell: fixed {min(wf):.0f} to {max(wf):.0f} s, set cells "
                 f"{min(ws):.0f} to {max(ws):.0f} s")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    ap.add_argument("--gate-r", action="store_true",
                    help="only Gate R, before training; exit 1 when it fails")
    args = ap.parse_args()
    if args.gate_r:
        # Final review Important 2: compare the Gate R records as soon as they exist.
        r = gate_r(Path(args.out_dir), cells.E88_OUT)
        print(f"GATE R (reuse of EXP-088's D40k): (train) "
              f"{'PASS' if not r['t_bad'] else 'FAIL on seeds ' + str(r['t_bad'])}; (search) "
              f"{'PASS' if not r['s_bad'] else 'FAIL on ' + str(r['s_bad'])}", flush=True)
        if not r["ok"]:
            raise SystemExit(1)
        return
    res = run_all(args.out_dir)
    for line in res["lines"] + res["reported"]:
        print(line)


if __name__ == "__main__":
    main()
