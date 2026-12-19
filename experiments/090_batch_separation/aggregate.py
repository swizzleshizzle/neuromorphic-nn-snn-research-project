"""EXP-090 aggregator: Gates C, R, V, H and T, the two contrasts that split EXP-089's depth-9
gap (S = D40k minus D2s-40k, the smaller batch; T = D2s-40k minus D3-40k, the three-move target,
tested both ways), and the one-line verdict of spec section 7, rows applied top to bottom.
Exact sign-flip over all 4096 flips, paired by seed (and state). D3-40k is read from EXP-089's
tracked records and D40k from EXP-088's, each under its own experiment's checks.

Spec: docs/superpowers/specs/2026-12-19-exp090-batch-separation-design.md, sections 5 to 8.

Usage (repo root, PYTHONPATH=src):
    python experiments/090_batch_separation/aggregate.py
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


preflight = _load("exp090_preflight", HERE / "preflight.py")
gateh, gater = preflight.gateh, preflight.gater
evaluate = gater.evaluate
gatev = evaluate.train.gatec.gatev
cells = gater.cells
c88, c87 = cells.c88, cells.c87
agg89 = _load("exp089_aggregate_for_90", cells.E89 / "aggregate.py")
agg88 = agg89.agg88
agg87, a80 = agg88.agg87, agg88.a80
one_sided_p, far, overall = a80.one_sided_p, a80.far, a80.overall
_read, _expect, check_one_checkout = agg88._read, agg88._expect, agg88.check_one_checkout

SEEDS = list(cells.SEEDS)
GATE_T_THRESHOLD = a80.GATE_T_THRESHOLD
EPS = agg88.EPS  # a mean exactly on a bar lands one ULP off it in float; the bar is included


def carries(diffs, alpha) -> tuple[bool, float, float]:
    """Spec section 6: a piece carries the gap when its mean is at least 0.015 (bar included)
    and its one-sided p is below its alpha. Returns (carries, p, mean)."""
    p, m = one_sided_p(diffs), st.mean(diffs)
    return (m >= cells.CARRY_MIN - EPS and p < alpha), p, m


def verdict(c_ok, r_ok, v_ok, h_ok, t_ok, s_carries, t_carries, trev_carries) -> str:
    """Spec section 7, one line; the first row that matches is the verdict."""
    if not c_ok:
        return "VOID"
    if not r_ok:
        return "VOID (REFERENCE NOT REPRODUCED)"
    if not v_ok:
        return "VOID (NOT D3'S BATCHES)"
    if not h_ok:
        return "VOID (NOT REPRODUCIBLE)"
    if not t_ok:
        return "UNRESOLVED (ARM UNTRAINED)"
    if trev_carries:
        return "THREE-MOVE TARGETS HELP AT MATCHED STATES"
    if s_carries and not t_carries:
        return "THE SMALLER BATCH, NOT THE TARGET"
    if t_carries and not s_carries:
        return "THE THREE-MOVE TARGET, NOT THE SMALLER BATCH"
    if s_carries and t_carries:
        return "BOTH THE TARGET AND THE SMALLER BATCH"
    return "UNRESOLVED (THE GAP SPLITS BELOW RESOLUTION)"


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


def _ref_fixed(judge, depth, seed, e89_out, e88_out) -> dict:
    if judge == "D3-40k":
        return agg89.read_fixed(e89_out, "D3-40k", depth, seed)
    return agg88.read_fixed(e88_out, "D40k", depth, seed)


def _ref_rand(judge, seed, e89_out, e88_out) -> dict:
    if judge == "D3-40k":
        return agg89.read_set(e89_out, "D3-40k", "rand", seed)
    return agg88.read_set(e88_out, "D40k", "rand", seed)


def _diffs(a: dict, b: dict) -> list:
    return [a[s] - b[s] for s in SEEDS]


def _rate(recs: dict) -> dict:
    return {s: recs[s]["success_rate"] for s in SEEDS}


def gate_r(out, e89_out, e88_out) -> dict:
    t = [_expect(_read(out / cells.r_train_name(s)), cells.r_train_name(s),
                 (("arm", "D3"), ("seed", s), ("device", cells.DEVICE),
                  ("target_depth", cells.R_TARGET_DEPTH), ("batch", cells.R_BATCH)))
         for s in gater.train_picks()]
    s_recs, s_bad = [], []
    for judge, s in gater.search_picks():
        mine = read_fixed(out, judge, 9, s, cells.r_search_name(judge, s))
        s_recs.append(mine)
        if not gater.same_cell(mine, _ref_fixed(judge, 9, s, e89_out, e88_out)):
            s_bad.append((judge, s))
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
    for s in gateh.search_picks():
        a = read_fixed(out, "D2s-40k", 9, s)
        b = read_fixed(out, "D2s-40k", 9, s, cells.h_search_name("d9", s))
        hs.append(b)
        if not gater.same_cell(a, b):
            a_bad.append(s)
    b = [_expect(_read(out / cells.h_train_name(s)), cells.h_train_name(s),
                 (("arm", cells.ARM), ("seed", s), ("device", cells.DEVICE)))
         for s in gateh.train_picks()]
    b_bad = [r["seed"] for r in b if r.get("equal") is not True]
    return {"ok": not a_bad and not b_bad, "a_bad": a_bad, "b_bad": b_bad, "records": hs + b}


def _line(label, a, b, res, alpha) -> str:
    c, p, m = res
    d = _diffs(a, b)
    return (f"{label}: {st.mean(a.values()):.4f} vs {st.mean(b.values()):.4f}, diff {m:+.4f}, "
            f"ahead on {sum(x > 0 for x in d)} of 12, p {p:.4f} (alpha {alpha}) -> "
            f"{'CARRIES' if c else 'does not carry'}")


def _void(lines, v) -> dict:
    return {"verdict": v, "lines": lines + [f"VERDICT: {v}"], "contrasts": {}, "reported": []}


def run_all(out=cells.OUT, e89_out=cells.E89_OUT, e88_out=cells.E88_OUT,
            e87_out=cells.E87_OUT) -> dict:
    out, e89_out, e88_out = Path(out), Path(e89_out), Path(e88_out)
    gc = [_read(out / cells.gatec_name(s)) for s in SEEDS]
    gc_fail = [s for s, r in zip(SEEDS, gc) if r.get("pass") is not True]
    if gc_fail:
        return _void([f"GATE C (continuity): FAIL on seeds {gc_fail}"], "VOID")
    gc_line = f"GATE C (continuity): PASS on {len(SEEDS)} of {len(SEEDS)}"
    r = gate_r(out, e89_out, e88_out)
    r_line = (f"GATE R (reuse of D3-40k and D40k): (train) "
              f"{'PASS' if not r['t_bad'] else 'FAIL on seeds ' + str(r['t_bad'])}; (search) "
              f"{'PASS' if not r['s_bad'] else 'FAIL on ' + str(r['s_bad'])}")
    if not r["ok"]:
        return _void([gc_line, r_line], "VOID (REFERENCE NOT REPRODUCED)")
    v = gate_v(out)
    v_line = (f"GATE V (D2s trains on D3's batches): before training "
              f"{'PASS' if not v['pre_bad'] else 'FAIL on seeds ' + str(v['pre_bad'])}; at "
              f"40,000 {'PASS' if v['post']['pass'] else 'FAIL ' + str(v['post']['per_seed'])}")
    if not v["ok"]:
        return _void([gc_line, r_line, v_line], "VOID (NOT D3'S BATCHES)")
    tr = {s: read_train(out, s) for s in SEEDS}
    fx = {d: {s: read_fixed(out, "D2s-40k", d, s) for s in SEEDS} for d in cells.DEPTHS}
    rd = {s: read_rand(out, "D2s-40k", s) for s in SEEDS}
    ref_fx = {j: {d: {s: _ref_fixed(j, d, s, e89_out, e88_out) for s in SEEDS}
                  for d in cells.DEPTHS} for j in ("D3-40k", "D40k")}
    ref_rd = {j: {s: _ref_rand(j, s, e89_out, e88_out) for s in SEEDS}
              for j in ("D3-40k", "D40k")}
    h = gate_h(out)
    pre = _read(out / cells.PREFLIGHT_NAME)
    # Spec section 5: one git_commit across every EXP-090 record; the references keep their own.
    check_one_checkout(gc + v["records"] + [pre] + list(tr.values())
                       + [x for c in fx.values() for x in c.values()] + list(rd.values())
                       + r["records"] + h["records"])
    t_ok = a80.gate_t([overall(tr[s]) for s in SEEDS])
    dd = cells.DECIDING_DEPTH
    mine, d3, d40 = _rate(fx[dd]), _rate(ref_fx["D3-40k"][dd]), _rate(ref_fx["D40k"][dd])
    s_res = carries(_diffs(d40, mine), cells.S_ALPHA)
    t_res = carries(_diffs(mine, d3), cells.T_ALPHA)
    trev_res = carries(_diffs(d3, mine), cells.T_ALPHA)
    vd = verdict(True, True, True, h["ok"], t_ok, s_res[0], t_res[0], trev_res[0])
    lines = [
        gc_line, r_line, v_line,
        f"GATE H (reproducibility): (a) search replay "
        f"{'PASS' if not h['a_bad'] else 'FAIL on seeds ' + str(h['a_bad'])}; (b) training "
        f"replay {'PASS' if not h['b_bad'] else 'FAIL on seeds ' + str(h['b_bad'])}",
        f"GATE T (trained): D2s-40k {'PASS' if t_ok else 'FAIL'} mean overall "
        f"{st.mean(overall(tr[s]) for s in SEEDS):.4f} vs {GATE_T_THRESHOLD:.5f}",
        _line(f"S (smaller batch) D40k - D2s-40k d{dd}", d40, mine, s_res, cells.S_ALPHA),
        _line(f"T (three-move target) D2s-40k - D3-40k d{dd}", mine, d3, t_res, cells.T_ALPHA),
        _line(f"T reversed D3-40k - D2s-40k d{dd}", d3, mine, trev_res, cells.T_ALPHA),
        f"  (S + T = D40k - D3-40k = {st.mean(_diffs(d40, d3)):+.4f}, EXP-089's gap)",
        f"VERDICT: {vd}"]
    return {"verdict": vd, "lines": lines,
            "contrasts": {"S": s_res, "T": t_res, "T_reversed": trev_res},
            "reported": reported(Path(e87_out), tr, fx, rd, ref_fx, ref_rd, v["records"], pre,
                                 e89_out, e88_out)}


def _pair_line(label, a, b) -> str:
    d = _diffs(a, b)
    return (f"  {label}: {st.mean(d):+.4f}, ahead on {sum(x > 0 for x in d)} of 12, p "
            f"{one_sided_p(d):.4f}, drop p {one_sided_p([-x for x in d]):.4f}")


def reported(e87_out, tr, fx, rd, ref_fx, ref_rd, vrecs, pre, e89_out, e88_out) -> list[str]:
    lines = ["REPORTED (never confirmations; random cubes and depth 11 are underpowered for a "
             "0.015 split):"]
    mine_r, d3_r, d40_r = _rate(rd), _rate(ref_rd["D3-40k"]), _rate(ref_rd["D40k"])
    lines.append(f"  random cubes: D2s-40k {st.mean(mine_r.values()):.4f}  D3-40k "
                 f"{st.mean(d3_r.values()):.4f}  D40k {st.mean(d40_r.values()):.4f}")
    lines.append(_pair_line("random S D40k - D2s-40k", d40_r, mine_r))
    lines.append(_pair_line("random T D2s-40k - D3-40k", mine_r, d3_r))
    lines.append("    random by distance: D2s-40k " + agg88._by_distance(rd))
    for depth in cells.DEPTHS:
        mine, d3 = _rate(fx[depth]), _rate(ref_fx["D3-40k"][depth])
        d40 = _rate(ref_fx["D40k"][depth])
        d32 = {s: agg87.read_fixed(e87_out, depth, s)["success_rate"] for s in SEEDS}
        lines.append(f"  d{depth}: D2s-40k {st.mean(mine.values()):.4f}  D3-40k "
                     f"{st.mean(d3.values()):.4f}  D40k {st.mean(d40.values()):.4f}  D32k "
                     f"{st.mean(d32.values()):.4f}")
        if depth != cells.DECIDING_DEPTH:
            lines.append(_pair_line(f"d{depth} S D40k - D2s-40k", d40, mine))
            lines.append(_pair_line(f"d{depth} T D2s-40k - D3-40k", mine, d3))
        lines.append(_pair_line(f"d{depth} D2s-40k - D32k (did batch-50 two-move training move?)",
                                mine, d32))
    d3t = {s: agg89.read_train(e89_out, s) for s in SEEDS}
    d40t = {s: agg88.read_train(e88_out, cells.END, s) for s in SEEDS}
    for dist in (7, 8, 9, 10, 11):
        lines.append(f"  margin at distance {dist}: D2s-40k "
                     f"{st.mean(agg87._band(tr[s], dist) for s in SEEDS):.4f}  D3-40k "
                     f"{st.mean(agg87._band(d3t[s], dist) for s in SEEDS):.4f}  D40k "
                     f"{st.mean(agg87._band(d40t[s], dist) for s in SEEDS):.4f}")
    for name, ref in (("D3-40k", d3t), ("D40k", d40t)):
        fb = _diffs({s: far(tr[s]) for s in SEEDS}, {s: far(ref[s]) for s in SEEDS})
        lines.append(f"  far band D2s-40k - {name}: {st.mean(fb):+.4f}, p {one_sided_p(fb):.4f}")
    lines.append(f"  distinct states trained on, 32,000 to 40,000 (Gate V replay): "
                 f"{st.mean(r['n_distinct'] for r in vrecs):.0f} (mean of 12)")
    lines.append(f"  training: loss_last {st.mean(tr[s]['loss_last'] for s in SEEDS):.4f}  "
                 f"encoder drift {st.mean(float(tr[s]['encoder_drift']) for s in SEEDS):.4f}  "
                 f"s/update {st.mean(tr[s]['s_per_update'] for s in SEEDS):.3f} (D3 "
                 f"{st.mean(d3t[s]['s_per_update'] for s in SEEDS):.3f}, D40k "
                 f"{st.mean(d40t[s]['s_per_update'] for s in SEEDS):.3f}); pre-flight "
                 f"{pre.get('s_per_update')} s/update, launch_ok {pre.get('launch_ok')}")
    wf = [r["wall_s"] for c in fx.values() for r in c.values()]
    ws = [r["wall_s"] for r in rd.values()]
    lines.append(f"  search wall per cell: fixed {min(wf):.0f} to {max(wf):.0f} s, random "
                 f"{min(ws):.0f} to {max(ws):.0f} s")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    ap.add_argument("--gate-r", action="store_true",
                    help="only Gate R, before training; exit 1 when it fails")
    args = ap.parse_args()
    if args.gate_r:
        r = gate_r(Path(args.out_dir), cells.E89_OUT, cells.E88_OUT)
        print(f"GATE R (reuse of D3-40k and D40k): (train) "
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
