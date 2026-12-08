"""EXP-088 aggregator: Gates C, V, R, S, H and T, Claims 1 to 3, the depth-9 guard, the one-line
verdict of spec section 7 with its unresolved band, and the GENERALISATION line. One-sided exact
sign-flip over all 4096 flips, paired by seed. D32k is read from EXP-087's tracked records under
EXP-087's own checks.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md, sections 5 to 8
(section 7 amended 2026-12-08).

Usage (repo root, PYTHONPATH=src):
    python experiments/088_two_move_40k/aggregate.py
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


preflight = _load("exp088_preflight", HERE / "preflight.py")
gatev, gateh, gater = preflight.gatev, preflight.gateh, preflight.gater
cells, sets = gater.cells, gater.evaluate.sets
c87 = cells.c87
agg87 = _load("exp087_aggregate", cells.E87 / "aggregate.py")
agg86, agg85, a80 = agg87.agg86, agg87.agg85, agg87.a80
one_sided_p, far, overall = a80.one_sided_p, a80.far, a80.overall
_read, _expect, check_one_checkout = agg85._read, agg85._expect, agg85.check_one_checkout

from neuromorphic.envs.cube import SOLVED  # noqa: E402

SEEDS = list(cells.SEEDS)
CLAIM_ALPHA = a80.CLAIM_ALPHA
C_MIN = 0.03
C3_MIN = 0.05
GATE_T_THRESHOLD = a80.GATE_T_THRESHOLD
GUARD_DROP = agg85.GUARD_DROP
# Final review Important 1: a mean of per-seed rate differences whose counts sum exactly to a
# bar (72 states for 0.03, 120 for 0.05) lands one ULP either side of it in float. The spec's
# "mean >= bar" and "at or below -0.05" include the bar, so compare with this tolerance (far
# below the 1/2400 lattice the means live on). Set before any number exists.
EPS = 1e-12


def claim_verdict(diffs, bar) -> tuple[str, float, float]:
    p, m = one_sided_p(diffs), st.mean(diffs)
    if p < CLAIM_ALPHA and m > 0:
        return ("CONFIRMED" if m >= bar - EPS else "CONFIRMED (SMALL)"), p, m
    return "REFUTED", p, m


def guard_trips(d9_diffs) -> bool:
    """The depth-9 guard: a mean drop of at least 0.05 (bar included) that a one-sided test for
    a drop finds. EXP-085's own version compares the float mean without the tolerance."""
    return (st.mean(d9_diffs) <= GUARD_DROP + EPS
            and one_sided_p([-d for d in d9_diffs]) < CLAIM_ALPHA)


def verdict(c_ok, v_ok, r_ok, s_ok, h_ok, t_ok, c1, p1, m1, guard) -> str:
    """Spec section 7, one line (amended 2026-12-08: a small confirmed gain with the guard
    tripped reads STILL PAYS AT DEPTH 11, COSTS DEPTH 9). Claims 2 and 3 never change it."""
    if not c_ok:
        return "VOID"
    if not v_ok:
        return "VOID (REPLAY NOT THE TRAINING STREAM)"
    if not r_ok:
        return "VOID (REFERENCE NOT REPRODUCED)"
    if not s_ok:
        return "VOID (SETS WRONG)"
    if not h_ok:
        return "VOID (NOT REPRODUCIBLE)"
    if not t_ok:
        return "UNRESOLVED (ARM UNTRAINED)"
    if c1 in ("CONFIRMED", "CONFIRMED (SMALL)") and guard:
        return "TWO-MOVE TRAINING STILL PAYS AT DEPTH 11, COSTS DEPTH 9"
    if c1 == "CONFIRMED":
        return "TWO-MOVE TRAINING STILL PAYS AT 40,000"
    if c1 == "CONFIRMED (SMALL)":
        return "TWO-MOVE TRAINING STILL PAYS, BY LESS THAN 0.03"
    if m1 >= C_MIN - EPS and p1 >= CLAIM_ALPHA:
        return "UNRESOLVED (GAIN BELOW RESOLUTION)"
    if guard:
        return "MORE TWO-MOVE TRAINING COSTS DEPTH 9"
    return "TWO-MOVE GAIN SATURATES BY 32,000"


def generalisation(voided, t_ok, c3, p3, m3) -> str | None:
    """Spec section 7's second line; none when a gate voided or Gate T failed."""
    if voided or not t_ok:
        return None
    if c3 == "CONFIRMED":
        return "SEEN CUBES EASIER BY 0.05 OR MORE"
    if c3 == "CONFIRMED (SMALL)":
        return "SEEN CUBES EASIER, BY LESS THAN 0.05"
    if m3 >= C3_MIN - EPS and p3 >= CLAIM_ALPHA:
        return "UNRESOLVED (GAP BELOW RESOLUTION)"
    return "NO SEEN/UNSEEN GAP OF 0.05"


def read_train(out, update, seed) -> dict:
    name = cells.record_name(update, seed)
    return _expect(_read(Path(out) / name), name, (
        ("arm", cells.ARM), ("seed", seed), ("n_updates", update), ("device", cells.DEVICE),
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
    name = name or cells.set_cell_name(judge, kind, seed)
    label = "random" if kind == "rand" else kind
    return _expect(_read(Path(out) / name), name, _cell_checks(judge, seed) + (
        ("depth", None), ("set", label), ("budget", cells.BUDGET)))


def _diffs(a: dict, b: dict) -> list:
    return [a[s] - b[s] for s in SEEDS]


def _rate(recs: dict) -> dict:
    return {s: recs[s]["success_rate"] for s in SEEDS}


def gate_s(out, srecs, set_cells, rand_cells, e87_sets, pre) -> dict:
    """Everything Gate S can check without the seen sets; the membership half is each sets
    record's own gate_s (sets.check_sets, run where the seen sets existed)."""
    bad = []
    want = {d: cells.QUOTAS[d] for d in cells.SET_DEPTHS}
    for s, r in zip(SEEDS, srecs):
        if r.get("pass") is not True or r.get("gate_s", {}).get("pass") is not True:
            bad.append(f"s{s}: sets record failed: {r.get('gate_s', {}).get('bad', [])[:3]}")
            continue
        states = {k: [tuple(x) for x in r[k]] for k in ("U", "K")}
        for k in ("U", "K"):
            if dict(Counter(r["distances"][k])) != want:
                bad.append(f"s{s} {k}: counts by distance {dict(Counter(r['distances'][k]))}")
            if len(set(states[k])) != len(states[k]):
                bad.append(f"s{s} {k}: repeated states")
            if SOLVED in states[k]:
                bad.append(f"s{s} {k}: holds the solved state")
            if sets.sets_sha(states[k]) != r["sha256"][k]:
                bad.append(f"s{s} {k}: sha does not match the states")
            c = set_cells[k][s]
            if c.get("set_sha256") != r["sha256"][k] or c.get("distances") != r["distances"][k]:
                bad.append(f"s{s} {k}: search record does not match its set")
        if set(states["U"]) & set(states["K"]):
            bad.append(f"s{s}: U and K overlap")
    for j, recs in rand_cells.items():
        for s in SEEDS:
            if (recs[s].get("set_sha256") != e87_sets[s]["sha256"]
                    or recs[s].get("distances") != e87_sets[s]["distances"]):
                bad.append(f"s{s} {j} rand: search record does not match EXP-087's set")
    if pre.get("launch_ok") is not True:
        bad.append("pre-flight: set builder not deterministic")
    return {"ok": not bad, "bad": bad}


def gate_r(out, e87_out) -> dict:
    t = [_expect(_read(out / cells.r_train_name(s)), cells.r_train_name(s),
                 (("arm", cells.ARM), ("seed", s), ("device", cells.DEVICE)))
         for s in gater.train_picks()]
    s_recs, s_bad = [], []
    for kind, s in gater.search_picks():
        if kind == "d11":
            mine = read_fixed(out, "D32k", 11, s, cells.r_search_name(kind, s))
            ref = agg87.read_fixed(e87_out, 11, s)
        else:
            mine = read_set(out, "D32k", "rand", s, cells.r_search_name(kind, s))
            ref = agg87.read_random(e87_out, "D32k", s)
        s_recs.append(mine)
        if not gater.same_cell(mine, ref):
            s_bad.append((kind, s))
    t_bad = [r["seed"] for r in t if r.get("equal") is not True]
    return {"ok": not t_bad and not s_bad, "t_bad": t_bad, "s_bad": s_bad, "records": t + s_recs}


def gate_h(out) -> dict:
    a_bad, hs = [], []
    for kind, s in gateh.search_picks():
        if kind == "d11":
            a = read_fixed(out, "D40k", 11, s)
            b = read_fixed(out, "D40k", 11, s, cells.h_search_name(kind, s))
        else:
            a = read_set(out, "D40k", "U", s)
            b = read_set(out, "D40k", "U", s, cells.h_search_name(kind, s))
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
    return {"verdict": v, "generalisation": None, "lines": lines + [f"VERDICT: {v}"],
            "claims": {}, "reported": []}


def run_all(out=cells.OUT, e87_out=cells.E87_OUT, e86_out=cells.E86_OUT,
            e85_out=cells.E85_OUT, e82_root=cells.E82_OUT) -> dict:
    out, e87_out = Path(out), Path(e87_out)
    gc = [_read(out / cells.gatec_name(s)) for s in SEEDS]
    gc_fail = [s for s, r in zip(SEEDS, gc) if r.get("pass") is not True]
    if gc_fail:
        return _void([f"GATE C (continuity): FAIL on seeds {gc_fail}"], "VOID")
    srecs = [_read(out / cells.sets_name(s)) for s in SEEDS]
    v_pre = [s for s, r in zip(SEEDS, srecs) if not all(r.get("gate_v", {}).values())
             or set(r.get("gate_v", {})) != {f"u{p}" for p in cells.V_POINTS}]
    v40 = gatev.check(out, write=False)
    v_line = (f"GATE V (replay is the training stream): before training "
              f"{'PASS' if not v_pre else 'FAIL on seeds ' + str(v_pre)}; at 40,000 "
              f"{'PASS' if v40['pass'] else 'FAIL ' + str(v40['per_seed'])}")
    gc_line = f"GATE C (continuity): PASS on {len(SEEDS)} of {len(SEEDS)}"
    if v_pre or not v40["pass"]:
        return _void([gc_line, v_line], "VOID (REPLAY NOT THE TRAINING STREAM)")
    if not all(r.get("pass") is True for r in srecs):
        bad = [(s, r.get("gate_s", {}).get("bad", [])[:2]) for s, r in zip(SEEDS, srecs)
               if r.get("pass") is not True]
        return _void([gc_line, v_line, f"GATE S (sets): FAIL {bad}"], "VOID (SETS WRONG)")
    tr = {u: {s: read_train(out, u, s) for s in SEEDS} for u in cells.RECORD_LEGS}
    fx = {(j, d): {s: read_fixed(out, j, d, s) for s in SEEDS}
          for j, d in (("D40k", 11), ("D40k", 9), ("D36k", 11))}
    sc = {(j, k): {s: read_set(out, j, k, s) for s in SEEDS}
          for j, k in (("D40k", "rand"), ("D36k", "rand"), ("D40k", "U"), ("D40k", "K"))}
    ref = {d: {s: agg87.read_fixed(e87_out, d, s) for s in SEEDS} for d in cells.DEPTHS}
    ref_rand = {s: agg87.read_random(e87_out, "D32k", s) for s in SEEDS}
    e87_sets = {s: _read(e87_out / c87.set_name(s)) for s in SEEDS}
    pre = _read(out / cells.PREFLIGHT_NAME)
    s_gate = gate_s(out, srecs, {"U": sc[("D40k", "U")], "K": sc[("D40k", "K")]},
                    {"D40k": sc[("D40k", "rand")], "D36k": sc[("D36k", "rand")]}, e87_sets, pre)
    r, h = gate_r(out, e87_out), gate_h(out)
    # Spec section 5: one git_commit across every EXP-088 record; EXP-087's keep their own.
    check_one_checkout(gc + srecs + [pre] + [x for u in tr for x in tr[u].values()]
                       + [x for c in fx.values() for x in c.values()]
                       + [x for c in sc.values() for x in c.values()]
                       + r["records"] + h["records"])
    end = tr[cells.END]
    t_ok = a80.gate_t([overall(end[s]) for s in SEEDS])
    rate = {key: _rate(v) for key, v in fx.items()}
    srate = {key: _rate(v) for key, v in sc.items()}
    ref_rate = {d: _rate(ref[d]) for d in cells.DEPTHS}
    rr32 = _rate(ref_rand)
    d11 = _diffs(rate[("D40k", 11)], ref_rate[11])
    d9 = _diffs(rate[("D40k", 9)], ref_rate[9])
    d2 = _diffs(srate[("D40k", "rand")], rr32)
    d3 = _diffs(srate[("D40k", "K")], srate[("D40k", "U")])
    c1, c2, c3 = claim_verdict(d11, C_MIN), claim_verdict(d2, C_MIN), claim_verdict(d3, C3_MIN)
    guard = guard_trips(d9)
    v = verdict(True, True, r["ok"], s_gate["ok"], h["ok"], t_ok, c1[0], c1[1], c1[2], guard)
    voided = v.startswith("VOID")
    g = generalisation(voided, t_ok, c3[0], c3[1], c3[2])
    u_rate = st.mean(srate[("D40k", "U")].values())
    lines = [
        gc_line, v_line,
        f"GATE R (reuse of EXP-087 arm D): (train) "
        f"{'PASS' if not r['t_bad'] else 'FAIL on seeds ' + str(r['t_bad'])}; (search) "
        f"{'PASS' if not r['s_bad'] else 'FAIL on ' + str(r['s_bad'])}",
        f"GATE S (sets): {'PASS' if s_gate['ok'] else 'FAIL ' + str(s_gate['bad'][:5])}",
        f"GATE H (reproducibility): (a) search replay "
        f"{'PASS' if not h['a_bad'] else 'FAIL on ' + str(h['a_bad'])}; (b) training replay "
        f"{'PASS' if not h['b_bad'] else 'FAIL on seeds ' + str(h['b_bad'])}",
        f"GATE T (trained): D40k {'PASS' if t_ok else 'FAIL'} mean overall "
        f"{st.mean(overall(end[s]) for s in SEEDS):.4f} vs {GATE_T_THRESHOLD:.5f}",
        _claim_line("CLAIM 1 J4V-D40k - J4V-D32k d11", d11, rate[("D40k", 11)], ref_rate[11], c1),
        _claim_line("CLAIM 2 D40k - D32k random cubes", d2, srate[("D40k", "rand")], rr32, c2),
        _claim_line("CLAIM 3 D40k seen (K) - never seen (U)", d3, srate[("D40k", "K")],
                    srate[("D40k", "U")], c3),
        f"GUARD J4V-D40k - J4V-D32k d9: diff {st.mean(d9):+.4f}, drop p "
        f"{one_sided_p([-x for x in d9]):.4f} -> {'TRIPPED' if guard else 'not tripped'}",
        f"VERDICT: {v}  (D40k on never-seen cubes {u_rate:.4f})"]
    if g is not None:
        lines.append(f"GENERALISATION: {g}  (D40k on never-seen cubes {u_rate:.4f})")
    return {"verdict": v, "generalisation": g, "lines": lines,
            "claims": {"1": c1, "2": c2, "3": c3},
            "reported": reported(out, e87_out, Path(e86_out), Path(e85_out), Path(e82_root),
                                 tr, fx, sc, ref, ref_rand, srecs)}


def _pooled(pairs) -> tuple:
    pairs = list(pairs)
    return (sum(t is not None for t in pairs) / len(pairs) if pairs else None), len(pairs)


def _fmt(label, val) -> str:
    v, n = val
    return f"{label} {v:.4f} (n {n})" if v is not None else f"{label} - (n 0)"


def _by_distance(recs) -> str:
    by = {}
    for s in SEEDS:
        for t, d in zip(recs[s]["per_state_steps"], recs[s]["distances"]):
            by.setdefault(d, []).append(t)
    return "  ".join(_fmt(str(d), _pooled(by[d])) for d in sorted(by))


def _split(recs, srecs, at) -> list[str]:
    seen, unseen = [], []
    for s, sr in zip(SEEDS, srecs):
        for t, f in zip(recs[s]["per_state_steps"], sr["rand_seen"][at]):
            (seen if f else unseen).append(t)
    return [_pooled(seen), _pooled(unseen)]


def reported(out, e87_out, e86_out, e85_out, e82_root, tr, fx, sc, ref, ref_rand,
             srecs) -> list[str]:
    lines = ["REPORTED (never confirmations):"]
    for (j, k), recs in sc.items():
        steps = [t for s in SEEDS for t in recs[s]["per_state_steps"] if t is not None]
        lines.append(f"  {k} {j}: {st.mean(recs[s]['success_rate'] for s in SEEDS):.4f}  mean "
                     f"steps solved {st.mean(steps) if steps else 0:.2f}  optimality "
                     f"{st.mean(recs[s]['optimality'] for s in SEEDS):.4f}")
        if k == "rand":
            lines.append("    by band: " + "  ".join(
                _fmt(b, x) for b, x in agg87.band_rates(recs).items()))
        else:
            lines.append(f"    {k} by distance: " + _by_distance(recs))
    s32, u32 = _split(ref_rand, srecs, "32000")
    s40, u40 = _split(sc[("D40k", "rand")], srecs, "40000")
    lines.append("  EXP-087 random cubes split: " + _fmt("D32k seen by 32,000", s32) + "  "
                 + _fmt("never seen by 32,000", u32) + "  " + _fmt("D40k seen by 40,000", s40)
                 + "  " + _fmt("never seen by 40,000", u40))
    rate36 = _rate(fx[("D36k", 11)])
    d = _diffs(rate36, _rate(ref[11]))
    lines.append(f"  D36k - D32k d11: {st.mean(d):+.4f}, p {one_sided_p(d):.4f}")
    d = _diffs(_rate(sc[("D36k", "rand")]), _rate(ref_rand))
    lines.append(f"  D36k - D32k random cubes: {st.mean(d):+.4f}, p {one_sided_p(d):.4f}")
    for depth in cells.DEPTHS:
        mine = _rate(fx[("D40k", depth)])
        d24 = {s: agg86.read_search(e86_out, depth, s)["success_rate"] for s in SEEDS}
        o = {s: agg85.read_search(e85_out, "O", depth, s)["success_rate"] for s in SEEDS}
        x = {s: _read(e82_root / f"exp082_J4V-X16k_d{depth}_s{s}.json")["success_rate"]
             for s in SEEDS}
        lines.append(f"  d{depth}: D40k {st.mean(mine.values()):.4f}  D32k "
                     f"{st.mean(_rate(ref[depth]).values()):.4f}  D24k "
                     f"{st.mean(d24.values()):.4f}  O24k {st.mean(o.values()):.4f}  X16k "
                     f"{st.mean(x.values()):.4f}")
    d32 = {s: agg87.read_train(e87_out, cells.START, s) for s in SEEDS}
    for dist in (7, 8, 9, 10, 11):
        cols = [f"u{cells.START} {st.mean(agg87._band(d32[s], dist) for s in SEEDS):.4f}"]
        cols += [f"u{u} {st.mean(agg87._band(tr[u][s], dist) for s in SEEDS):.4f}"
                 for u in cells.RECORD_LEGS]
        lines.append(f"  margin at distance {dist}: " + "  ".join(cols))
    e = tr[cells.END]
    fb = _diffs({s: far(e[s]) for s in SEEDS}, {s: far(d32[s]) for s in SEEDS})
    lines.append(f"  far band D40k - D32k: {st.mean(fb):+.4f}, p {one_sided_p(fb):.4f}")
    lines.append(f"  coverage: seen by 32,000 {st.mean(r['n_seen']['32000'] for r in srecs):.0f}"
                 f", by 40,000 {st.mean(r['n_seen']['40000'] for r in srecs):.0f} (mean of "
                 f"seeds); unseen at 40,000 by distance (seed 0) {srecs[0]['unseen_by_distance']}")
    loss = [e[s]["loss_last"] for s in SEEDS if e[s].get("loss_last") is not None]
    sp = [tr[u][s]["s_per_update"] for u in cells.RECORD_LEGS for s in SEEDS]
    lines.append(f"  D40k: loss_last {st.mean(loss) if loss else None}  encoder drift "
                 f"{st.mean(e[s]['encoder_drift'] for s in SEEDS):.3f}  s/update {st.mean(sp):.3f}")
    wf = [r["wall_s"] for c in fx.values() for r in c.values()]
    ws = [r["wall_s"] for c in sc.values() for r in c.values()]
    lines.append(f"  search wall per cell: fixed {min(wf):.0f} to {max(wf):.0f} s, set cells "
                 f"{min(ws):.0f} to {max(ws):.0f} s")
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
