"""EXP-087 aggregator: Gates C, R, S, H and T, Claims 1 to 3, the depth-9 guard, and the one-line
verdict of spec section 7, including its unresolved band. One-sided exact sign-flip over all
4096 flips, paired by seed. D24k is read from EXP-086's tracked records under EXP-086's own
checks; O24k's random cells are EXP-087's.

Spec: docs/superpowers/specs/2026-12-05-exp087-two-move-longer-random-cubes-design.md, sections
5 to 8.

Usage (repo root, PYTHONPATH=src):
    python experiments/087_two_move_longer/aggregate.py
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


gateh = _load("exp087_gateh", HERE / "gateh.py")
gater = gateh.gater
cells = gateh.cells
randset = gateh.gatec.randset
agg86 = _load("exp086_aggregate", cells.E86 / "aggregate.py")
agg85, a80 = agg86.agg85, agg86.a80
one_sided_p, far, overall = a80.one_sided_p, a80.far, a80.overall
claim1_verdict, guard_trips = agg85.claim1_verdict, agg85.guard_trips
_read, _expect, check_one_checkout = agg85._read, agg85._expect, agg85.check_one_checkout

SEEDS = list(cells.SEEDS)
CLAIM_ALPHA = a80.CLAIM_ALPHA
C_MIN = agg85.C1_MIN
GUARD_DROP = agg85.GUARD_DROP
GATE_T_THRESHOLD = a80.GATE_T_THRESHOLD


def verdict(c_ok, r_ok, s_ok, h_ok, t_ok, c1, p1, m1, guard) -> str:
    """Spec section 7, one line. CONFIRMED (SMALL) falls through to the next row. Claims 2 and 3
    print their own lines and never change it."""
    if not c_ok:
        return "VOID"
    if not r_ok:
        return "VOID (REFERENCE NOT REPRODUCED)"
    if not s_ok:
        return "VOID (RANDOM SET NOT UNIFORM)"
    if not h_ok:
        return "VOID (NOT REPRODUCIBLE)"
    if not t_ok:
        return "UNRESOLVED (ARM UNTRAINED)"
    if c1 == "CONFIRMED" and guard:
        return "TWO-MOVE TRAINING KEEPS PAYING AT DEPTH 11, COSTS DEPTH 9"
    if c1 == "CONFIRMED":
        return "TWO-MOVE TRAINING KEEPS PAYING"
    if m1 >= C_MIN and p1 >= CLAIM_ALPHA:
        return "UNRESOLVED (GAIN BELOW RESOLUTION)"
    if guard:
        return "MORE TWO-MOVE TRAINING COSTS DEPTH 9"
    return "TWO-MOVE GAIN SATURATES BY 24,000"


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


def read_fixed(out, depth, seed, name=None, judge="D32k") -> dict:
    name = name or cells.search_name(judge, depth, seed)
    return _expect(_read(Path(out) / name), name, _cell_checks(judge, seed) + (
        ("depth", depth), ("set", "fixed"), ("budget", 2 * depth + 3)))


def read_random(out, judge, seed, name=None) -> dict:
    name = name or cells.random_name(judge, seed)
    return _expect(_read(Path(out) / name), name, _cell_checks(judge, seed) + (
        ("depth", None), ("set", "random"), ("budget", cells.BUDGET)))


def _diffs(a: dict, b: dict) -> list:
    return [a[s] - b[s] for s in SEEDS]


def _rate(recs: dict) -> dict:
    return {s: recs[s]["success_rate"] for s in SEEDS}


def gate_r(out, e86_out) -> dict:
    t = [_expect(_read(out / cells.r_train_name(s)), cells.r_train_name(s),
                 (("arm", cells.ARM), ("seed", s), ("device", cells.DEVICE)))
         for s in gater.train_picks()]
    s_recs = [read_fixed(out, d, s, cells.r_search_name(d, s), judge="D24k")
              for d, s in gater.search_picks()]
    t_bad = [r["seed"] for r in t if r.get("equal") is not True]
    s_bad = [(d, s) for (d, s), r in zip(gater.search_picks(), s_recs)
             if not gater.same_cell(r, agg86.read_search(e86_out, d, s))]
    return {"ok": not t_bad and not s_bad, "t_bad": t_bad, "s_bad": s_bad, "records": t + s_recs}


def gate_s(out, sets, rnd) -> dict:
    g = randset.gate_s(sets)
    # Every random record must have searched exactly its seed's recorded set.
    mismatched = [(j, s) for j in cells.JUDGES for s, rs in zip(SEEDS, sets)
                  if rnd[j][s].get("set_sha256") != rs["sha256"]
                  or rnd[j][s].get("distances") != rs["distances"]]
    return {**g, "ok": g["pass"] and not mismatched, "mismatched": mismatched}


def gate_h(out) -> dict:
    a_bad = []
    hs = []
    for kind, s in gateh.search_picks():
        if kind == "d11":
            a, b = read_fixed(out, 11, s), read_fixed(out, 11, s, cells.h_search_name(kind, s))
        else:
            a = read_random(out, "D32k", s)
            b = read_random(out, "D32k", s, cells.h_search_name(kind, s))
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


def run_all(out=cells.OUT, e86_out=cells.E86_OUT, e85_out=cells.E85_OUT,
            e82_root=cells.E82_OUT) -> dict:
    out, e86_out, e85_out, e82_root = Path(out), Path(e86_out), Path(e85_out), Path(e82_root)
    gc = [_read(out / cells.gatec_name(s)) for s in SEEDS]
    gc_fail = [s for s, r in zip(SEEDS, gc) if r.get("pass") is not True]
    if gc_fail:
        return {"verdict": verdict(False, False, False, False, False, "VOID", 1.0, 0.0, False),
                "lines": [f"GATE C (continuity): FAIL on seeds {gc_fail}",
                          "VERDICT: VOID"], "reported": []}
    tr = {u: {s: read_train(out, u, s) for s in SEEDS} for u in cells.RECORD_LEGS}
    fx = {d: {s: read_fixed(out, d, s) for s in SEEDS} for d in cells.DEPTHS}
    ref = {d: {s: agg86.read_search(e86_out, d, s) for s in SEEDS} for d in cells.DEPTHS}
    rnd = {j: {s: read_random(out, j, s) for s in SEEDS} for j in cells.JUDGES}
    sets = [_read(out / cells.set_name(s)) for s in SEEDS]
    r, s_gate, h = gate_r(out, e86_out), gate_s(out, sets, rnd), gate_h(out)
    # Spec section 5: one git_commit across every EXP-087 record; EXP-086's keep their own.
    check_one_checkout(gc + sets + [x for u in tr for x in tr[u].values()]
                       + [x for d in fx for x in fx[d].values()]
                       + [x for j in rnd for x in rnd[j].values()] + r["records"] + h["records"])
    end = tr[cells.END]
    t_ok = a80.gate_t([overall(end[s]) for s in SEEDS])
    rate = {d: _rate(fx[d]) for d in cells.DEPTHS}
    ref_rate = {d: _rate(ref[d]) for d in cells.DEPTHS}
    rr = {j: _rate(rnd[j]) for j in cells.JUDGES}
    d11, d9 = _diffs(rate[11], ref_rate[11]), _diffs(rate[9], ref_rate[9])
    d2, d3 = _diffs(rr["D32k"], rr["D24k"]), _diffs(rr["D24k"], rr["O24k"])
    c1, c2, c3 = claim1_verdict(d11), claim1_verdict(d2), claim1_verdict(d3)
    guard = guard_trips(d9)
    v = verdict(True, r["ok"], s_gate["ok"], h["ok"], t_ok, c1[0], c1[1], c1[2], guard)
    lines = [
        f"GATE C (continuity): PASS on {len(SEEDS)} of {len(SEEDS)}",
        f"GATE R (reuse of EXP-086 arm D): (train) "
        f"{'PASS' if not r['t_bad'] else 'FAIL on seeds ' + str(r['t_bad'])}; (search) "
        f"{'PASS' if not r['s_bad'] else 'FAIL on ' + str(r['s_bad'])}",
        f"GATE S (random set uniform): {'PASS' if s_gate['ok'] else 'FAIL'}, worst band gap "
        f"{s_gate['worst']:.4f} (bar {cells.GATE_S_TOL}), repeats {s_gate['repeats']}, solved "
        f"{s_gate['solved_present']}, records not matching their set {s_gate['mismatched']}",
        f"GATE H (reproducibility): (a) search replay "
        f"{'PASS' if not h['a_bad'] else 'FAIL on ' + str(h['a_bad'])}; (b) training replay "
        f"{'PASS' if not h['b_bad'] else 'FAIL on seeds ' + str(h['b_bad'])}",
        f"GATE T (trained): D32k {'PASS' if t_ok else 'FAIL'} mean overall "
        f"{st.mean(overall(end[s]) for s in SEEDS):.4f} vs {GATE_T_THRESHOLD:.5f}",
        _claim_line("CLAIM 1 J4V-D32k - J4V-D24k d11", d11, rate[11], ref_rate[11], c1),
        _claim_line("CLAIM 2 D32k - D24k random cubes", d2, rr["D32k"], rr["D24k"], c2),
        _claim_line("CLAIM 3 D24k - O24k random cubes", d3, rr["D24k"], rr["O24k"], c3),
        f"GUARD J4V-D32k - J4V-D24k d9: diff {st.mean(d9):+.4f}, drop p "
        f"{one_sided_p([-x for x in d9]):.4f} -> {'TRIPPED' if guard else 'not tripped'}",
        f"VERDICT: {v}"]
    return {"verdict": v, "lines": lines, "claims": {"1": c1, "2": c2, "3": c3},
            "reported": reported(out, e86_out, e85_out, e82_root, tr, fx, rnd, rate)}


def _band(rec, d) -> float:
    b = rec["gate_l"]["by_distance"][str(d)]
    return b["hit"] - b["chance"]


def band_rates(recs: dict) -> dict:
    """Pooled over seeds: solved share per distance band, plus the count in each band."""
    hit = {b: 0 for b in cells.BANDS}
    n = {b: 0 for b in cells.BANDS}
    for s in SEEDS:
        for t, d in zip(recs[s]["per_state_steps"], recs[s]["distances"]):
            n[randset.band(d)] += 1
            hit[randset.band(d)] += t is not None
    return {b: (hit[b] / n[b] if n[b] else None, n[b]) for b in cells.BANDS}


def reported(out, e86_out, e85_out, e82_root, tr, fx, rnd, rate) -> list[str]:
    lines = ["REPORTED (never confirmations):"]
    for j in cells.JUDGES:
        br = band_rates(rnd[j])
        steps = [t for s in SEEDS for t in rnd[j][s]["per_state_steps"] if t is not None]
        lines.append(f"  random cubes {j}: {st.mean(rnd[j][s]['success_rate'] for s in SEEDS):.4f}"
                     f"  mean steps solved {st.mean(steps) if steps else 0:.2f}  optimality "
                     f"{st.mean(rnd[j][s]['optimality'] for s in SEEDS):.4f}")
        lines.append("    by distance: " + "  ".join(
            f"{b} {v:.4f} (n {k})" if v is not None else f"{b} - (n 0)"
            for b, (v, k) in br.items()))
    for d in cells.DEPTHS:
        o = {s: agg85.read_search(e85_out, "O", d, s)["success_rate"] for s in SEEDS}
        x = {s: _read(e82_root / f"exp082_J4V-X16k_d{d}_s{s}.json")["success_rate"]
             for s in SEEDS}
        lines.append(f"  d{d}: D32k {st.mean(rate[d].values()):.4f}  EXP-085 O {st.mean(o.values()):.4f}"
                     f" (D32k - O {st.mean(_diffs(rate[d], o)):+.4f})  EXP-082 X16k "
                     f"{st.mean(x.values()):.4f}")
    d24 = {s: agg86.read_train(e86_out, cells.START, s) for s in SEEDS}
    for d in (7, 8, 9, 10, 11):
        cols = [f"u{cells.START} {st.mean(_band(d24[s], d) for s in SEEDS):.4f}"]
        cols += [f"u{u} {st.mean(_band(tr[u][s], d) for s in SEEDS):.4f}"
                 for u in cells.RECORD_LEGS]
        lines.append(f"  margin at distance {d}: " + "  ".join(cols))
    e = tr[cells.END]
    fb = _diffs({s: far(e[s]) for s in SEEDS}, {s: far(d24[s]) for s in SEEDS})
    lines.append(f"  far band D32k - D24k: {st.mean(fb):+.4f}, p {one_sided_p(fb):.4f}")
    loss = [e[s]["loss_last"] for s in SEEDS if e[s].get("loss_last") is not None]
    sp = [tr[u][s]["s_per_update"] for u in cells.RECORD_LEGS for s in SEEDS]
    lines.append(f"  D32k: loss_last {st.mean(loss) if loss else None}  encoder drift "
                 f"{st.mean(e[s]['encoder_drift'] for s in SEEDS):.3f}  s/update {st.mean(sp):.3f}")
    for k in ("optimality", "mean_steps", "goal_fired_frac"):
        lines.append(f"  D32k d11 {k}: {st.mean(fx[11][s][k] for s in SEEDS):.4f}")
    wf = [fx[d][s]["wall_s"] for d in cells.DEPTHS for s in SEEDS]
    wr = [rnd[j][s]["wall_s"] for j in cells.JUDGES for s in SEEDS]
    lines.append(f"  search wall per cell: fixed {min(wf):.0f} to {max(wf):.0f} s, random "
                 f"{min(wr):.0f} to {max(wr):.0f} s")
    pre = _read(out / cells.PREFLIGHT_NAME)
    lines.append(f"  pre-flight: {pre.get('s_per_state')} s per random state, sampler "
                 f"deterministic {pre.get('sampler_deterministic')}")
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
