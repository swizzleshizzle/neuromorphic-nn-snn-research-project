"""EXP-092 aggregator, run on the VPS: every gate, the three claims on D3g-40k minus D2g-40k (random
cubes, depth 11, depth 9), and the one-line verdict of spec section 7 with its 95% interval. Exact
sign-flip over all 4096 flips, paired by seed. `claim` and `verdict` take only differences and
gate results, so the laptop fallback can reuse them.

Usage (VPS, repo root, PYTHONPATH=src, after verify.py):
    python experiments/092_three_move_full_batch/aggregate.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
verify = cells.load("exp092_verify", HERE / "verify.py")
gates = cells.load("exp092_gates", HERE / "gates.py")
twin, search, read = gates.twin, gates.search, verify.read
agg88 = cells.load("exp088_aggregate_for_92", cells.E88 / "aggregate.py")
agg87, a80 = agg88.agg87, agg88.a80
one_sided_p, overall = a80.one_sided_p, a80.overall
EPS = agg88.EPS  # a mean exactly on a bar lands one ULP off it in float; the bar is included
T_975_11 = 2.200985  # two-sided 95% t quantile, 11 degrees of freedom


def claim(diffs, alpha) -> dict:
    """Spec section 7: holds at mean >= 0.02 (bar included) and one-sided p < alpha. `drop_p` is
    the p of the reverse direction; `ci` the paired 95% t interval, reported only."""
    m, p = st.mean(diffs), one_sided_p(diffs)
    half = T_975_11 * st.stdev(diffs) / len(diffs) ** 0.5
    return {"holds": m >= cells.CLAIM_MIN - EPS and p < alpha, "mean": m, "p": p,
            "drop_p": one_sided_p([-x for x in diffs]), "ci": (m - half, m + half),
            "ahead": sum(x > 0 for x in diffs)}


def verdict(void_gate, t_ok, w_ok, m, p, drop_p, alpha=0.025) -> str:
    """Spec section 7's rows, top to bottom; the first match wins."""
    if void_gate:
        return f"VOID ({void_gate})"
    if not t_ok:
        return "UNRESOLVED (ARM UNTRAINED)"
    if not w_ok:
        return "UNRESOLVED (REFERENCE TOO WEAK)"
    if m >= cells.CLAIM_MIN - EPS and p < alpha:
        return "THREE-MOVE TARGETS PAY AT FULL BATCH"
    if p < alpha:
        return "THREE-MOVE TARGETS PAY, BY LESS THAN 0.02"
    if m <= -cells.CLAIM_MIN + EPS and drop_p < alpha:
        return "THREE-MOVE TARGETS LOSE"
    if drop_p < alpha:
        return "THREE-MOVE TARGETS LOSE, BY LESS THAN 0.02"
    return "NO RESOLVED DIFFERENCE"


def expect(rec, name, **want) -> dict:
    for k, v in want.items():
        if rec.get(k) != v:
            raise SystemExit(f"{name}: {k} is {rec.get(k)!r}, expected {v!r}")
    return rec


def on_the_gpu(recs) -> None:
    """Spec section 6: one commit, one torch, the desktop's GPU, deterministic, on every record."""
    for k in ("git_commit", "torch_version"):
        got = {r[k] for r in recs}
        if len(got) != 1:
            raise SystemExit(f"records mix {k}: {sorted(got)}")
    for r in recs:
        if r["device"] != cells.DEVICE or (cells.DEVICE != "cpu"
                                           and cells.GPU_NAME not in r["device_name"]):
            raise SystemExit(f"a record ran on {r['device']} ({r['device_name']})")
        if r["deterministic"] is not True:
            raise SystemExit("a record ran without the deterministic settings")


def gate_c() -> list[str]:
    bad = []
    for s in cells.SEEDS:
        r, src = read(cells.gatec_name(s)), cells.start_dir(s)
        want = inputs.ckpt_hashes(src)
        if r["pass"] is not True:
            bad.append(f"seed {s} failed")
        elif any(r["hash"][k] != want[k] for k in ("judge", "jt", "opt", "walk")):
            bad.append(f"seed {s}: the handover differs from the VPS's start files")
    return bad


def gate_x() -> tuple[list[str], list[dict]]:
    """Every leg matched, unbroken from the shared handover to the judge that was searched."""
    bad, recs = [], []
    for arm in cells.ARMS:
        for s in cells.SEEDS:
            at = read(cells.gatec_name(s))["hash"]
            for a, b in cells.legs():
                name = cells.twin_name(arm, s, b)
                r = expect(read(name), name, arm=arm, seed=s, start=a, end=b, batch=cells.BATCH,
                           target_depth=cells.TARGET_DEPTH[arm])
                recs.append(r)
                ups = [c["update"] for c in r["checks"]]
                if r["equal"] is not True or ups != cells.checkpoints(a, b):
                    bad.append(f"{arm} s{s} leg to {b} did not match")
                if r["start_hash"] != at or r["checks"][-1]["hash"] != r["hash"]:
                    bad.append(f"{arm} s{s} leg to {b} breaks the chain of hashes")
                at = r["hash"]
            if read(cells.train_name(arm, s))["hash"] != at:
                bad.append(f"{arm} s{s}: the training record is of another judge")
    return bad, recs


def _rate(recs, n=None) -> dict:
    """Solved share per seed, over the first n cubes when given."""
    return {s: sum(t is not None for t in r["per_state_steps"][:n]) / len(r["per_state_steps"][:n])
            for s, r in recs.items()}


def _diffs(a, b) -> list:
    return [a[s] - b[s] for s in cells.SEEDS]


def d40k(kind) -> dict:
    """EXP-088's D40k records under EXP-088's own checks, as solved share per seed."""
    out = {}
    for s in cells.SEEDS:
        r = (agg88.read_set(Path(cells.E88_OUT), "D40k", "rand", s) if kind == "rand"
             else agg88.read_fixed(Path(cells.E88_OUT), "D40k", int(kind[1:]), s))
        out[s] = r["success_rate"]
    return out


def d32k(kind) -> dict:
    e87 = Path(cells.E87_OUT)
    return {s: (agg87.read_random(e87, "D32k", s) if kind == "rand"
                else agg87.read_fixed(e87, int(kind[1:]), s))["success_rate"]
            for s in cells.SEEDS}


LABEL = {"rand": "random cubes", "d11": "depth 11", "d9": "depth 9"}


def run_all() -> dict:
    latch = Path(cells.OUT) / cells.LATCH
    if latch.exists():
        # The chain stopped on it, so later records may not exist; nothing from the run is read.
        vd = verdict("DESKTOP MISMATCH", True, True, 0.0, 1.0, 1.0)
        return {"verdict": vd, "lines": [latch.read_text().strip(), f"VERDICT: {vd}"],
                "claims": {}, "reported": []}
    bad_m = gates.gate_m_bad(json.loads(cells.GATE_M.read_text())
                             if cells.GATE_M.exists() else None)
    singles = {n: read(n) for n in (cells.GATE_B, cells.GATE_E, cells.GATE_D, cells.PREFLIGHT)}
    early = [f"Gate M {bad_m}"] if bad_m else []
    early += [n for n in (cells.GATE_B, cells.GATE_E, cells.GATE_D) if singles[n]["pass"] is not True]
    if len(singles[cells.GATE_B]["runs"]) != cells.BFS_RUNS:
        early.append("Gate B builds")
    if early:
        raise SystemExit(f"a gate before the run did not pass; nothing may be read: {early}")
    inputs.check([p for p in _vps_inputs()])
    tr = {a: {s: expect(read(cells.train_name(a, s)), cells.train_name(a, s), arm=a, seed=s,
                        n_updates=cells.END, batch=cells.BATCH, draws=cells.DRAWS,
                        target_depth=cells.TARGET_DEPTH[a], sync_every=cells.SYNC_EVERY,
                        max_len_schedule=cells.SCHEDULE_LABEL) for s in cells.SEEDS}
          for a in cells.ARMS}
    cell = {}
    for judge, kind, s, name in search.jobs():
        r = expect(read(name), name, judge=judge, kind=kind, seed=s, mode="C", k=4, k_goal=4,
                   no_revisit=True, limit=None, judge_updates=cells.END,
                   n=cells.N_RANDOM if kind == "rand" else 200,
                   judge_sha256=tr[judge[:3]][s]["judge_sha256"])
        if not name.startswith("exp092_H_"):
            cell.setdefault((judge[:3], kind), {})[s] = r
    x_bad, x_recs = gate_x()
    c_bad = gate_c()
    v_recs = [read(verify.gatev_name(s)) for s in cells.SEEDS]
    v_bad = [f"seed {r['seed']}: {r['bad'][:2]}" for r in v_recs if r["pass"] is not True]
    h_bad = verify.gate_h()
    on_the_gpu(list(singles.values()) + [read(cells.gatec_name(s)) for s in cells.SEEDS] + x_recs
               + [r for a in tr.values() for r in a.values()]
               + [read(name) for *_, name in search.jobs()])
    rate = {k: _rate(v) for k, v in cell.items()}
    res = {k: claim(_diffs(rate["D3g", k], rate["D2g", k]), al) for _, k, al in cells.CLAIMS}
    t_mean = {a: st.mean(overall(tr[a][s]) for s in cells.SEEDS) for a in cells.ARMS}
    t_ok = all(m > a80.GATE_T_THRESHOLD for m in t_mean.values())
    w = st.mean(_diffs(_rate(cell["D2g", "rand"], cells.N_FIRST), d40k("rand")))
    w_ok = w > cells.GATE_W_MIN
    voids = [("GATE C: START", c_bad), ("GATE X: TWIN TRAINING", x_bad),
             ("GATE V: TRAINING CUBES", v_bad), ("GATE H: SEARCHES", h_bad)]
    void = next((n for n, b in voids if b), None)
    c1 = res[cells.CLAIMS[0][1]]
    vd = verdict(void, t_ok, w_ok, c1["mean"], c1["p"], c1["drop_p"], cells.CLAIMS[0][2])
    lines = [f"{n}: {'PASS' if not b else 'FAIL ' + str(b[:3])}" for n, b in voids]
    lines.append("GATE T (trained): " + ("PASS " if t_ok else "FAIL ") + ", ".join(
        f"{a} {m:.4f}" for a, m in t_mean.items()) + f" vs {a80.GATE_T_THRESHOLD:.5f}")
    lines.append(f"GATE W (working reference): {'PASS' if w_ok else 'FAIL'} D2g - D40k on the "
                 f"shared {cells.N_FIRST} {w:+.4f} vs {cells.GATE_W_MIN}")
    if void:
        return {"verdict": vd, "lines": lines + [f"VERDICT: {vd}"], "claims": {}, "reported": []}
    for num, k, al in cells.CLAIMS:
        r = res[k]
        lines.append(f"CLAIM {num} D3g - D2g, {LABEL[k]}: {st.mean(rate['D3g', k].values()):.4f} vs "
                     f"{st.mean(rate['D2g', k].values()):.4f}, diff {r['mean']:+.4f}, ahead on "
                     f"{r['ahead']} of {len(list(cells.SEEDS))}, p {r['p']:.4f} (needs < {al}), "
                     f"drop p {r['drop_p']:.4f} -> {'HOLDS' if r['holds'] else 'does not hold'}")
    lines.append(f"VERDICT: {vd} (random cubes {c1['mean']:+.4f}, 95% interval "
                 f"{c1['ci'][0]:+.4f} to {c1['ci'][1]:+.4f})")
    return {"verdict": vd, "lines": lines, "claims": res,
            "reported": reported(tr, cell, rate, singles[cells.PREFLIGHT])}


def _vps_inputs() -> list:
    return [p for s in cells.SEEDS for p in
            (cells.bundle_path(s), cells.cubes_path(s), *inputs.start_files(s))]


def _pair(label, a, b) -> str:
    d = _diffs(a, b)
    return (f"  {label}: {st.mean(d):+.4f}, ahead on {sum(x > 0 for x in d)}, p "
            f"{one_sided_p(d):.4f}, drop p {one_sided_p([-x for x in d]):.4f}")


def reported(tr, cell, rate, pre) -> list[str]:
    out = ["REPORTED (never confirmations):"]
    for _, k, _al in cells.CLAIMS:
        mine = {a: _rate(cell[a, k], cells.N_FIRST) if k == "rand" else rate[a, k]
                for a in cells.ARMS}
        where = LABEL[k] + (f" (first {cells.N_FIRST})" if k == "rand" else "")
        out.append(_pair(f"{where} D2g - D40k (GPU against CPU training)", mine["D2g"], d40k(k)))
        ref = d32k(k)
        out += [_pair(f"{where} {a} - D32k", mine[a], ref) for a in cells.ARMS]
    for a in cells.ARMS:
        hit, n = {}, {}
        for r in cell[a, "rand"].values():
            for d, t in zip(r["distances"], r["per_state_steps"]):
                n[d] = n.get(d, 0) + 1
                hit[d] = hit.get(d, 0) + (t is not None)
        out.append(f"  {a} random by distance: " + "  ".join(
            f"{d}: {hit[d] / n[d]:.3f} ({n[d]})" for d in sorted(n)))
        out.append(f"  {a} margin by distance: " + "  ".join(
            f"{d}: {st.mean(agg87._band(tr[a][s], d) for s in cells.SEEDS):.4f}"
            for d in range(7, 12)))
        loss = [tr[a][s]["loss_last"] for s in cells.SEEDS if tr[a][s]["loss_last"] is not None]
        out.append(f"  {a} loss {st.mean(loss or [float('nan')]):.4f}, encoder drift "
                   f"{st.mean(tr[a][s]['encoder_drift'] for s in cells.SEEDS):.4f}, "
                   f"{st.mean(tr[a][s]['s_per_update'] for s in cells.SEEDS):.3f} s per update "
                   f"(one copy), restarted copies {sum(tr[a][s]['restarts'] for s in cells.SEEDS)}")
        for _, k, _al in cells.CLAIMS:
            rs = cell[a, k].values()
            out.append(f"  {a} {LABEL[k]}: optimality {st.mean(r['optimality'] for r in rs):.4f}, "
                       f"mean steps {st.mean(r['mean_steps'] for r in rs):.2f}, wall "
                       f"{min(r['wall_s'] for r in rs):.0f} to {max(r['wall_s'] for r in rs):.0f} s")
    out.append(f"  pre-flight projected {pre['projected_h']:.0f} h")
    return out


def main() -> None:
    argparse.ArgumentParser().parse_args()
    res = run_all()
    print("\n".join(res["lines"] + res["reported"]))


if __name__ == "__main__":
    main()
