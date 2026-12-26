"""Tests for EXP-092's search cells, gates, VPS checks, verdict, chain and watcher. Each docstring
names the defect it catches."""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path

import pytest
import torch

from neuromorphic.envs.cube import SOLVED, apply_move, inverse_action

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "092_three_move_full_batch"
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", EXP / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
agg = cells.load("exp092_aggregate", EXP / "aggregate.py")
run = cells.load("exp092_run", EXP / "run.py")
verify, gates, search, twin, inputs = agg.verify, agg.gates, agg.search, agg.twin, agg.inputs
proc = gates.proc


@pytest.fixture(autouse=True)
def out(tmp_path, monkeypatch):
    monkeypatch.setenv("EXP092_PAUSE_FILE", str(tmp_path / "pause_flag.txt"))
    monkeypatch.setattr(cells, "OUT", tmp_path / "out")
    monkeypatch.setattr(cells, "GATE_M", tmp_path / "gatem.json")
    monkeypatch.setattr(cells, "MANIFEST", tmp_path / "manifest.json")
    return tmp_path / "out"


def wj(name, rec):
    proc.write_json(cells.OUT / name, rec)


def _walk(length, rng):
    """(cube, moves that first solve it on move `length`)."""
    while True:
        s, back = SOLVED, []
        for _ in range(length):
            a = rng.randrange(6)
            s = apply_move(s, a)
            back.append(inverse_action(a))
            if s == SOLVED:
                break
        else:
            return s, "".join(map(str, reversed(back)))


def _fail(state, budget):
    """`budget` moves that never solve the cube."""
    for a in range(6):
        s = state
        for _ in range(4):
            s = apply_move(s, a)
            if s == SOLVED:
                break
        else:
            return str(a) * budget
    raise AssertionError


@pytest.fixture(scope="module")
def sets():
    rng = random.Random(0)
    out = {}
    for kind, n, length, depth in (("rand", 800, 14, 14), ("d11", 200, 11, 11), ("d9", 200, 9, 9)):
        got = [_walk(length, rng) for _ in range(n)]
        budget = 2 * depth + 3
        out[kind] = {"states": [s for s, _ in got], "win": [m for _, m in got],
                     "lose": [_fail(s, budget) for s, _ in got], "budget": budget,
                     "dist": [depth if kind != "rand" else 14] * n}
    return out


STAMP = {"device": "cuda", "device_name": "AMD Radeon RX 9070 XT", "torch_version": "t",
         "deterministic": True, "git_commit": "c1"}


def cell_rec(sets, judge, kind, seed, won, sha):
    d = sets[kind]
    n = len(d["states"])
    ok = [i in won for i in range(n)]
    moves = [d["win"][i] if ok[i] else d["lose"][i] for i in range(n)]
    steps = [len(m) if o else None for m, o in zip(moves, ok)]
    return {"judge": judge, "kind": kind, "seed": seed, "mode": "C", "k": 4, "k_goal": 4,
            "no_revisit": True, "limit": None, "judge_updates": 40000, "n": n,
            "judge_sha256": sha, "solved": sum(ok), "success_rate": sum(ok) / n, "moves": moves,
            "per_state_steps": steps, "budget": d["budget"], "distances": d["dist"],
            "set_sha256": inputs.json_sha([list(s) for s in d["states"]]), "optimality": 0.9,
            "mean_steps": 12.0, "wall_s": 10.0, **STAMP}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("built"), {}


@pytest.fixture
def built(out, sets, cache):
    """`_build` once per distinct run, then a copy (the manifest's keys are relative)."""
    root, seen = cache
    build = _builder(sets)

    def get(gain=None, **kw):
        key = repr(({k: [f(s) for s in cells.SEEDS] for k, f in (gain or {}).items()}, kw))
        if key not in seen:
            build(gain, **kw)
            seen[key] = root / str(len(seen))
            shutil.copytree(out.parent, seen[key])
        else:
            shutil.copytree(seen[key], out.parent, dirs_exist_ok=True)
    return get


def _builder(sets):
    """Every record of a clean run. D2g solves what EXP-088's D40k did on the shared 200; D3g
    solves `gain` more cubes per kind (a function of the seed)."""
    def build(gain=None, ref_drop=0, margin=0.4):
        gain = gain or {}
        d40 = {k: agg.d40k(k) for k in ("rand", "d11", "d9")}
        listed = {}
        for s in cells.SEEDS:
            sd = cells.start_dir(s)
            sd.mkdir(parents=True)
            for n in ("judge", "jt", "opt"):
                torch.save({n: torch.full((3,), float(s))}, sd / f"{n}.pt")
            (sd / "state.json").write_text(json.dumps({
                "update": 32000, "random_state": [3, [s], None], "generator_state": [s]}))
            start = {**inputs.ckpt_hashes(sd), "generator": "g"}
            proc.write_json(cells.bundle_path(s), {
                "seed": s, "exclude": [], "probe": [], "leaf_distance": [], "heldout": {
                    d[1:]: [inputs.enc(x) for x in sets[d]["states"]] for d in ("d9", "d11")}})
            proc.write_json(cells.cubes_path(s), {
                "seed": s, "states": [inputs.enc(x) for x in sets["rand"]["states"]],
                "distances": sets["rand"]["dist"]})
            wj(cells.gatec_name(s), {"seed": s, "pass": True, "hash": start, **STAMP})
            wj(verify.gatev_name(s), {"seed": s, "pass": True, "bad": []})
            for arm in cells.ARMS:
                at = start
                for a, b in cells.legs():
                    end = {k: f"{arm}{s}{b}{k}" for k in start}
                    wj(cells.twin_name(arm, s, b), {
                        "arm": arm, "seed": s, "start": a, "end": b, "equal": True, "bad": [],
                        "batch": 222, "target_depth": cells.TARGET_DEPTH[arm], "start_hash": at,
                        "hash": end, "checks": [{"update": u, "hash": end, "batches": "x"}
                                                for u in cells.checkpoints(a, b)], **STAMP})
                    at = end
                sha = f"sha{arm}{s}"
                by = {str(d): {"hit": 0.5, "chance": 0.1, "n": 5} for d in range(7, 12)}
                wj(cells.train_name(arm, s), {
                    "arm": arm, "seed": s, "n_updates": 40000, "batch": 222, "draws": 1,
                    "target_depth": cells.TARGET_DEPTH[arm], "sync_every": 100,
                    "max_len_schedule": cells.SCHEDULE_LABEL, "hash": at, "judge_sha256": sha,
                    "gate_l": {"margin": margin, "by_distance": by}, "encoder_drift": 1.0,
                    "loss_last": 0.1, "s_per_update": 0.4, "restarts": 0, **STAMP})
                for kind in ("rand", "d11", "d9"):
                    base = round(d40[kind][s] * 200) - (ref_drop if kind == "rand" else 0)
                    won = set(range(base))
                    more = 0
                    if kind == "rand":
                        won |= set(range(200, 500))
                    if arm == "D3g":
                        more = gain.get(kind, lambda s: 0)(s)
                    pool = list(range(500, 800)) if kind == "rand" else list(range(base, 200))
                    won |= set(pool[:more]) if more >= 0 else set()
                    if more < 0:
                        won -= set(sorted(won)[more:])
                    r = cell_rec(sets, cells.ARM_JUDGE[arm], kind, s, won, sha)
                    wj(cells.search_name(cells.ARM_JUDGE[arm], kind, s), r)
                    if kind == "rand" and s in cells.repeat_picks(arm):
                        wj(cells.repeat_name(cells.ARM_JUDGE[arm], s), {**r, "wall_s": 11.0})
        for p in agg._vps_inputs():
            listed[inputs.rel(p)] = inputs.file_sha(p)
        proc.write_json(cells.MANIFEST, {"sha256": listed})
        proc.write_json(cells.GATE_M, GOOD_M)
        wj(cells.GATE_B, {"pass": True, "runs": [{"ok": True}] * 10, **STAMP})
        for n in (cells.GATE_E, cells.GATE_D):
            wj(n, {"pass": True, **STAMP})
        wj(cells.PREFLIGHT, {"launch_ok": True, "projected_h": 60.0, **STAMP})
    return build


GOOD_M = {"pass": True, "errors": 0, "passes": 4, "pair": "A2+B2", "speed": 2133,
          "sticks": ["DIMM_A2 1", "DIMM_B2 2"]}


def edit(name, fn):
    r = json.loads((cells.OUT / name).read_text())
    fn(r)
    wj(name, r)


# ------------------------------------------------------------------ The verdict


@pytest.mark.parametrize("void,t,w,m,p,drop,want", [
    ("GATE X", False, False, 0.05, 0.001, 0.99, "VOID (GATE X)"),
    (None, False, False, 0.05, 0.001, 0.99, "UNRESOLVED (ARM UNTRAINED)"),
    (None, True, False, 0.05, 0.001, 0.99, "UNRESOLVED (REFERENCE TOO WEAK)"),
    (None, True, True, 0.02, 0.0249, 0.99, "THREE-MOVE TARGETS PAY AT FULL BATCH"),
    (None, True, True, 0.0199, 0.001, 0.99, "THREE-MOVE TARGETS PAY, BY LESS THAN 0.02"),
    (None, True, True, -0.02, 0.99, 0.001, "THREE-MOVE TARGETS LOSE"),
    (None, True, True, -0.019, 0.99, 0.001, "THREE-MOVE TARGETS LOSE, BY LESS THAN 0.02"),
    (None, True, True, 0.05, 0.025, 0.99, "NO RESOLVED DIFFERENCE"),
    (None, True, True, 0.0, 0.5, 0.5, "NO RESOLVED DIFFERENCE"),
])
def test_verdict_has_every_row_of_spec_section_7(void, t, w, m, p, drop, want):
    assert agg.verdict(void, t, w, m, p, drop) == want


def test_a_claim_needs_the_mean_and_its_own_alpha():
    """Claims 2 and 3 share one 0.025: read at 0.025 each, they would hold too easily."""
    diffs = [0.03 + 0.001 * i for i in range(12)]
    diffs[0] = diffs[1] = -0.01
    c = agg.claim(diffs, 0.025)
    assert 0.0002 < c["p"] < 0.0125 and c["holds"]
    assert not agg.claim(diffs, c["p"])["holds"]
    assert not agg.claim([0.0199] * 12, 0.025)["holds"]
    assert agg.claim([0.02 + 1e-3 * (-1) ** i for i in range(12)], 0.025)["holds"]


def test_the_interval_is_the_paired_t_interval():
    d = [0.0, 0.02] * 6
    c = agg.claim(d, 0.025)
    half = 2.200985 * 0.010444659 / 12 ** 0.5
    assert c["ci"] == pytest.approx((0.01 - half, 0.01 + half), abs=1e-7)


def test_a_clean_run_with_a_gain_pays(built):
    built({"rand": lambda s: 24 + 8 * (s % 3)})
    r = agg.run_all()
    assert r["verdict"] == "THREE-MOVE TARGETS PAY AT FULL BATCH"
    assert r["claims"]["rand"]["mean"] == pytest.approx(0.04)
    assert not r["claims"]["d11"]["holds"] and not r["claims"]["d9"]["holds"]
    text = "\n".join(r["lines"] + r["reported"])
    assert "95% interval" in r["lines"][-1] and text.count("PASS") == 6 and "nan" not in text


def test_random_cubes_alone_decide(built):
    built({"d11": lambda s: 10, "d9": lambda s: 8})
    r = agg.run_all()
    assert r["claims"]["d11"]["holds"] and r["claims"]["d9"]["holds"]
    assert r["verdict"] == "NO RESOLVED DIFFERENCE"


def test_a_loss_is_a_loss(built):
    built({"rand": lambda s: -40})
    assert agg.run_all()["verdict"] == "THREE-MOVE TARGETS LOSE"


@pytest.mark.parametrize("kw,want", [({"margin": 0.1}, "UNRESOLVED (ARM UNTRAINED)"),
                                     ({"ref_drop": 7}, "UNRESOLVED (REFERENCE TOO WEAK)"),
                                     ({"ref_drop": 5}, "THREE-MOVE TARGETS PAY AT FULL BATCH")])
def test_gates_t_and_w(built, kw, want):
    """W compares the shared first 200 only; over all 800 a weak reference would dilute."""
    built({"rand": lambda s: 40}, **kw)
    assert agg.run_all()["verdict"] == want


X = cells.twin_name("D3g", 4, 36000)
R = cells.search_name("D3g-40k", "rand", 4)


def _bad_move(r):
    i = next(i for i, t in enumerate(r["per_state_steps"]) if t is not None)
    m = r["moves"][i]
    r["moves"][i] = m[:3] + str((int(m[3]) + 2) % 6) + m[4:]


def _false_solve(r):
    i = next(i for i, t in enumerate(r["per_state_steps"]) if t is None)
    r["per_state_steps"][i] = 20
    r["moves"][i] = r["moves"][i][:20]
    r["solved"] += 1
    r["success_rate"] = r["solved"] / r["n"]


@pytest.mark.parametrize("name,fn,want", [
    (X, lambda r: r.update(equal=False), "GATE X"),
    (X, lambda r: r["start_hash"].update(jt="other"), "GATE X"),
    (X, lambda r: r["checks"].pop(1), "GATE X"),
    (cells.train_name("D2g", 3), lambda r: r["hash"].update(judge="other"), "GATE X"),
    (cells.gatec_name(5), lambda r: r["hash"].update(opt="other"), "GATE C"),
    (cells.gatec_name(5), lambda r: r.update({"pass": False}), "GATE C"),
    (verify.gatev_name(2), lambda r: r.update({"pass": False, "bad": ["x"]}), "GATE V"),
    (R, _bad_move, "GATE H"), (R, _false_solve, "GATE H"),
    (R, lambda r: r.update(set_sha256="other"), "GATE H"),
])
def test_each_voiding_gate_catches_its_defect(built, name, fn, want):
    """One wrong move, one false solve, one broken link in the chain of hashes: each must void a
    run that would otherwise read as a gain."""
    built({"rand": lambda s: 40})
    edit(name, fn)
    assert agg.run_all()["verdict"].startswith(f"VOID ({want}")


def test_a_repeat_that_differs_on_one_cube_voids(built, sets):
    """The two runs can agree on the count and differ on which cubes they solved."""
    built({"rand": lambda s: 40})
    s = cells.repeat_picks("D2g")[0]
    r = json.loads((cells.OUT / cells.repeat_name("D2g-40k", s)).read_text())
    won = {i for i, t in enumerate(r["per_state_steps"]) if t is not None}
    won = (won - {max(won)}) | {799}
    wj(cells.repeat_name("D2g-40k", s), cell_rec(sets, "D2g-40k", "rand", s, won, r["judge_sha256"]))
    v = agg.run_all()
    assert v["verdict"] == "VOID (GATE H: SEARCHES)"
    assert any("differs from the first run" in x for x in v["lines"])


def test_a_latched_mismatch_voids_without_reading_any_record(out):
    """The chain stops at the mismatch, so most records will not exist."""
    proc.mismatch("D3g s4 leg to 35000")
    assert agg.run_all()["verdict"] == "VOID (DESKTOP MISMATCH)"


@pytest.mark.parametrize("name,kw", [
    (X, {"git_commit": "c2"}), (R, {"device": "cpu"}), (R, {"torch_version": "u"}),
    (R, {"device_name": "NVIDIA GeForce GTX 1070"}), (X, {"deterministic": False}),
    (X, {"target_depth": 2}), (X, {"batch": 50}), (R, {"limit": 200}),
    (R, {"judge_sha256": "other"}), (cells.train_name("D3g", 1), {"target_depth": 2}),
    (cells.GATE_D, {"pass": False}), (cells.GATE_B, {"runs": [{"ok": True}] * 9}),
])
def test_a_record_from_the_wrong_run_is_refused(built, name, kw):
    built({"rand": lambda s: 40})
    edit(name, lambda r: r.update(kw))
    with pytest.raises(SystemExit):
        agg.run_all()


@pytest.mark.parametrize("kw", [{"errors": 1}, {"passes": 3}, {"pair": "all four"}, {"pass": False},
                                {"speed": 3600}, {"errors": None}, {"sticks": None},
                                {"sticks": ["DIMM_A2 1"]}])
def test_gate_m_refuses_anything_but_a_clean_pair(kw):
    assert gates.gate_m_bad(GOOD_M) == [] and gates.gate_m_bad(None)
    assert gates.gate_m_bad({**GOOD_M, **kw})
    with pytest.raises(proc.Stop) as e:
        gates.gate_m()
    assert e.value.code == proc.ASK


# ------------------------------------------------------------------ Gate V's own replay


def test_gate_v_replays_and_compares_both_arms(tmp_path, monkeypatch):
    """A check that reads the list shipped to the desktop would agree with a wrong list."""
    for k, v in {"START": 4, "END": 10, "LEG": 3, "BATCH": 3, "PROBE_EVERY": 2}.items():
        monkeypatch.setattr(cells, k, v)
    monkeypatch.setattr(cells, "max_len_schedule", lambda: (lambda u: 5))
    monkeypatch.setattr(cells, "E87_OUT", tmp_path / "e87")
    monkeypatch.setattr(cells, "E88_OUT", tmp_path / "e88")
    walks = verify.walks
    start = walks.rstate(random.Random(1))
    checks, end = walks.replay(start, set())
    for d, st, u in ((cells.c87.ckpt_dir(0, tmp_path / "e87"), start, 4),
                     (cells.c88.ckpt_dir(0, tmp_path / "e88"), end, 10)):
        d.mkdir(parents=True)
        (d / "state.json").write_text(json.dumps({"update": u, "random_state": st}))
    proc.write_json(cells.bundle_path(0), {"seed": 0, "exclude": [], "probe": [], "heldout": {},
                                           "leaf_distance": []})
    proc.write_json(cells.MANIFEST, {"sha256": {
        inputs.rel(cells.bundle_path(0)): inputs.file_sha(cells.bundle_path(0))}})
    for arm in cells.ARMS:
        for a, b in cells.legs():
            wj(cells.twin_name(arm, 0, b), {"checks": [
                {"update": u, "batches": checks[str(u)]["batches"],
                 "hash": {"walk": checks[str(u)]["walk"]}} for u in cells.checkpoints(a, b)]})
    assert verify.gate_v(0) == {"seed": 0, "pass": True, "bad": []}
    edit(cells.twin_name("D3g", 0, 7), lambda r: r["checks"][1].update(batches="6:0"))
    assert verify.gate_v(0)["bad"] == ["D3g update 7: cubes differ"]


# ------------------------------------------------------------------ Search cells and the gates


@pytest.fixture
def real_inputs(tmp_path, monkeypatch):
    """Seed 5's real 200 random cubes and tracked D40k judge, with a small extra tail."""
    monkeypatch.setattr(cells, "N_RANDOM", 203)
    rs = json.loads((cells.E87_OUT / "exp087_randset_s5.json").read_text())
    extra = [_walk(3, random.Random(i))[0] for i in range(3)]
    states = [tuple(s) for s in rs["states"]] + extra
    proc.write_json(cells.cubes_path(5), {"seed": 5, "states": [inputs.enc(s) for s in states],
                                          "distances": rs["distances"] + [3] * 3})
    files = inputs.policy_files(5) + [cells.cubes_path(5)] + inputs.judge_files("D40k", 5)
    proc.write_json(cells.MANIFEST, {"sha256": {inputs.rel(p): inputs.file_sha(p) for p in files}})


def test_a_cell_replays_and_matches_exp088s_own_code(real_inputs, monkeypatch):
    """The policy loader, the recorded moves or the first 200's streams drifted from the search
    behind EXP-088's records: compared with EXP-087's `run_random` on the same cubes."""
    r = search.run_cell("D40k", "rand", 5, "cpu", limit=2)
    states, dist, _ = search.cell_states("rand", 5)
    ref = json.loads((cells.E88_OUT / "exp088_J4V-D40k_rand_s5.json").read_text())
    assert len(states) == 203 and states[:2] == [tuple(s) for s in json.loads(
        (cells.E87_OUT / "exp087_randset_s5.json").read_text())["states"][:2]]
    monkeypatch.setattr(search, "cell_states", lambda k, s: (states[:2], dist[:2], 14))
    assert verify.replay_cell(r) == []
    # Same cubes, same positions, same judge: the first two outcomes are EXP-088's (laptop CPU).
    assert r["per_state_steps"] == ref["per_state_steps"][:2]


def test_a_cell_refuses_a_damaged_judge(real_inputs, monkeypatch):
    m = json.loads(cells.MANIFEST.read_text())
    key = inputs.rel(inputs.judge_files("D40k", 5)[0])
    m["sha256"][key] = "0" * 64
    proc.write_json(cells.MANIFEST, m)
    with pytest.raises(inputs.InputMismatch):
        search.run_cell("D40k", "rand", 5, "cpu", limit=1)


def test_an_arms_judge_must_be_the_one_its_training_record_names(tmp_path):
    p = inputs.judge_files("D3g-40k", 2)[0]
    p.parent.mkdir(parents=True)
    p.write_bytes(b"judge")
    wj(cells.train_name("D3g", 2), {"judge_sha256": inputs.file_sha(p)})
    search._judge_ok("D3g-40k", 2)
    p.write_bytes(b"judgf")
    with pytest.raises(inputs.InputMismatch):
        search._judge_ok("D3g-40k", 2)


def test_the_search_stage_has_78_cells_random_first():
    j = search.jobs()
    assert len(j) == 78 == len({name for *_, name in j})
    assert [k for _, k, _, _ in j] == ["rand"] * 30 + ["d11"] * 24 + ["d9"] * 24
    assert sum(name.startswith("exp092_H_") for *_, name in j) == 6


def test_the_search_stage_stops_on_a_differing_repeat(monkeypatch, sets):
    seed = cells.repeat_picks("D2g")[0]
    jobs = [("D2g-40k", "rand", seed, cells.search_name("D2g-40k", "rand", seed)),
            ("D2g-40k", "rand", seed, cells.repeat_name("D2g-40k", seed))]
    monkeypatch.setattr(search, "jobs", lambda: jobs)
    won = iter([{1, 2}, {1, 3}])

    def spawn(script, *argv):
        wj(argv[argv.index("--name") + 1], cell_rec(sets, "D2g-40k", "rand", seed, next(won), "x"))
        return 0
    monkeypatch.setattr(proc, "spawn", spawn)
    with pytest.raises(proc.Stop) as e:
        search.run("cuda")
    assert e.value.code == proc.MISMATCH and proc.latch_path().exists()


@pytest.mark.parametrize("bad_at,code,line,want", [
    (None, 0, "", 10), (3, 3221225477, "", 4), (6, 0, "BFS 3674160 other", 7)])
def test_gate_b_needs_ten_right_builds_and_stops_at_the_first_wrong(monkeypatch, bad_at, code,
                                                                    line, want):
    proc.write_json(cells.bfs_ref_path(), {"line": "BFS 3674160 ref"})
    proc.write_json(cells.MANIFEST, {"sha256": {
        inputs.rel(cells.bfs_ref_path()): inputs.file_sha(cells.bfs_ref_path())}})
    n = [0]

    def once():
        n[0] += 1
        return (code, line) if n[0] - 1 == bad_at else (0, "BFS 3674160 ref")
    monkeypatch.setattr(gates, "bfs_once", once)
    if bad_at is None:
        gates.gate_b("cpu")
    else:
        for _ in range(2):  # a failed gate is never re-run into a pass
            with pytest.raises(proc.Stop) as e:
                gates.gate_b("cpu")
            assert e.value.code == proc.GATE
    assert n[0] == want == len(json.loads((cells.OUT / cells.GATE_B).read_text())["runs"])


def test_the_table_hash_sees_one_wrong_distance():
    bfs = cells.load("exp092_bfs", EXP / "bfs.py")
    from neuromorphic.envs.cube_distance import ExactBFSDistance
    t = ExactBFSDistance(max_depth=3)._table
    a = bfs.table_sha(t)
    assert a == bfs.table_sha(ExactBFSDistance(max_depth=3)._table)
    k = list(t)[40]
    t[k] += 1
    assert bfs.table_sha(t) != a


@pytest.mark.parametrize("off,ok", [(0, True), (2, True), (-2, True), (3, False), (-3, False)])
def test_gate_e_allows_two_solves_either_way(monkeypatch, off, ok):
    last = cells.gate_e_picks()[-1]
    monkeypatch.setattr(search, "spawn_cell", lambda j, k, s, d, n: {
        "solved": gates.published(j, k, s) + (off if (j, k, s) == last else 0)})
    if ok:
        gates.gate_e("cpu")
    else:
        with pytest.raises(proc.Stop) as e:
            gates.gate_e("cpu")
        assert e.value.code == proc.ASK


def _gate_d(monkeypatch, train_differs=False, search_differs=False, sets=None):
    wj(cells.gatec_name(0), {"hash": {"judge": "h"}})
    calls = []

    def copy(arm, seed, folder, hash_file, work, start, end, device):
        calls.append((arm, start, end, json.loads(Path(hash_file).read_text())["hash"]))
        mark = "x" if train_differs and arm == "D3g" and "D3g_b" in str(work) and end == 33250 else ""
        checks = [{"update": u, "hash": {"judge": f"{arm}{u}" + mark}, "batches": "b"}
                  for u in cells.checkpoints(start, end)]
        proc.write_json(Path(work) / "log.json", {"done": True, "start_hash": "s", "wall_s": 5.0,
                                                  "checks": checks})
    monkeypatch.setattr(twin, "start_copy", copy)
    monkeypatch.setattr(search, "spawn_cell", lambda j, k, s, d, name: cell_rec(
        sets, j, k, s, {1, 2 + (search_differs and name.endswith("_b.json"))}, "x"))
    return calls


def test_gate_d_trains_1250_updates_across_a_leg_boundary_twice(monkeypatch, sets):
    calls = _gate_d(monkeypatch, sets=sets)
    gates.gate_d("cpu")
    assert [c[:3] for c in calls] == [(a, *leg) for a in cells.ARMS for _ in "ab"
                                      for leg in ((32000, 33000), (33000, 33250))]
    assert calls[1][3] == {"judge": "D2g33000"}  # leg 2 starts from its own leg 1
    assert json.loads((cells.OUT / cells.GATE_D).read_text())["pass"] is True


@pytest.mark.parametrize("kw", [{"train_differs": True}, {"search_differs": True}])
def test_gate_d_fails_when_the_gpu_does_not_repeat(monkeypatch, sets, kw):
    _gate_d(monkeypatch, sets=sets, **kw)
    with pytest.raises(proc.Stop) as e:
        gates.gate_d("cpu")
    assert e.value.code == proc.GATE


def test_the_projection_counts_both_copies_every_cell_and_the_repeats():
    """At 0.25 and 0.5 s per update, a 30-minute random cell and 10 s of start-up per process."""
    h = gates.project({"D2g": 0.25, "D3g": 0.5}, 1800.0, 10.0)
    train = 2 * 12 * 8000 * 0.75 + 2 * 12 * 2 * 8 * 10
    cells_s = 30 * 1800 + 24 * 1800 * 0.25 * (21 + 25) / 31
    assert h == pytest.approx((train + cells_s) / 3600)


@pytest.mark.parametrize("wall,approved,ok", [(20.0, False, True), (400.0, False, False),
                                              (400.0, True, True)])
def test_the_preflight_stops_above_four_days_unless_michael_approved(monkeypatch, wall, approved,
                                                                     ok):
    wj(cells.GATE_D, {"search_wall_s": 1800.0})
    if approved:
        (cells.OUT / "exp092_preflight_approved.txt").write_text("ok")

    def copy(arm, seed, folder, hash_file, work, start, end, device):
        assert end - start == 100
        proc.write_json(Path(work) / "log.json", {"wall_s": wall})
    monkeypatch.setattr(twin, "start_copy", copy)
    if ok:
        gates.preflight("cpu")
    else:
        with pytest.raises(proc.Stop) as e:
            gates.preflight("cpu")
        assert e.value.code == proc.ASK


def test_a_stage_refuses_records_from_another_commit():
    wj("exp092_gatec_s3.json", {"git_commit": "0" * 40})
    with pytest.raises(proc.Stop) as e:
        run.run("gatem", "cpu")
    assert e.value.code == proc.ASK and "another commit" in str(e.value)


def test_a_latch_stops_every_stage_before_it_runs():
    proc.mismatch("x")
    for stage in run.STAGES:
        with pytest.raises(proc.Stop) as e:
            run.run(stage, "cpu")
        assert e.value.code == proc.MISMATCH, stage


def test_a_cell_searches_with_exp088s_settings(real_inputs, monkeypatch):
    """Two cubes can come out alike with revisits allowed, so the settings are pinned directly."""
    class Seen(Exception):
        pass
    got = {}

    def ev(agent, head, states, **k):
        got.update(k, n=len(states))
        raise Seen
    monkeypatch.setattr(search, "evaluate_lookahead", ev)
    with pytest.raises(Seen):
        search.run_cell("D40k", "rand", 5, "cpu")
    assert (got["mode"], got["k"], got["k_goal"], got["no_revisit"], got["depth"], got["n"]) == (
        "C", 4, 4, True, 14, 203)
    assert got["rng_seed"] == got["imag_seed"] == got["generator"].initial_seed()


def test_a_claimed_length_must_be_where_the_moves_first_solve(sets, monkeypatch):
    """Solved at 14, with 4 turns that undo themselves after it, and claimed as 18."""
    d = sets["rand"]
    monkeypatch.setattr(search, "cell_states", lambda k, s: (d["states"][:1], [14], 14))
    r = {"kind": "rand", "seed": 0, "n": 1, "budget": 31, "moves": [d["win"][0] + "0000"],
         "per_state_steps": [18], "solved": 1, "success_rate": 1.0,
         "set_sha256": inputs.json_sha([list(d["states"][0])])}
    assert verify.replay_cell(r) == ["cube 0: claims 18, the moves give 14"]
    r.update(moves=[d["win"][0]], per_state_steps=[14])
    assert verify.replay_cell(r) == []


def _fake_gpu(monkeypatch):
    monkeypatch.setattr(proc, "setup_device", lambda n: torch.device(n))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "AMD Radeon RX 9070 XT")
    for k, v in proc.GPU_ENV.items():
        monkeypatch.setenv(k, v)


def test_records_the_main_process_stamps_pass_the_aggregators_check(monkeypatch):
    """The gate records are stamped by run.py's own process. Without the deterministic settings
    there, every healthy GPU run ended with no verdict."""
    _fake_gpu(monkeypatch)
    monkeypatch.setitem(run.STAGES, "gateb",
                        lambda dev: wj(cells.GATE_B, {"pass": True, **proc.stamp(dev)}))
    was = torch.are_deterministic_algorithms_enabled()
    assert was is False
    try:
        run.run("gateb", "cuda")
    finally:
        torch.use_deterministic_algorithms(was)
    agg.on_the_gpu([json.loads((cells.OUT / cells.GATE_B).read_text())])


@pytest.mark.parametrize("kw", [{"deterministic": False}, {"device": "cuda"}])
def test_a_record_the_aggregator_would_refuse_stops_the_stage(monkeypatch, kw):
    monkeypatch.setitem(run.STAGES, "gateb",
                        lambda dev: wj(cells.GATE_B, {**proc.stamp(dev), **kw}))
    with pytest.raises(proc.Stop) as e:
        run.run("gateb", "cpu")
    assert e.value.code == proc.ASK


def test_run_py_itself_refuses_the_gpu_without_the_go_file(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(run, "run", lambda *a: ran.append(a))
    monkeypatch.setenv("EXP092_GO_FILE", str(tmp_path / "go"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--stage", "gateb"])
    with pytest.raises(proc.Stop):
        run.main()
    assert ran == []
    (tmp_path / "go").write_text("x")
    run.main()
    assert ran == [("gateb", "cuda")]


def test_a_repeat_left_uncompared_by_a_restart_is_still_compared(monkeypatch, sets):
    seed = cells.repeat_picks("D2g")[0]
    names = [cells.search_name("D2g-40k", "rand", seed), cells.repeat_name("D2g-40k", seed)]
    monkeypatch.setattr(search, "jobs", lambda: [("D2g-40k", "rand", seed, n) for n in names])
    for n, won in zip(names, ({1, 2}, {1, 3})):
        wj(n, cell_rec(sets, "D2g-40k", "rand", seed, won, "x"))
    with pytest.raises(proc.Stop) as e:
        search.run("cuda")
    assert e.value.code == proc.MISMATCH
