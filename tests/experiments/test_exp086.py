"""Tests for EXP-086 (two-move targets from X16k against EXP-085's arm O). Each docstring names
the defect it catches."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "086_two_step_targets"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load("exp086_train", EXP / "train.py")
gatec = train.gatec
cells = train.cells
c85 = cells.c85
rebase85 = gatec.rebase85
t75tests = _load("test_exp075_helpers", REPO / "tests" / "experiments" / "test_exp075.py")
vi = train.vi

SEED = 12
START, BATCH = 2, 4


def _probe():
    return [(apply_move(SOLVED, 0), 1), (apply_move(apply_move(SOLVED, 1), 3), 2)]


def fake_measure(judge, probe, distance, seed):
    """Stands in for Gate L (which needs the full BFS table): a number every weight moves."""
    return {"margin": sum(float(p.detach().double().sum()) for p in judge.parameters())}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake EXP-085 out dir holding X16k's start for SEED at update START and O's rebase record
    of it, a fake laptop EXP-075 root with the seed's encoder, and an empty EXP-086 out dir."""
    for mod, k, v in ((cells, "START", START), (c85, "START", START), (c85, "RAMP_END", 6)):
        monkeypatch.setattr(mod, k, v)
    monkeypatch.setattr(gatec, "sets", lambda seed: (set(), _probe(), None))
    monkeypatch.setattr(gatec, "measure", fake_measure)
    src = tmp_path / "laptop"
    t75tests._fake_encoder(src, "X", SEED)
    judge = gatec.c75.make_judge(SEED, "X", src)
    ck = gatec.c75.ckpt_dir("X", SEED, src)
    vi.train_judge(judge, gatec.t75.VI_ARM, n_updates=START, batch=BATCH, max_len=14,
                   n_actions=N_ACTIONS, exclude=set(), probe=_probe(), seed=SEED, sync_every=1,
                   probe_every=1, draws=1, ckpt_dir=ck, log=lambda m: None)
    e85 = tmp_path / "e85"
    start = c85.start_dir(SEED, e85)
    start.mkdir(parents=True)
    for f in ("judge.pt", "jt.pt", "opt.pt", "state.json"):
        shutil.copy(ck / f, start / f)
    (e85 / c85.rebase_name("O", SEED)).write_text(json.dumps(
        {"arm": "O", "seed": SEED, "source_sha256": {
            f: _sha(start / f) for f in ("judge.pt", "jt.pt", "opt.pt", "state.json")}}))
    return src, e85, tmp_path / "out"


def _gc(world):
    src, e85, out = world
    return gatec.gate_c(SEED, e85, out)


def test_constants_are_the_spec_values():
    """Catches a batch, target depth, leg or bar drifting from spec sections 3 to 10."""
    assert (cells.BATCH, cells.TARGET_DEPTH) == (222, 2)
    assert (cells.CONTROL_BATCH, cells.CONTROL_TARGET_DEPTH) == (1000, 1)
    assert cells.LEGS == (20000, 23751, 24000) and cells.RECORD_LEGS == (20000, 24000)
    assert (cells.START, cells.END, cells.SNAP_UPDATE) == (16000, 24000, 23751)
    assert (cells.SYNC_EVERY, cells.PROBE_EVERY, cells.DRAWS) == (100, 250, 1)
    assert cells.DEVICE == "cpu" and cells.H_SEED == 86 and cells.COST_GUARD == 1.5
    assert cells.DEPTHS == (9, 11) and tuple(cells.SEEDS) == tuple(range(12))
    sched = cells.max_len_schedule()
    assert [sched(u) for u in (16000, 18000, 20000, 23999)] == [14, 22, 30, 30]
    assert cells.BATCH * 27 <= cells.CONTROL_BATCH * 6
    assert cells.E85_OUT == REPO / "experiments" / "085_outward_walks" / "outputs"


def test_names_and_layout():
    """Catches EXP-086 writing into EXP-085's names or folders."""
    assert cells.record_name(24000, 3) == "exp086_D_u24000_s3.json"
    assert cells.search_name("O", 11, 3) == "exp086_J4V-O_d11_s3.json"
    assert cells.r_search_name(9, 3) == "exp086_R_J4V-O_d9_s3.json"
    assert cells.r_train_name(3) == "exp086_R_O_s3.json"
    assert cells.ckpt_dir(3, Path("o")) == Path("o") / "arm_D" / "judge_X_s3"


def test_gate_c_rebuilds_os_start_exactly(world):
    """Catches a D start that is not the one O began from: the tensor files must be EXP-085's
    start, the walk stream and probes carried over, and the encoding stream restarted by
    EXP-085's rebase formula (spec section 4)."""
    rec = _gc(world)
    _, e85, out = world
    start, d = c85.start_dir(SEED, e85), cells.ckpt_dir(SEED, out)
    for f in ("judge.pt", "jt.pt", "opt.pt"):
        assert (d / f).read_bytes() == (start / f).read_bytes()
    s0 = json.loads((start / "state.json").read_text())
    s1 = json.loads((d / "state.json").read_text())
    assert s1["update"] == START and s1["random_state"] == s0["random_state"]
    assert s1["probes"] == s0["probes"]
    want = torch.Generator().manual_seed(rebase85.rebase_seed(SEED)).get_state().tolist()
    assert s1["generator_state"] == want != s0["generator_state"]
    assert rec["pass"] is True and gatec.passed(SEED, out)
    assert rec["continued_from"] == {"experiment": "EXP-085 start", "update": START}


@pytest.mark.parametrize("which", ["start", "record"])
def test_gate_c_fails_when_the_start_is_not_what_o_started_from(world, which):
    """Catches a start that drifted from the one EXP-085's rebase record hashed."""
    _, e85, out = world
    if which == "start":
        p = c85.start_dir(SEED, e85) / "opt.pt"
        p.write_bytes(p.read_bytes() + b"\0")
    else:
        p = e85 / c85.rebase_name("O", SEED)
        r = json.loads(p.read_text())
        r["source_sha256"]["judge.pt"] = "0" * 64
        p.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="GATE C FAILED"):
        _gc(world)
    assert json.loads((out / cells.gatec_name(SEED)).read_text())["pass"] is False
    assert not gatec.passed(SEED, out)


def test_gate_c_fails_on_a_start_at_another_update(world, monkeypatch):
    monkeypatch.setattr(cells, "START", START + 1)
    with pytest.raises(SystemExit, match="GATE C FAILED"):
        _gc(world)


def test_gate_c_never_writes_exp085(world):
    """Catches the chain editing EXP-085's start or records in place."""
    before = _tree(world[1])
    _gc(world)
    assert _tree(world[1]) == before


def test_gate_c_keeps_a_started_arm(world):
    """Catches a relaunched chain resetting a seed that has trained past the start."""
    _gc(world)
    st = cells.ckpt_dir(SEED, world[2]) / "state.json"
    s = json.loads(st.read_text())
    s["update"] = START + 3
    st.write_text(json.dumps(s))
    before = st.read_bytes()
    assert _gc(world)["pass"] is True and st.read_bytes() == before


@pytest.fixture
def tworld(world, monkeypatch):
    """`world` with Gate C passed, legs shrunk to (3 recorded, 4 snapshot, 5 recorded)."""
    for k, v in (("LEGS", (3, 4, 5)), ("RECORD_LEGS", (3, 5)), ("SNAP_UPDATE", 4), ("END", 5)):
        monkeypatch.setattr(cells, k, v)
    _gc(world)
    return world


def _trun(tworld, **kw):
    src, _, out = tworld
    return train.run(SEED, "cpu", out, batch=BATCH, sync_every=1, probe_every=1, src_root=src,
                     **kw)


def test_legs_record_and_snapshot(tworld):
    """Catches a snapshot leg writing a record, a missing snapshot, or a record without the
    target depth and batch the aggregator checks."""
    recs = _trun(tworld)
    out = tworld[2]
    assert [r["n_updates"] for r in recs] == [3, 5]
    assert not (out / cells.record_name(4, SEED)).exists()
    snap = cells.snap_dir(SEED, out)
    assert json.loads((snap / "state.json").read_text())["update"] == 4
    r = recs[-1]
    assert r["arm"] == "D" and r["target_depth"] == 2 and r["batch"] == BATCH
    assert r["max_len_schedule"] == cells.SCHEDULE_LABEL and r["device"] == "cpu"
    assert r["continued_from"] == {"experiment": "EXP-085 start", "update": START}
    for k in ("s_per_update", "n_exclude", "n_probe", "encoder_drift", "gate_l", "git_commit",
              "loss_last", "resumed_from"):
        assert k in r, k


def test_a_rerun_skips_finished_legs(tworld):
    _trun(tworld)
    p = tworld[2] / cells.record_name(5, SEED)
    before = p.read_bytes()
    assert _trun(tworld) == [] and p.read_bytes() == before


def test_run_trains_with_the_cells_target_and_batch(tworld, monkeypatch):
    """REVIEW FOCUS 2. Catches a fresh or resumed D seed training with one-move targets or
    O's batch: run must pass the cells constants on every leg."""
    seen = []
    real = vi.train_judge
    monkeypatch.setattr(train.vi, "train_judge",
                        lambda *a, **k: (seen.append((k["target_depth"], k["batch"])),
                                         real(*a, **k))[1])
    monkeypatch.setattr(cells, "BATCH", BATCH)
    monkeypatch.setattr(cells, "LEGS", (3,))
    src, _, out = tworld
    train.run(SEED, "cpu", out, sync_every=1, probe_every=1, src_root=src)
    monkeypatch.setattr(cells, "LEGS", (3, 4, 5))
    train.run(SEED, "cpu", out, sync_every=1, probe_every=1, src_root=src)
    assert seen == [(2, BATCH)] * 3


def test_run_uses_o_schedule_at_the_absolute_update(tworld, monkeypatch):
    """Catches D's walks restarting the ramp from 14 on a resume."""
    seen = []
    real = vi.random_walk_states
    monkeypatch.setattr(train.vi, "random_walk_states",
                        lambda n, ml, *a, **k: (seen.append(ml), real(n, ml, *a, **k))[1])
    _trun(tworld)
    sched = c85.max_len_schedule("O")
    assert seen == [sched(u) for u in (2, 3, 4)] == [14, 18, 22]


def test_run_refuses_without_gate_c(world):
    with pytest.raises(SystemExit, match="no passing Gate C"):
        train.run(SEED, "cpu", world[2])


def test_pending_lists_seeds_without_a_final_record(tmp_path):
    (tmp_path / cells.record_name(cells.END, 0)).write_text("{}")
    assert train.pending(tmp_path) == list(range(1, 12))


def _driver(tmp_path, script, *argv):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, "-u", str(EXP / script), "--device", "cpu",
                           "--out-dir", str(tmp_path), *argv], env=env, capture_output=True,
                          text=True, timeout=240)


def test_train_workers_run_each_seed_in_a_spawned_process(tmp_path):
    """Windows starts pool workers by spawn; the pool is forced to spawn so the VPS runs the
    laptop's path. A folder with no Gate C makes every job refuse inside a worker."""
    r = _driver(tmp_path, "train.py", "--workers", "2")
    assert "12 seeds, 2 workers" in r.stdout
    assert r.returncode != 0 and "no passing Gate C" in r.stderr, r.stderr[-2000:]
    assert "Pickl" not in r.stderr


evaluate = _load("exp086_evaluate", EXP / "evaluate.py")
gater = _load("exp086_gater", EXP / "gater.py")
gateh = _load("exp086_gateh", EXP / "gateh.py")
preflight = _load("exp086_preflight", EXP / "preflight.py")
evaluate85 = _load("exp085_evaluate", REPO / "experiments" / "085_outward_walks" / "evaluate.py")


def _fake_search(mod, monkeypatch, seen):
    monkeypatch.setattr(mod.e75, "load_judge",
                        lambda arm, seed, root, required_updates, device: seen.update(
                            arm=arm, seed=seed, root=root, req=required_updates, dev=device) or "J")
    monkeypatch.setattr(mod.e75, "JudgeCritic", lambda j: ("critic", j))
    monkeypatch.setattr(mod.e75, "load_cell",
                        lambda d, s: ("agent", "head", ["s1", "s2", "s3"], 77))

    def fake_eval(agent, head, states, **k):
        seen.update(states=states, **k)
        return {"solved": 1, "n": len(states), "success_rate": 0.5, "first_fire_len": {"4": 1}}
    monkeypatch.setattr(mod, "evaluate_lookahead", fake_eval)


def test_search_cell_is_exp085s_j4v(tmp_path, monkeypatch):
    """Catches the cell drifting from EXP-085's J4V (mode, k, goal check, no-revisit, EXP-075's
    held-out states and streams), or D's judge loaded from the wrong folder or update."""
    seen = {}
    _fake_search(evaluate, monkeypatch, seen)
    ck = cells.ckpt_dir(3, tmp_path)
    ck.mkdir(parents=True)
    (ck / "state.json").write_text(json.dumps({"update": 24000}))
    rec = evaluate.run_cell("D", 11, 3, "cpu", tmp_path)
    assert seen["arm"] == "X" and seen["root"] == cells.arm_root(tmp_path)
    assert seen["req"] == 24000 and seen["dev"] == "cpu" and seen["states"] == ["s1", "s2", "s3"]
    assert (seen["depth"], seen["mode"], seen["k"], seen["k_goal"]) == (11, "C", 4, 4)
    assert seen["no_revisit"] is True and seen["rng_seed"] == seen["imag_seed"] == 77
    assert rec["arm"] == "J4V-D" and rec["judge"] == "D" and rec["judge_updates"] == 24000
    assert (tmp_path / cells.search_name("D", 11, 3)).exists()


def test_o_replay_record_has_exp085s_field_set(tmp_path, monkeypatch):
    """REVIEW FOCUS 3. Catches Gate R's O search replay writing a record EXP-085's never had (or
    lacking one it had): every field but wall time and commit must match, or Gate R voids."""
    seen = {}
    _fake_search(evaluate, monkeypatch, seen)
    _fake_search(evaluate85, monkeypatch, seen)
    root = c85.arm_root("O", tmp_path / "e85")
    ck = c85.ckpt_dir("O", 3, tmp_path / "e85")
    ck.mkdir(parents=True)
    (ck / "state.json").write_text(json.dumps({"update": 24000}))
    old = evaluate85.run_cell("O", 9, 3, "cpu", tmp_path / "e85")
    new = evaluate.run_cell("O", 9, 3, "cpu", tmp_path, root=root, name="r.json")
    assert seen["root"] == root
    assert set(old) == set(new) and gater.same(old, new)


def test_search_refuses_an_unregistered_depth_or_arm(tmp_path):
    with pytest.raises(SystemExit, match="registered depths"):
        evaluate.run_cell("D", 10, 3, "cpu", tmp_path)
    with pytest.raises(SystemExit, match="unknown arm"):
        evaluate.run_cell("C", 9, 3, "cpu", tmp_path)


def test_search_pending_runs_depth_11_first_and_skips_finished(tmp_path):
    (tmp_path / cells.search_name("D", 11, 0)).write_text("{}")
    got = evaluate.pending(tmp_path)
    assert got[0] == (11, 1) and len(got) == 23
    assert all(d == 11 for d, _ in got[:11]) and all(d == 9 for d, _ in got[11:])


def test_picks_are_fixed_and_distinct():
    """Catches picks that change between the run and the aggregator."""
    a = gateh.search_picks()
    assert a == gateh.search_picks() and len(set(a)) == 4
    assert sorted(d for d, _ in a) == [9, 9, 11, 11]
    t = gateh.train_picks()
    assert t == gateh.train_picks() and len(set(t)) == 2
    r = gater.search_picks()
    assert r == gater.search_picks() and sorted(d for d, _ in r) == [9, 11]
    assert len({s for _, s in r}) == 2
    rt = gater.train_picks()
    assert rt == gater.train_picks() and len(set(rt)) == 2


def test_same_compares_everything_but_wall_and_commit():
    r = {"solved": 5, "first_fire_len": {"4": 2}, "wall_s": 1.0, "git_commit": "a", "n": 200}
    assert gater.same(r, {**r, "wall_s": 9.0, "git_commit": "b"})
    assert not gater.same(r, {**r, "solved": 6})
    assert not gater.same(r, {**r, "first_fire_len": {"4": 3}})


class _J:
    def __init__(self, sd):
        self._sd = sd

    def state_dict(self):
        return self._sd


def _o_snapshots(e85):
    for s in gater.train_picks():
        snap = c85.snap_dir("O", s, e85)
        snap.mkdir(parents=True)
        for f in ("judge.pt", "jt.pt", "opt.pt", "state.json"):
            (snap / f).write_text("{}")
        torch.save({"w": torch.tensor([1.0])}, c85.ckpt_dir("O", s, e85) / "judge.pt")


def test_gate_r_train_replays_o_with_depth_1_batch_1000(tmp_path, monkeypatch):
    """Catches Gate R replaying O with D's target or batch, from the wrong snapshot, or in
    place (EXP-085's snapshot must be untouched)."""
    e85 = tmp_path / "e85"
    _o_snapshots(e85)
    before = _tree(e85)
    seen = []
    monkeypatch.setattr(gater.gatec, "sets", lambda seed: (set(), [], None))

    def fake(ck, seed, dev, n, **k):
        seen.append((seed, n, k["target_depth"], k["batch"]))
        assert Path(ck).parts[-1] == "replay" and (Path(ck) / "state.json").exists()
        (Path(ck) / "state.json").write_text("changed")
        return _J({"w": torch.tensor([1.0])}), {}
    monkeypatch.setattr(gater.train, "train_to", fake)
    gater.run_train("cpu", tmp_path / "out", e85_out=e85)
    assert seen == [(s, cells.END, 1, 1000) for s in gater.train_picks()]
    assert _tree(e85) == before


@pytest.mark.parametrize("v,want", [(1.0, True), (1.5, False)])
def test_gate_r_train_compares_tensor_by_tensor(tmp_path, monkeypatch, v, want):
    e85 = tmp_path / "e85"
    _o_snapshots(e85)
    monkeypatch.setattr(gater.gatec, "sets", lambda seed: (set(), [], None))
    monkeypatch.setattr(gater.train, "train_to",
                        lambda ck, seed, dev, n, **k: (_J({"w": torch.tensor([v])}), {}))
    gater.run_train("cpu", tmp_path / "out", e85_out=e85)
    for s in gater.train_picks():
        r = json.loads((tmp_path / "out" / cells.r_train_name(s)).read_text())
        assert r["equal"] is want and r["arm"] == "O" and r["seed"] == s


def test_gate_r_search_replays_os_tracked_cells_into_its_own_records(tmp_path, monkeypatch):
    e85 = tmp_path / "e85"
    e85.mkdir()
    for d, s in gater.search_picks():
        (e85 / c85.search_name("O", d, s)).write_text("{}")
    calls = []
    monkeypatch.setattr(gater.evaluate, "run_cell",
                        lambda arm, d, s, dev, out, root, name: calls.append(
                            (arm, d, s, root, name)) or {})
    gater.run_search("cpu", tmp_path / "out", e85_out=e85)
    assert calls == [("O", d, s, c85.arm_root("O", e85), cells.r_search_name(d, s))
                     for d, s in gater.search_picks()]


def test_gate_h_a_replays_d_into_its_own_records(tmp_path, monkeypatch):
    calls = []
    for d, s in gateh.search_picks():
        (tmp_path / cells.search_name("D", d, s)).write_text("{}")
    monkeypatch.setattr(gateh.evaluate, "run_cell",
                        lambda arm, d, s, dev, out, name: calls.append((arm, d, s, name)) or {})
    gateh.run_a("cpu", tmp_path)
    assert calls == [("D", d, s, cells.h_search_name(d, s)) for d, s in gateh.search_picks()]


def test_gate_h_b_is_unavailable_when_preflight_says_not_deterministic(tmp_path, monkeypatch):
    (tmp_path / cells.PREFLIGHT_NAME).write_text(json.dumps({"deterministic": False}))
    monkeypatch.setattr(gateh.train, "train_to", lambda *a, **k: pytest.fail("replayed"))
    gateh.run_b("cpu", tmp_path)
    for s in gateh.train_picks():
        r = json.loads((tmp_path / cells.h_train_name(s)).read_text())
        assert r["available"] is False and "equal" not in r


@pytest.mark.parametrize("v,want", [(1.0, True), (1.5, False)])
def test_gate_h_b_replays_d_with_depth_2_batch_222(tmp_path, monkeypatch, v, want):
    (tmp_path / cells.PREFLIGHT_NAME).write_text(json.dumps({"deterministic": True}))
    monkeypatch.setattr(gateh.gatec, "sets", lambda seed: (set(), [], None))
    for s in gateh.train_picks():
        snap = cells.snap_dir(s, tmp_path)
        snap.mkdir(parents=True)
        for f in ("judge.pt", "jt.pt", "opt.pt", "state.json"):
            (snap / f).write_text("{}")
        torch.save({"w": torch.tensor([1.0])}, cells.ckpt_dir(s, tmp_path) / "judge.pt")
    seen = []
    monkeypatch.setattr(gateh.train, "train_to",
                        lambda ck, seed, dev, n, **k: (seen.append((k["target_depth"], k["batch"])),
                                                       (_J({"w": torch.tensor([v])}), {}))[1])
    gateh.run_b("cpu", tmp_path)
    assert seen == [(2, 222)] * 2
    for s in gateh.train_picks():
        r = json.loads((tmp_path / cells.h_train_name(s)).read_text())
        assert r["available"] is True and r["equal"] is want


def _sd(v):
    return {"w": torch.tensor([1.0, v])}


@pytest.mark.parametrize("b,wd,wo,det,ok", [(2.0, 1.0, 1.0, True, True),
                                            (2.5, 1.0, 1.0, False, True),
                                            (2.0, 1.6, 1.0, True, False),
                                            (2.0, 1.5, 1.0, True, True)])
def test_preflight_reports_determinism_ratio_and_guard(world, b, wd, wo, det, ok):
    """Catches a determinism check that compares a run with itself, a cost guard on the wrong
    side of 1.5x, or a guard that times the wrong arm."""
    runs = iter([(_sd(2.0), wd * preflight.N_PREFLIGHT), (_sd(b), wd * preflight.N_PREFLIGHT),
                 (_sd(9.0), wo * preflight.N_PREFLIGHT)])
    whiches = []
    rec = preflight.run("cpu", world[2], seed=SEED, e85_out=world[1],
                        train_fn=lambda ck, seed, dev, which: (whiches.append(which),
                                                               next(runs))[1])
    assert whiches == ["D", "D", "O"]
    assert rec["deterministic"] is det and rec["launch_ok"] is ok
    assert rec["ratio"] == pytest.approx(wd / wo)
    assert rec["s_per_update_d"] == pytest.approx(wd) and rec["s_per_update_o"] == pytest.approx(wo)
    assert json.loads((world[2] / cells.PREFLIGHT_NAME).read_text())["launch_ok"] is ok


def test_preflight_trains_each_run_in_its_own_process(world, monkeypatch):
    """Gate H (b) compares two processes, so the pre-flight must too."""
    calls = []

    def fake_run(cmd, **k):
        if cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 0, "abc\n", "")
        calls.append(cmd)
        ck = Path(cmd[cmd.index("--ck") + 1])
        torch.save({"w": torch.tensor([1.0])}, ck / "judge.pt")
        (ck / preflight.WALL_NAME).write_text(json.dumps({"wall_s": 10.0}))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(preflight.subprocess, "run", fake_run)
    rec = preflight.run("cpu", world[2], seed=SEED, e85_out=world[1])
    assert [c[c.index("--which") + 1] for c in calls] == ["D", "D", "O"]
    assert len({c[c.index("--ck") + 1] for c in calls}) == 3
    assert all(c[c.index("--part") + 1] == "train-once" for c in calls)
    assert rec["deterministic"] is True and rec["processes"] == 2


def test_preflight_train_once_uses_each_arms_target_and_batch(world, monkeypatch, tmp_path):
    """Catches the cost guard timing O with D's target or batch, or D with O's."""
    monkeypatch.setattr(preflight.cells, "START", START)
    monkeypatch.setattr(preflight.gatec, "sets", lambda seed: (set(), _probe(), None))
    seen = []
    monkeypatch.setattr(preflight.train, "train_to",
                        lambda ck, seed, dev, n, **k: (seen.append((n, k["target_depth"],
                                                                    k["batch"])), (None,
                                                                    {"wall_s": 1.0}))[1])
    for w in ("D", "O"):
        ck = tmp_path / w
        ck.mkdir()
        preflight.train_once(ck, SEED, "cpu", w)
    n = START + preflight.N_PREFLIGHT
    assert seen == [(n, 2, 222), (n, 1, 1000)]


def test_search_workers_run_each_cell_in_a_spawned_process(tmp_path):
    r = _driver(tmp_path, "evaluate.py", "--workers", "2")
    assert "24 cells, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]
    assert str(tmp_path / "arm_D") in r.stderr, r.stderr[-2000:]


def test_both_pools_force_spawn():
    for f in ("train.py", "evaluate.py"):
        assert 'mp_context=multiprocessing.get_context("spawn")' in (EXP / f).read_text(), f


agg = _load("exp086_aggregate", EXP / "aggregate.py")
S12 = list(range(12))
OTHER = "cuda"


def _per(v):
    return list(v) if isinstance(v, (list, tuple)) else [v] * 12


def _gl(overall, far):
    bd = {str(d): {"hit": 0.6, "chance": 0.2, "n": 50} for d in (7, 8)}
    bd.update({str(d): {"hit": far, "chance": 0.0, "n": 50} for d in (9, 10, 11)})
    return {"margin": overall, "by_distance": bd, "hit": 0.5, "chance": 0.2, "n": 250}


def _w(path, obj):
    path.write_text(json.dumps(obj))


def _search_rec(arm, d, s, rate, commit="abc"):
    return {"arm": f"J4V-{arm}", "judge": arm, "depth": d, "seed": s, "judge_seed": s,
            "k": 4, "k_goal": 4, "mode": "C", "no_revisit": True, "judge_updates": 24000,
            "device": "cpu", "limit_states": None, "n": 200, "solved": round(rate * 200),
            "success_rate": rate, "optimality": 0.8, "mean_steps": 11.0,
            "goal_fired_frac": 0.5, "first_fire_len": {"4": 1}, "wall_s": 300.0,
            "git_commit": commit}


def _train_rec(arm, u, s, overall, far, commit, **extra):
    return {"arm": arm, "seed": s, "n_updates": u, "device": "cpu", "gate_l": _gl(overall, far),
            "git_commit": commit, "loss_last": 0.2, "encoder_drift": 1.0, "s_per_update": 0.1,
            "wall_s": 400.0, "n_probe": 550, **extra}


def _agg_world(tmp, *, d11=(0.20, 0.20), d9=(0.65, 0.65), far=(0.15, 0.15), overall=0.37,
               gate_c=True, r_train=True, r_same=True, h_a_same=True, h_b=("ok", True)):
    """D's records in out, EXP-085's O (and C search) records in e85, X16k's in e82.
    Pairs are (D, O)."""
    out, e85, e82 = tmp / "out", tmp / "e85", tmp / "e82"
    for p in (out, e85, e82):
        p.mkdir()
    for s in S12:
        _w(out / cells.gatec_name(s), {"pass": gate_c or s != 5, "git_commit": "abc"})
        _w(e82 / f"exp082_X16k_u16000_s{s}.json", {"gate_l": _gl(0.3689, 0.14)})
        for d in cells.DEPTHS:
            _w(e82 / f"exp082_J4V-X16k_d{d}_s{s}.json", {"success_rate": 0.2 if d == 11 else 0.6})
            _w(e85 / c85.search_name("C", d, s), _search_rec("C", d, s, 0.2, "518"))
        for u in cells.RECORD_LEGS:
            _w(out / cells.record_name(u, s),
               _train_rec("D", u, s, _per(overall)[s], _per(far[0])[s], "abc",
                          max_len_schedule=cells.SCHEDULE_LABEL, target_depth=2, batch=222))
            _w(e85 / c85.record_name("O", u, s),
               _train_rec("O", u, s, 0.37, _per(far[1])[s], "518",
                          max_len_schedule=c85.schedule_label("O")))
        for d, rates in ((11, d11), (9, d9)):
            _w(out / cells.search_name("D", d, s), _search_rec("D", d, s, _per(rates[0])[s]))
            _w(e85 / c85.search_name("O", d, s), _search_rec("O", d, s, _per(rates[1])[s], "518"))
    for d, s in gateh.search_picks():
        r = json.loads((out / cells.search_name("D", d, s)).read_text())
        if not h_a_same:
            r["solved"] += 1
        _w(out / cells.h_search_name(d, s), {**r, "wall_s": 1.0})
    status, equal = h_b
    for s in gateh.train_picks():
        _w(out / cells.h_train_name(s),
           {"arm": "D", "seed": s, "device": "cpu", "git_commit": "abc",
            "available": status == "ok", **({"equal": equal} if status == "ok" else {})})
    for s in gater.train_picks():
        _w(out / cells.r_train_name(s), {"arm": "O", "seed": s, "device": "cpu",
                                         "equal": r_train, "git_commit": "abc"})
    for d, s in gater.search_picks():
        r = json.loads((e85 / c85.search_name("O", d, s)).read_text())
        if not r_same:
            r["solved"] += 1
        _w(out / cells.r_search_name(d, s), {**r, "wall_s": 2.0, "git_commit": "abc"})
    _w(out / cells.PREFLIGHT_NAME, {"deterministic": status == "ok", "ratio": 0.9,
                                    "s_per_update_d": 1.8, "s_per_update_o": 2.0,
                                    "launch_ok": True, "device": "cpu", "git_commit": "abc"})
    return out, e85, e82


def _verdict(tmp, **kw):
    out, e85, e82 = _agg_world(tmp, **kw)
    return agg.run_all(out, e85_out=e85, e82_root=e82)


def test_verdict_has_a_line_for_every_row_of_spec_section_8():
    """Catches a missing row, rows out of the spec's order, or the unresolved band left in the
    prose (the gate-calibration rule's EXP-068 lesson)."""
    v = agg.verdict
    C, R, S = "CONFIRMED", "REFUTED", "CONFIRMED (SMALL)"
    assert v(False, True, True, True, C, 0.0, 0.1, C, False) == "VOID"
    assert v(True, False, True, True, C, 0.0, 0.1, C, False) == "VOID (CONTROL NOT REPRODUCED)"
    assert v(True, True, False, True, C, 0.0, 0.1, C, False) == "VOID (NOT REPRODUCIBLE)"
    assert v(True, True, True, False, C, 0.0, 0.1, C, False) == "UNRESOLVED (ARM UNTRAINED)"
    assert (v(True, True, True, True, C, 0.0, 0.1, R, True)
            == "TWO-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9")
    assert v(True, True, True, True, C, 0.0, 0.1, R, False) == "TWO-MOVE TARGETS PAY AT DEPTH 11"
    assert (v(True, True, True, True, R, 0.06, 0.035, C, True)
            == "UNRESOLVED (GAIN BELOW RESOLUTION)")
    assert v(True, True, True, True, R, 0.06, 0.01, C, True) == "TWO-MOVE TARGETS COST DEPTH 9"
    assert (v(True, True, True, True, S, 0.01, 0.02, C, False)
            == "ORDERING IMPROVES FAR OUT, SEARCH DOES NOT PAY")
    assert (v(True, True, True, True, R, 0.3, 0.01, S, False)
            == "TWO-MOVE TARGETS DO NOT MOVE DEPTH 11")


def test_bars_are_the_spec_values():
    assert agg.C1_MIN == 0.03 and agg.CLAIM_ALPHA == 0.025 and agg.GUARD_DROP == -0.05
    assert agg.GATE_T_THRESHOLD == 0.1356358024691358


def test_claim_1_is_d_minus_o_at_depth_11(tmp_path):
    """Catches Claim 1 read at depth 9, against EXP-085's C, or the arms the wrong way round."""
    assert _verdict(tmp_path, d11=(0.25, 0.20))["verdict"] == "TWO-MOVE TARGETS PAY AT DEPTH 11"


def test_claim_1_reversed_does_not_confirm(tmp_path):
    r = _verdict(tmp_path, d11=(0.20, 0.25))
    assert r["verdict"] == "TWO-MOVE TARGETS DO NOT MOVE DEPTH 11"


def test_a_gain_of_003_that_does_not_resolve_is_unresolved_not_do_not_move(tmp_path):
    """The band spec section 7 names must come out of the aggregator as its own verdict."""
    big = [0.20 + x for x in (0.30, -0.15) * 6]  # mean +0.075 over O, signs mixed
    r = _verdict(tmp_path, d11=(big, 0.20))
    assert r["verdict"] == "UNRESOLVED (GAIN BELOW RESOLUTION)", r["lines"]
    small = [0.20 + x for x in (0.30, -0.26) * 6]  # mean +0.02
    (tmp_path / "b").mkdir()
    r = _verdict(tmp_path / "b", d11=(small, 0.20))
    assert r["verdict"] == "TWO-MOVE TARGETS DO NOT MOVE DEPTH 11", r["lines"]


def test_the_guard_alone_gives_its_own_row(tmp_path):
    r = _verdict(tmp_path, d9=(0.57, 0.65))
    assert r["verdict"] == "TWO-MOVE TARGETS COST DEPTH 9"


def test_claim_2_is_d_minus_o_far_band(tmp_path):
    r = _verdict(tmp_path, far=(0.22, 0.15))
    assert r["verdict"] == "ORDERING IMPROVES FAR OUT, SEARCH DOES NOT PAY"


def test_untrained_d_is_unresolved(tmp_path):
    r = _verdict(tmp_path, d11=(0.25, 0.20), overall=0.05)
    assert r["verdict"] == "UNRESOLVED (ARM UNTRAINED)"


def test_a_failed_gate_c_is_void(tmp_path):
    assert _verdict(tmp_path, gate_c=False)["verdict"] == "VOID"


@pytest.mark.parametrize("kw", [{"r_train": False}, {"r_same": False}])
def test_a_gate_r_mismatch_voids_as_control_not_reproduced(tmp_path, kw):
    r = _verdict(tmp_path, d11=(0.25, 0.20), **kw)
    assert r["verdict"] == "VOID (CONTROL NOT REPRODUCED)"


@pytest.mark.parametrize("kw", [{"h_a_same": False}, {"h_b": ("ok", False)}])
def test_a_gate_h_mismatch_is_void_not_reproducible(tmp_path, kw):
    r = _verdict(tmp_path, d11=(0.25, 0.20), **kw)
    assert r["verdict"] == "VOID (NOT REPRODUCIBLE)"


def test_gate_h_b_unavailable_is_said_not_passed(tmp_path):
    r = _verdict(tmp_path, d11=(0.25, 0.20), h_b=("unavailable", None))
    assert r["verdict"] == "TWO-MOVE TARGETS PAY AT DEPTH 11"
    line = next(x for x in r["lines"] if x.startswith("GATE H"))
    assert "(b) unavailable" in line


@pytest.mark.parametrize("field,value", [("target_depth", 1), ("batch", 1000), ("device", OTHER),
                                         ("n_updates", 20000), ("arm", "O")])
def test_a_d_record_with_the_wrong_target_depth_or_batch_is_refused(tmp_path, field, value):
    out, e85, e82 = _agg_world(tmp_path)
    p = out / cells.record_name(24000, 4)
    r = json.loads(p.read_text())
    r[field] = value
    p.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match=field):
        agg.run_all(out, e85_out=e85, e82_root=e82)


def test_an_o_record_that_is_not_exp085s_arm_o_is_refused(tmp_path):
    out, e85, e82 = _agg_world(tmp_path)
    p = e85 / c85.record_name("O", 24000, 4)
    r = json.loads(p.read_text())
    r["max_len_schedule"] = "14"
    p.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="max_len_schedule"):
        agg.run_all(out, e85_out=e85, e82_root=e82)


def test_every_exp086_record_must_come_from_one_checkout(tmp_path):
    """Catches mixed EXP-086 checkouts; EXP-085's records keep their own commit."""
    _verdict(tmp_path)
    out, e85, e82 = tmp_path / "out", tmp_path / "e85", tmp_path / "e82"
    p = out / cells.r_train_name(gater.train_picks()[0])
    r = json.loads(p.read_text())
    r["git_commit"] = "def"
    p.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="checkout"):
        agg.run_all(out, e85_out=e85, e82_root=e82)


import re  # noqa: E402

_NO_BASH = sys.platform == "win32" or shutil.which("bash") is None
needs_bash = pytest.mark.skipif(_NO_BASH, reason="the watcher is a VPS bash script")


def test_chain_has_every_stage_in_spec_order():
    text = (EXP / "chain086.ps1").read_text()
    order = re.search(r'\$order = @\(([^)]*)\)', text).group(1)
    assert [s.strip().strip('"') for s in order.split(",")] == [
        "check", "gatec", "gater", "preflight", "train", "search", "gateha", "gatehb",
        "aggregate"]
    stages = re.findall(r'Stage "(\w+)" "([\w.]+)" @\(([^)]*)\)', text)
    # Gate C runs inline, not through Stage, so its failure is a deliberate STOP (final review).
    assert [(s, f) for s, f, _ in stages] == [
        ("gater", "gater.py"), ("preflight", "preflight.py"),
        ("train", "train.py"), ("search", "evaluate.py"), ("gateha", "gateh.py"),
        ("gaters", "gater.py"), ("gatehb", "gateh.py")]
    assert '"gater" "gater.py" @("--part", "train"' in text
    assert '"gaters" "gater.py" @("--part", "search"' in text


def test_chain_runs_on_the_laptop_cpu_with_4_and_12_workers():
    text = (EXP / "chain086.ps1").read_text()
    assert "cuda" not in text.lower()
    assert "C:\\Users\\mlgbr\\Desktop\\Projects\\neuromorphic-nn-snn-research-project" in text
    for s, f, argv in re.findall(r'Stage "(\w+)" "([\w.]+)" @\(([^)]*)\)', text):
        if s != "gatec":
            assert '"--device", "cpu"' in argv, s
    assert '"train" "train.py" @("--device", "cpu", "--workers", "4")' in text
    assert '"search" "evaluate.py" @("--device", "cpu", "--workers", "12")' in text
    assert "test_exp086.py" in text and "verdict086.txt" in text


def test_the_run_device_is_the_laptop_cpu_everywhere():
    for f in ("preflight.py", "train.py", "evaluate.py", "gateh.py", "gater.py"):
        text = (EXP / f).read_text()
        assert 'ap.add_argument("--device", default=cells.DEVICE)' in text, f


def test_drivers_have_no_em_dashes_or_backticks_in_strings():
    for f in sorted(EXP.glob("*")):
        if f.suffix not in (".py", ".ps1", ".sh"):
            continue
        text = f.read_text()
        assert "\u2014" not in text, f.name
        if f.suffix == ".ps1":
            assert not re.search(r'"[^"\n]*`[^"\n]*"', text), f.name


def _watch(tmp_path, status, rounds, crashes=0, boot=None):
    """watch086.sh against a stub ssh answering `status` (None: unreachable) and recording each
    launch, and a stub push recording each message. State persists in tmp_path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    (bin_ / "ssh").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{tmp_path / "ssh.log"}"\n'
        f'case "$*" in *launch086*) echo launch >> "{log}"; exit 0;; esac\n'
        + ("exit 255\n" if status is None else f"echo '{status}'\n"))
    (bin_ / "push").write_text(f'#!/usr/bin/env bash\necho "push $1" >> "{log}"\n')
    for f in ("ssh", "push"):
        (bin_ / f).chmod(0o755)
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    if crashes:
        (state / "crashes").write_text(str(crashes))
    if boot:
        (state / "boot").write_text(boot)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "WATCH086_SLEEP": "0",
           "WATCH086_ROUNDS": str(rounds), "WATCH086_STATE": str(state),
           "WATCH086_PUSH": str(bin_ / "push")}
    r = subprocess.run(["bash", str(EXP / "watch086.sh")], env=env, capture_output=True,
                       text=True, timeout=60)
    calls = log.read_text().split("\n") if log.exists() else []
    crashes = (state / "crashes").read_text().strip() if (state / "crashes").exists() else "0"
    return r.returncode, [c for c in calls if c], crashes


BOOT = "boot 2026-12-03 01:00:00"
DEAD = f"False|py 0|ch 0|T 3|S 0|H 0|{BOOT}|2026-12-03 02:00:00 STOP: stage train failed"


@needs_bash
def test_watcher_relaunches_a_crashed_chain_and_stops_after_three(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=5)
    assert code == 4 and crashes == "3"
    assert calls.count("launch") == 2 and calls[-1] == "push EXP-086: third crash, not relaunching"


@needs_bash
def test_watcher_never_relaunches_on_an_unreachable_laptop(tmp_path):
    code, calls, crashes = _watch(tmp_path, None, rounds=4)
    assert code == 5 and crashes == "0" and calls == ["push EXP-086: laptop unreachable"]


@needs_bash
def test_watcher_relaunches_after_a_reboot_without_counting_a_crash(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=1, boot="boot 2026-12-02 01:00:00")
    assert calls == ["launch"] and crashes == "0"


@needs_bash
def test_watcher_exits_on_a_verdict(tmp_path):
    code, calls, _ = _watch(tmp_path, f"True|py 0|ch 0|T 12|S 24|H 10|{BOOT}|chain done",
                            rounds=2)
    assert code == 0 and calls == ["push EXP-086: verdict ready"]


@needs_bash
def test_the_cost_guard_is_a_deliberate_stop(tmp_path):
    """REVIEW FOCUS 4. Catches a cost-guard stop the watcher would read as a crash and relaunch
    (it would then train past a budget Michael never agreed to)."""
    text = (EXP / "chain086.ps1").read_text()
    assert "launch_ok" in text and 'Say ("STOP: cost guard' in text
    assert not any(re.search(r"STOP: stage .* failed", x) for x in _deliberate_stops(text))
    status = f"False|py 0|ch 0|T 0|S 0|H 2|{BOOT}|2026-12-03 01:30:00 STOP: cost guard, D is 1.80x O per update, over 1.5x; ask Michael"
    code, calls, crashes = _watch(tmp_path, status, rounds=2)
    assert code == 3 and calls == ["push EXP-086: chain stopped"] and crashes == "0"


@needs_bash
def test_watcher_polls_the_laptop_exp086_checkout(tmp_path):
    _watch(tmp_path, f"False|py 4|ch 1|T 0|S 0|H 0|{BOOT}|stage train", rounds=1)
    sent = (tmp_path / "ssh.log").read_text()
    assert "experiments\\086_two_step_targets\\status086.ps1" in sent


def _deliberate_stops(text):
    """The chain's STOP messages other than the Stage helper's own crash line."""
    return [m for m in re.findall(r'Say \(?"(STOP: [^"]*)"', text) if "$name" not in m]


def test_a_failed_gate_r_train_stops_the_chain_before_training():
    """Final review I1. Catches a Gate R (train) mismatch that lets the chain train for three
    days and void at the end: right after the gater stage the chain reads both R records and
    stops deliberately (the watcher pushes and does not relaunch) unless both are equal."""
    text = (EXP / "chain086.ps1").read_text()
    block = text[text.index('"gater" {'):text.index('"preflight" {')]
    assert "exp086_R_O_s" in block and "equal" in block
    assert 'Say "STOP: Gate R (train) failed' in block and "exit 1" in block
    for name in [cells.r_train_name(s) for s in gater.train_picks()]:
        assert name.split("_s")[0] + "_s" in block


def test_a_failed_gate_c_is_a_deliberate_stop_not_a_crash():
    """Final review M2 (re-graded Important). Catches a voiding Gate C the watcher relaunches
    twice and then reports as a third crash."""
    text = (EXP / "chain086.ps1").read_text()
    block = text[text.index('"gatec" {'):text.index('"gater" {')]
    assert 'Stage "gatec"' not in block
    assert 'Say "STOP: Gate C failed' in block and "gatec.py" in block


def test_check_requires_exp085s_torch_version():
    """Final review M6 (re-graded Important). Gate R (search) compares torch_version, so a
    laptop whose torch changed since EXP-085 would void after the whole run; the check stage
    stops first."""
    text = (EXP / "chain086.ps1").read_text()
    block = text[text.index('"check" {'):text.index('"gatec" {')]
    assert "torch_version" in block and "exp085_J4V-O_d9_s0.json" in block
    assert 'Say "STOP: torch' in block


def test_every_deliberate_stop_reads_as_one_to_the_watcher():
    stops = _deliberate_stops((EXP / "chain086.ps1").read_text())
    assert len(stops) >= 6
    assert not any(re.search(r"STOP: stage .* failed", s) for s in stops)
