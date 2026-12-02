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
