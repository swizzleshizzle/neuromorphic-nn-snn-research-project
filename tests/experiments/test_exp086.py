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
