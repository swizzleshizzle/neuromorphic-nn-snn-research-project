"""Tests for EXP-091 (EXP-087's arm D continued from 32,000 to 40,000 with two-move targets at
batch 444, against EXP-088's D40k at batch 222), including the pause path. Each docstring names
the defect it catches."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move
from neuromorphic.training import value_iteration as vi

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "091_larger_batch"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One module instance for every EXP-091 driver, so a monkeypatched constant reaches them all.
agg = _load("exp091_aggregate", EXP / "aggregate.py")
preflight = agg.preflight
gateh = preflight.gateh
gater = gateh.gater
evaluate = gater.evaluate
train = evaluate.train
gatec = train.gatec
count = gatec.count
cells = count.cells
c87, c88 = cells.c87, cells.c88
t86 = train.t86
t75tests = _load("test_exp075_helpers_91", REPO / "tests" / "experiments" / "test_exp075.py")
sets88 = gatec.gatec88.sets_mod

SEED = 12


@pytest.fixture(autouse=True)
def pause_path(tmp_path, monkeypatch):
    """Every test (and every driver it spawns) looks for its own stop file, never the laptop's."""
    p = tmp_path / "pause_flag.txt"
    monkeypatch.setenv("EXP091_PAUSE_FILE", str(p))
    return p


# ------------------------------------------------------------------ Cells and the count


def test_constants_are_the_spec_values():
    """A constant drifted from spec section 2, 6 or 10."""
    assert (cells.START, cells.END) == (32000, 40000)
    assert cells.LEGS == (39751, 40000) and cells.RECORD_LEGS == (40000,)
    assert cells.SNAP_UPDATE == 39751 and cells.ARM == "D444"
    assert (cells.TARGET_DEPTH, cells.BATCH, cells.D_BATCH) == (2, 444, 222)
    assert (cells.R_TARGET_DEPTH, cells.R_BATCH) == (2, 222)
    assert (cells.SYNC_EVERY, cells.PROBE_EVERY, cells.DRAWS) == (100, 250, 1)
    assert cells.JUDGES == ("D444-40k", "D40k") and cells.DEPTHS == (9, 11)
    assert (cells.BUDGET_DEPTH, cells.BUDGET) == (14, 31) and cells.SET_KINDS == ("rand",)
    assert (cells.CLAIM_MIN, cells.ALPHA) == (0.02, 0.025)
    assert cells.CLAIMS == (("1", "rand"), ("2", 11), ("3", 9))
    assert (cells.PREFLIGHT_UPDATES, cells.PREFLIGHT_MAX_S) == (100, 13.0)
    assert cells.PREFLIGHT_SEEDS == (0, 1, 2, 3)
    assert cells.H_SEED == 91 and cells.DEVICE == "cpu" and list(cells.SEEDS) == list(range(12))
    assert cells.OUT == EXP / "outputs"
    assert cells.E88_OUT == REPO / "experiments" / "088_two_move_40k" / "outputs"
    assert cells.E87_OUT == REPO / "experiments" / "087_two_move_longer" / "outputs"
    sched = cells.max_len_schedule()
    assert {sched(u) for u in range(cells.START, cells.END)} == {30}


def test_names():
    """A record name collided with EXP-088's or drifted from the chain's and status's globs."""
    assert cells.gatec_name(3) == "exp091_gatec_s3.json"
    assert cells.record_name(40000, 3) == "exp091_D444_u40000_s3.json"
    assert cells.search_name("D444-40k", 9, 3) == "exp091_J4V-D444-40k_d9_s3.json"
    assert cells.set_cell_name("D444-40k", "rand", 3) == "exp091_J4V-D444-40k_rand_s3.json"
    assert cells.count_name(3) == "exp091_count_s3.json"
    assert cells.h_search_name("rand", 3) == "exp091_H_J4V-D444-40k_rand_s3.json"
    assert cells.h_train_name(3) == "exp091_Hb_D444_s3.json"
    assert cells.r_train_name(3) == "exp091_R_D_s3.json"
    assert cells.r_search_name("D40k", "d9", 3) == "exp091_R_J4V-D40k_d9_s3.json"
    assert cells.r_search_name("D40k", "rand", 3) == "exp091_R_J4V-D40k_rand_s3.json"
    assert cells.PREFLIGHT_NAME == "exp091_preflight.json"


def test_judges_read_their_own_roots():
    """A reference read from the wrong experiment would compare the arm with itself."""
    assert cells.judge_root("D444-40k") == EXP / "outputs" / "arm_D444"
    assert cells.judge_root("D40k") == cells.E88_OUT / "arm_D"
    assert cells.ckpt_dir(3) == EXP / "outputs" / "arm_D444" / "judge_X_s3"
    assert cells.snap_dir(3).name == "snap_u39751"
    assert {cells.judge_updates(j) for j in cells.JUDGES} == {40000}
    with pytest.raises(ValueError):
        cells.judge_root("D32k")


def test_the_pause_file_defaults_to_the_scripts_path(monkeypatch):
    """train.py watching another path than pause091.ps1 writes would never pause."""
    monkeypatch.delenv("EXP091_PAUSE_FILE")
    assert str(cells.pause_file()) == cells.PAUSE_FILE_DEFAULT
    for f in ("pause091.ps1", "resume091.ps1", "chain091.ps1", "status091.ps1"):
        assert f'"{cells.PAUSE_FILE_DEFAULT}"' in (EXP / f).read_text(), f


def _probe():
    return [(apply_move(SOLVED, 0), 1), (apply_move(apply_move(SOLVED, 1), 3), 2)]


def _rs(rng):
    return count._rstate(rng)

def test_replay_leg_matches_train_judge_in_a_tiny_world(tmp_path, monkeypatch):
    """A replay that drifts from training (another draw on the walk rng, the schedule indexed
    from the leg start instead of the absolute update, a wrong exclusion) would not give the
    batches train_judge drew, or its end random state."""
    drawn = []
    monkeypatch.setattr(vi, "train_step",
                        lambda judge, jt, opt, states, *a, **k: (drawn.extend(states), 0.0)[1])
    t75tests._fake_encoder(tmp_path, "X", SEED)
    judge = cells.c75.make_judge(SEED, "X", tmp_path)
    excl = {apply_move(SOLVED, a) for a in range(3)}
    sched = lambda u: 1 + u  # noqa: E731
    vi.train_judge(judge, "W", n_updates=5, batch=4, max_len=sched, n_actions=N_ACTIONS,
                   exclude=excl, probe=_probe(), seed=SEED, sync_every=1, probe_every=1, draws=1,
                   ckpt_dir=tmp_path / "ck", log=lambda m: None)
    start = _rs(random.Random(SEED))
    kept, end, n_distinct = count.replay_leg(start, 5, 4, sched, excl, start_update=0)
    assert kept == drawn and len(kept) == 20
    assert end == json.loads((tmp_path / "ck" / "state.json").read_text())["random_state"]
    assert n_distinct == len(set(drawn))


@pytest.mark.parametrize("case,want", [("same", True), ("other", False), ("short", False),
                                       ("none", False)])
def test_count_reports_whether_the_replay_ends_where_d444_did(tmp_path, monkeypatch, case, want):
    """The count is of the batches D444 drew only if the replay ends at its random state at
    40,000; a count that always says so (or replays D's batch) would hide a wrong number."""
    monkeypatch.setattr(cells, "END", cells.START + 8)
    monkeypatch.setattr(cells, "BATCH", 5)
    start = _rs(random.Random(SEED))
    drawn, end, _ = count.replay_leg(start, 8, 5, 30, set())
    if case != "none":
        ck = cells.ckpt_dir(SEED, tmp_path)
        ck.mkdir(parents=True)
        (ck / "state.json").write_text(json.dumps({
            "update": cells.END - (case == "short"),
            "random_state": _rs(random.Random(1)) if case == "other" else end}))
    r = count.count(SEED, tmp_path, start_state=start, exclude=set())
    assert r["end_matches_d444"] is want
    assert (r["n_drawn"], r["n_distinct"], r["batch"]) == (40, len(set(drawn)), 5)


# ---------------------------------------------- Gate C, training legs, search cells


START = 2
TBATCH = 4
CKPT = ("judge.pt", "jt.pt", "opt.pt", "state.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def fake_measure(judge, probe, distance, seed):
    """Stands in for Gate L (which needs the full BFS table): a number every weight moves."""
    return {"margin": sum(float(p.detach().double().sum()) for p in judge.parameters())}


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A git repo holding a fake EXP-087 out dir with arm D for SEED at update START (two-move
    targets), judge.pt and state.json committed; a fake laptop EXP-075 root with the seed's
    encoder; an empty EXP-091 out dir. O's ramp sits before START."""
    monkeypatch.setattr(cells, "START", START)
    monkeypatch.setattr(t86.cells.c85, "START", 0)
    monkeypatch.setattr(t86.cells.c85, "RAMP_END", 1)
    monkeypatch.setattr(gatec, "sets", lambda seed: (set(), _probe(), None))
    monkeypatch.setattr(gatec, "measure", fake_measure)
    src = tmp_path / "laptop"
    t75tests._fake_encoder(src, "X", SEED)
    judge = cells.c75.make_judge(SEED, "X", src)
    repo = tmp_path / "repo"
    e87 = repo / "e87"
    ck = c87.ckpt_dir(SEED, e87)
    vi.train_judge(judge, t86.t75.VI_ARM, n_updates=START, batch=TBATCH, max_len=14,
                   n_actions=N_ACTIONS, exclude=set(), probe=_probe(), seed=SEED, sync_every=1,
                   probe_every=1, draws=1, ckpt_dir=ck, log=lambda m: None, target_depth=2)
    _git(repo, "init", "-q")
    _git(repo, "add", str(ck / "judge.pt"), str(ck / "state.json"))
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
    return src, e87, tmp_path / "out", repo


def _gc(world):
    src, e87, out, repo = world
    return gatec.gate_c(SEED, e87, out, repo=repo)


def test_gate_c_copies_exp087s_d_at_32000_exactly(world):
    """D444 starts from something other than EXP-087's arm D at 32,000 (all four files)."""
    rec = _gc(world)
    _, e87, out, _ = world
    src, dst = c87.ckpt_dir(SEED, e87), cells.ckpt_dir(SEED, out)
    assert dst.parent.name == "arm_D444"
    for f in CKPT:
        assert (dst / f).read_bytes() == (src / f).read_bytes(), f
        assert rec["source_sha256"][f] == _sha(src / f)
    assert rec["pass"] is True and gatec.passed(SEED, out)
    assert rec["continued_from"] == {"experiment": "EXP-087 arm D", "update": START}


def test_gate_c_fails_when_the_copy_differs_from_the_commit(world):
    """A laptop judge.pt that drifted from the tracked one would start D444 elsewhere than D40k."""
    p = c87.ckpt_dir(SEED, world[1]) / "judge.pt"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="judge.pt: copy differs from the commit"):
        _gc(world)


def test_gate_c_fails_when_the_source_is_not_at_32000(world, monkeypatch):
    monkeypatch.setattr(cells, "START", START + 1)
    with pytest.raises(SystemExit, match="GATE C FAILED"):
        _gc(world)
    assert not gatec.passed(SEED, world[2])


@pytest.mark.parametrize("missing", CKPT)
def test_gate_c_fails_when_a_source_file_is_missing(world, missing):
    """A seed with no target network or optimizer on the laptop starts D444 half-fresh."""
    (c87.ckpt_dir(SEED, world[1]) / missing).unlink()
    with pytest.raises(SystemExit, match="GATE C FAILED"):
        _gc(world)


def test_gate_c_never_writes_exp087(world):
    before = _tree(world[1])
    _gc(world)
    assert _tree(world[1]) == before

@pytest.fixture
def tworld(world, monkeypatch):
    """`world` with Gate C passed and legs shrunk to (4 snapshot, 5 recorded)."""
    for k, v in (("LEGS", (4, 5)), ("RECORD_LEGS", (5,)), ("SNAP_UPDATE", 4), ("END", 5)):
        monkeypatch.setattr(cells, k, v)
    _gc(world)
    return world


def test_legs_record_depth_2_batch_444_and_snapshot(tworld, monkeypatch):
    """D444 trained with another target depth or D's batch, a snapshot leg writing a record, a missing
    snapshot, or a record without the fields the aggregator checks."""
    seen = []
    real = t86.train_to

    def spy(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["update"], n,
                     k["target_depth"], k["batch"]))
        return real(ck, seed, device, n, **{**k, "batch": TBATCH})
    monkeypatch.setattr(train.t86, "train_to", spy)
    src, _, out, _ = tworld
    recs = train.run(SEED, "cpu", out, sync_every=1, probe_every=1, src_root=src)
    assert seen == [(START, 4, 2, 444), (4, 5, 2, 444)]
    assert [r["n_updates"] for r in recs] == [5]
    assert not (out / cells.record_name(4, SEED)).exists()
    for f in CKPT:
        assert (cells.snap_dir(SEED, out) / f).exists(), f
    assert json.loads((cells.snap_dir(SEED, out) / "state.json").read_text())["update"] == 4
    r = recs[-1]
    assert r["arm"] == "D444" and r["target_depth"] == 2 and r["batch"] == 444
    assert r["continued_from"] == {"experiment": "EXP-087 arm D", "update": START}
    for k in ("s_per_update", "n_exclude", "n_probe", "encoder_drift", "gate_l", "git_commit",
              "loss_last", "device", "torch_version"):
        assert k in r, k
    assert train.run(SEED, "cpu", out, src_root=src) == []  # a rerun skips finished legs


def test_run_refuses_without_gate_c(world):
    src, _, out, _ = world
    with pytest.raises(SystemExit, match="no passing Gate C"):
        train.run(SEED, "cpu", out, batch=TBATCH, src_root=src)


# ------------------------------------------------------------------ The pause path


def test_pause_log_stops_only_at_a_checkpoint_before_the_leg_end(pause_path):
    """A pause taken at the leg's last update leaves a leg that resumes with nothing to train (a
    record without a loss); one taken without the stop file stops the run by itself."""
    seen = []
    log = train.pause_log(39751, echo=seen.append)
    log("update 32250: loss 1")  # no stop file
    pause_path.write_text("x")
    log("not an update line")
    log("update 39750: loss 1")  # checkpoint 39,751 is the leg end
    assert len(seen) == 3
    with pytest.raises(RuntimeError, match="^PAUSED at update 39501$"):
        log("update 39500: loss 1")
    assert len(seen) == 4


def _train_tiny(world, out):
    return train.run(SEED, "cpu", out, batch=TBATCH, sync_every=3, probe_every=1,
                     src_root=world[0])


def _same_ckpt(a, b):
    for f in ("judge.pt", "jt.pt"):
        x, y = torch.load(a / f), torch.load(b / f)
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x), f
    x, y = (json.loads((d / "state.json").read_text()) for d in (a, b))
    for k in ("update", "random_state", "generator_state"):
        assert x[k] == y[k], k


@pytest.fixture
def longworld(world, monkeypatch):
    """Two copies of the start, with legs 2 to 6 (snapshot) and 6 to 9 (record)."""
    for k, v in (("LEGS", (6, 9)), ("RECORD_LEGS", (9,)), ("SNAP_UPDATE", 6), ("END", 9)):
        monkeypatch.setattr(cells, k, v)
    _gc(world)
    straight = world[2].parent / "straight"
    shutil.copytree(world[2], straight)
    return world, straight


def test_pause_then_resume_equals_a_straight_run(longworld, pause_path, monkeypatch):
    """A pause that stops before the checkpoint is whole, or a resume that restarts the leg,
    gives a D444 judge that an uninterrupted run would not. Pauses once inside each leg."""
    world, straight = longworld
    out = world[2]
    _train_tiny(world, straight)
    real = train.pause_log
    stops = [4, 8]

    def at(leg_end):
        log = real(leg_end, echo=lambda m: None)

        def f(msg):
            n = int(msg.split()[1].rstrip(":")) + 1
            if stops and n == stops[0]:
                pause_path.write_text("x")
            log(msg)
        return f
    monkeypatch.setattr(train, "pause_log", at)
    for want in (4, 8):
        with pytest.raises(RuntimeError, match=f"PAUSED at update {want}"):
            _train_tiny(world, out)
        st = json.loads((cells.ckpt_dir(SEED, out) / "state.json").read_text())
        assert st["update"] == want
        pause_path.unlink()
        stops.pop(0)
    (rec,) = _train_tiny(world, out)
    _same_ckpt(cells.ckpt_dir(SEED, out), cells.ckpt_dir(SEED, straight))
    _same_ckpt(cells.snap_dir(SEED, out), cells.snap_dir(SEED, straight))
    ref = json.loads((straight / cells.record_name(9, SEED)).read_text())
    assert rec["loss_last"] == ref["loss_last"] is not None and rec["gate_l"] == ref["gate_l"]


def test_a_pause_is_honoured_between_legs(longworld, pause_path, monkeypatch):
    """With the stop file present at a leg boundary, the next leg must not start: at batch 444 it
    has no checkpoint for its whole 249 updates (about 40 minutes)."""
    world, _ = longworld
    real = t86._snapshot
    monkeypatch.setattr(train.t86, "_snapshot",
                        lambda a, b: (real(a, b), pause_path.write_text("x"))[0])
    with pytest.raises(RuntimeError, match="^PAUSED at update 6$"):
        _train_tiny(world, world[2])
    assert (cells.snap_dir(SEED, world[2]) / "state.json").exists()


class _Pool:
    """Runs each job when its result is asked for; a cancelled one never runs."""

    def __init__(self, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, *a):
        return _Fut(fn, a)


class _Fut:
    def __init__(self, fn, a):
        self.fn, self.a, self.off = fn, a, False

    def cancel(self):
        self.off = True

    def cancelled(self):
        return self.off

    def result(self):
        return self.fn(*self.a)


def _main(monkeypatch, tmp_path, fake_run):
    monkeypatch.setattr(train, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(train, "as_completed", list)
    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["train.py", "--device", "cpu", "--out-dir", str(tmp_path)])
    train.main()


def test_train_main_exits_3_on_a_pause_and_starts_no_further_seed(tmp_path, monkeypatch):
    """Exit 0 would let the chain go on to the search with half-trained judges; exit 1 reads as
    a crash and the watcher relaunches."""
    ran = []

    def fake(s, device, out):
        ran.append(s)
        if s == 1:
            raise RuntimeError("PAUSED at update 32251")
        return []
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, tmp_path, fake)
    assert e.value.code == train.PAUSE_EXIT == 3 and ran == [0, 1]


def test_train_main_still_fails_on_another_runtime_error(tmp_path, monkeypatch):
    """A real error taken for a pause would stop the run quietly."""
    def fake(s, device, out):
        raise RuntimeError("out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        _main(monkeypatch, tmp_path, fake)


def test_a_paused_error_and_cancelled_seeds_survive_a_real_spawned_pool(tmp_path, pause_path):
    """Across a real process pool: the PAUSED error arrives as itself, queued seeds are cancelled
    without a hang, and the driver exits 3. Seeds have a passing Gate C and a start here, so a
    worker reaches the pause check before it needs any training input."""
    for s in cells.SEEDS:
        ck = cells.ckpt_dir(s, tmp_path)
        ck.mkdir(parents=True)
        (ck / "state.json").write_text(json.dumps({"update": cells.START}))
        (tmp_path / cells.gatec_name(s)).write_text(json.dumps(
            {"pass": True, "continued_from": {}}))
    pause_path.write_text("x")
    r = _driver(tmp_path, "train.py", "--workers", "2")
    assert r.returncode == 3, r.stdout + r.stderr[-2000:]
    assert "PAUSED at update 32000" in r.stdout and "relaunch to resume" in r.stdout


# ------------------------------------------------------------------ Search cells


S1 = apply_move(SOLVED, 0)                       # distance 1
S2 = apply_move(apply_move(SOLVED, 1), 3)        # distance 2


def _fake_search(monkeypatch, seen):
    monkeypatch.setattr(evaluate.e75, "load_judge",
                        lambda arm, seed, root, required_updates, device: seen.update(
                            arm=arm, seed=seed, root=root, req=required_updates, dev=device) or "J")
    monkeypatch.setattr(evaluate.e75, "JudgeCritic", lambda j: ("critic", j))
    monkeypatch.setattr(evaluate.e75, "load_cell",
                        lambda d, s: seen.update(cell_depth=d) or ("agent", "head", ["f1", "f2"], 77))

    def fake_eval(agent, head, states, **k):
        seen.update(states=states, **k)
        tr = k.get("trace")
        if tr is not None:
            for st in states:  # solve the distance-1 states in one move, fail the rest
                a = next((a for a in range(N_ACTIONS) if apply_move(st, a) == SOLVED), None)
                tr.append([(a, False, [])] if a is not None else [(0, False, [])] * 3)
        solved = sum(1 for st in states if st == S1) if tr is not None else 1
        return {"solved": solved, "n": len(states), "success_rate": solved / len(states),
                "first_fire_len": {"4": 1}, "optimality": 99.0, "mean_steps": 1.0}
    monkeypatch.setattr(evaluate, "evaluate_lookahead", fake_eval)


def _judge_state(root, seed, update):
    ck = cells.c75.ckpt_dir(cells.SRC_ARM, seed, root)
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "state.json").write_text(json.dumps({"update": update}))


@pytest.fixture
def ext(tmp_path, monkeypatch):
    """Fake EXP-087 and EXP-088 out dirs: seed 3's random set, D40k at 40,000 in EXP-088's arm
    D; D444 at 40,000 in this run's out dir."""
    e87, e88 = tmp_path / "e87", tmp_path / "e88"
    e87.mkdir()
    monkeypatch.setattr(cells, "E87_OUT", e87)
    monkeypatch.setattr(cells, "E88_OUT", e88)
    (e87 / c87.set_name(3)).write_text(json.dumps(
        {"seed": 3, "states": [list(S1), list(S2), list(S1)], "distances": [1, 2, 1]}))
    _judge_state(c88.arm_root(e88), 3, 40000)
    out = tmp_path / "out"
    _judge_state(cells.arm_root(out), 3, 40000)
    return e87, e88, out


def test_fixed_cell_is_exp088s_j4v_with_this_runs_judge(ext, monkeypatch):
    """The fixed-depth cell drifts from EXP-088's J4V, reads another judge, or loses a field."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, _, out = ext
    r = evaluate.run_fixed("D444-40k", 11, 3, "cpu", out)
    assert (seen["mode"], seen["k"], seen["k_goal"], seen["no_revisit"]) == ("C", 4, 4, True)
    assert seen["depth"] == 11 and seen["cell_depth"] == 11
    assert (seen["root"], seen["req"]) == (cells.arm_root(out), 40000)
    assert r["set"] == "fixed" and r["budget"] == 25 and r["judge_updates"] == 40000
    assert r["arm"] == "J4V-D444-40k" and r["judge"] == "D444-40k"
    on_disk = json.loads((out / cells.search_name("D444-40k", 11, 3)).read_text())
    for k in ("depth", "seed", "judge_seed", "k", "k_goal", "mode", "no_revisit", "fired4",
              "judge_updates", "device", "device_name", "torch_version", "limit_states",
              "wall_s", "git_commit", "solved", "success_rate"):
        assert k in on_disk, k


def test_d40k_cells_read_exp088s_arm(ext, monkeypatch):
    """Gate R's D40k cell must load EXP-088's judge, not this run's."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, e88, out = ext
    evaluate.run_fixed("D40k", 11, 3, "cpu", out, name="x.json")
    assert (seen["root"], seen["req"]) == (c88.arm_root(e88), 40000)


def test_rand_cell_uses_exp087s_set_and_the_31_move_budget(ext, monkeypatch):
    seen = {}
    _fake_search(monkeypatch, seen)
    _, _, out = ext
    r = evaluate.run_set("D444-40k", "rand", 3, "cpu", out)
    assert seen["depth"] == 14 and seen["cell_depth"] == 9 and seen["states"] == [S1, S2, S1]
    assert seen["generator"].initial_seed() == 77 and seen["rng_seed"] == 77
    assert r["set"] == "random" and r["budget"] == 31 and r["depth"] is None
    assert r["set_sha256"] == sets88.sets_sha([S1, S2, S1])
    assert r["per_state_steps"] == [1, None, 1] and r["solved"] == 2

def test_only_random_set_cells_exist(ext, monkeypatch):
    """A U or K cell would search sets the spec dropped (section 9)."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, _, out = ext
    for kind in ("U", "K", "X"):
        with pytest.raises(SystemExit, match="kind"):
            evaluate.run_set("D444-40k", kind, 3, "cpu", out)


def test_search_pending_is_the_36_cells_plus_gate_h_a_long_first(tmp_path):
    """The pool starts the short depth-9 cells first, reruns a finished cell, schedules a
    reference cell (they are reused), or drops Gate H (a)'s re-run."""
    h = evaluate.h_seed()
    jobs = evaluate.pending(tmp_path)
    assert len(jobs) == 37 and {j[1] for j in jobs} == {"D444-40k"}
    assert jobs[:12] == [("set", "D444-40k", "rand", s) for s in range(12)]
    assert jobs[12] == ("hset", "D444-40k", "rand", h)
    assert [j[2] for j in jobs[13:]] == [11] * 12 + [9] * 12
    for name in (cells.set_cell_name("D444-40k", "rand", 0), cells.h_search_name("rand", h),
                 cells.search_name("D444-40k", 9, 5)):
        (tmp_path / name).write_text("{}")
    left = evaluate.pending(tmp_path)
    assert set(jobs) - set(left) == {("set", "D444-40k", "rand", 0), jobs[12],
                                     ("fixed", "D444-40k", 9, 5)}


def test_the_gate_h_job_writes_its_own_record_for_gate_hs_seed(tmp_path, monkeypatch):
    """A re-run written over the cell it checks compares a record with itself; one on another
    seed than gateh picks leaves Gate H (a) without its record."""
    seen = []
    monkeypatch.setattr(evaluate, "run_set", lambda *a, **k: seen.append((a, k)))
    h = evaluate.h_seed()
    assert [h] == gateh.search_picks()
    evaluate.run_job(("hset", "D444-40k", "rand", h), "cpu", tmp_path)
    evaluate.run_job(("set", "D444-40k", "rand", h), "cpu", tmp_path)
    assert seen == [(("D444-40k", "rand", h, "cpu", tmp_path),
                     {"name": cells.h_search_name("rand", h)}),
                    (("D444-40k", "rand", h, "cpu", tmp_path), {})]


def _driver(tmp_path, script, *argv):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, "-u", str(EXP / script), "--device", "cpu",
                           "--out-dir", str(tmp_path), *argv], env=env, capture_output=True,
                          text=True, timeout=240)


def test_search_workers_run_each_cell_in_a_spawned_process(tmp_path):
    """The search pool is not forced to spawn, or a worker cannot pickle its job."""
    r = _driver(tmp_path, "evaluate.py", "--workers", "2")
    assert "37 cells, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


def test_train_workers_run_each_seed_in_a_spawned_process(tmp_path):
    r = _driver(tmp_path, "train.py", "--workers", "2")
    assert "12 seeds, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


# --------------------------------------------------- Gates R and H, timing pre-flight


# Computed once from random.Random(91 + k).sample(range(12), n) on 2026-12-22 and pinned.
GATE_R_TRAIN = [7, 9]
GATE_R_SEARCH = [("D40k", "d9", 8), ("D40k", "rand", 2)]
GATE_H_SEARCH = [1]
GATE_H_TRAIN = [6, 8]


def test_picks_are_fixed():
    """A pick that moves between runs."""
    assert gater.train_picks() == GATE_R_TRAIN
    assert gater.search_picks() == GATE_R_SEARCH
    assert gateh.search_picks() == GATE_H_SEARCH
    assert gateh.train_picks() == GATE_H_TRAIN


class _J:
    def __init__(self, v):
        self.v = v

    def state_dict(self):
        return {"w": torch.tensor([self.v])}


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_r_train_replays_exp088s_d_at_depth_2_batch_222(tmp_path, monkeypatch, v, want):
    """Gate R (train) replays at D444's batch 444, from the wrong snapshot or to the wrong
    update, or reports a replay that differs as equal."""
    e88 = tmp_path / "e88"
    for s in gater.train_picks():
        snap = c88.snap_dir(s, e88)
        snap.mkdir(parents=True)
        (snap / "state.json").write_text(json.dumps({"update": 39751, "seed": s}))
        torch.save({"w": torch.tensor([1.0])}, c88.ckpt_dir(s, e88) / "judge.pt")
    monkeypatch.setattr(gatec, "sets", lambda s: (set(), ["p"], None))
    seen = []

    def fake_train_to(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["seed"], n,
                     k["target_depth"], k["batch"]))
        return _J(v), {}
    monkeypatch.setattr(gater.t86, "train_to", fake_train_to)
    gater.run_train("cpu", tmp_path / "out", e88_out=e88)
    assert seen == [(s, 40000, 2, 222) for s in GATE_R_TRAIN]
    for s in GATE_R_TRAIN:
        rec = json.loads((tmp_path / "out" / cells.r_train_name(s)).read_text())
        assert rec["equal"] is want and (rec["target_depth"], rec["batch"]) == (2, 222)


class _NowPool(_Pool):
    def submit(self, fn, *a):
        r = fn(*a)
        return type("F", (), {"result": lambda self: r})()


def test_gate_r_search_runs_one_depth_9_and_one_random_d40k_cell(tmp_path, monkeypatch):
    """Gate R (search) overwrites a tracked record, evaluates the wrong judge or kind, runs
    without the record it must match, or reruns a finished cell."""
    e88, out = tmp_path / "e88", tmp_path / "out"
    e88.mkdir()
    monkeypatch.setattr(cells, "E88_OUT", e88)
    seen = []
    monkeypatch.setattr(gater, "ProcessPoolExecutor", _NowPool)
    monkeypatch.setattr(evaluate, "run_fixed", lambda judge, d, s, device, out, name:
                        seen.append((judge, d, s, name)))
    monkeypatch.setattr(evaluate, "run_set", lambda judge, k, s, device, out, name:
                        seen.append((judge, k, s, name)))
    assert gater.source("D40k", "d9", 8) == e88 / "exp088_J4V-D40k_d9_s8.json"
    assert gater.source("D40k", "rand", 2) == e88 / "exp088_J4V-D40k_rand_s2.json"
    for name in ("exp088_J4V-D40k_d9_s8.json", "exp088_J4V-D40k_rand_s2.json"):
        with pytest.raises(SystemExit, match="missing"):
            gater.run_search("cpu", out)
        (e88 / name).write_text("{}")
    assert seen == []
    gater.run_search("cpu", out)
    want = [("D40k", 9, 8, "exp091_R_J4V-D40k_d9_s8.json"),
            ("D40k", "rand", 2, "exp091_R_J4V-D40k_rand_s2.json")]
    assert seen == want
    out.mkdir()
    (out / want[0][3]).write_text("{}")
    gater.run_search("cpu", out)
    assert seen[2:] == want[1:]


def test_gate_r_search_cells_reach_a_spawned_worker(tmp_path):
    """The two-cell pool runs in the script's own __main__: a cell function a spawned worker
    cannot unpickle would stop the chain on the laptop (Windows spawns)."""
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    r = subprocess.run([sys.executable, "-c",
                        "import multiprocessing.spawn, pickle, importlib.util, sys; "
                        f"s = importlib.util.spec_from_file_location('__mp_main__', r'{EXP / 'gater.py'}'); "
                        "m = importlib.util.module_from_spec(s); sys.modules['__mp_main__'] = m; "
                        "s.loader.exec_module(m); assert pickle.loads(pickle.dumps(m._cell)) is m._cell"],
                       env=env, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-2000:]


def test_gate_h_a_fills_in_only_a_missing_random_re_run(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(evaluate, "run_set", lambda judge, k, s, device, out, name:
                        seen.append((judge, k, s, name)))
    with pytest.raises(SystemExit, match="missing"):
        gateh.run_a("cpu", tmp_path)
    (tmp_path / cells.set_cell_name("D444-40k", "rand", 1)).write_text("{}")
    gateh.run_a("cpu", tmp_path)
    assert seen == [("D444-40k", "rand", 1, cells.h_search_name("rand", 1))]
    (tmp_path / cells.h_search_name("rand", 1)).write_text("{}")
    gateh.run_a("cpu", tmp_path)
    assert len(seen) == 1


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_h_b_replays_from_39751_at_depth_2_batch_444(tmp_path, monkeypatch, v, want):
    for s in gateh.train_picks():
        snap = cells.snap_dir(s, tmp_path)
        snap.mkdir(parents=True)
        (snap / "state.json").write_text(json.dumps({"update": cells.SNAP_UPDATE}))
        torch.save({"w": torch.tensor([1.0])}, cells.ckpt_dir(s, tmp_path) / "judge.pt")
    monkeypatch.setattr(gatec, "sets", lambda s: (set(), ["p"], None))
    seen = []

    def fake_train_to(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["update"], n,
                     k["target_depth"], k["batch"]))
        return _J(v), {}
    monkeypatch.setattr(gateh.t86, "train_to", fake_train_to)
    gateh.run_b("cpu", tmp_path)
    assert seen == [(39751, 40000, 2, 444)] * 2
    for s in gateh.train_picks():
        assert json.loads((tmp_path / cells.h_train_name(s)).read_text())["equal"] is want


@pytest.mark.parametrize("s0,ok", [(12.9, True), (13.0, True), (13.1, False)])
def test_preflight_launch_ok_follows_seed_0_against_13(tmp_path, s0, ok):
    """A pre-flight that gates on another seed, another threshold, or the wrong side of it
    (spec section 10: above 13 s per update stops)."""
    times = {0: s0, 1: 19.0, 2: 1.0, 3: 1.0}
    seen = []
    r = preflight.run("cpu", tmp_path, runner=lambda seeds, **k: seen.append((seeds, k)) or
                      {s: times[s] for s in seeds})
    assert seen[0][0] == [0, 1, 2, 3] and seen[0][1]["updates"] == 100
    assert r["s_per_update"] == s0 and r["launch_ok"] is ok and r["max_s"] == 13.0
    assert r["others"] == {"1": 19.0, "2": 1.0, "3": 1.0} and r["updates"] == 100
    assert json.loads((tmp_path / cells.PREFLIGHT_NAME).read_text()) == r


def test_preflight_never_touches_the_arm_folder(tworld, monkeypatch):
    """The pre-flight trains from the copied start, at D444's depth 2 and batch 444. Run in place
    it would advance D444's checkpoint by 100 updates before training starts."""
    src, _, out, _ = tworld
    before = _tree(cells.ckpt_dir(SEED, out))
    real = t86.train_to
    seen = []

    def spy(ck, seed, device, n, **k):
        seen.append((n, k["target_depth"], k["batch"]))
        return real(ck, seed, device, n, **{**k, "batch": TBATCH})
    monkeypatch.setattr(preflight.t86, "train_to", spy)
    v = preflight.time_one(SEED, "cpu", out, 2, src_root=src)
    assert seen == [(START + 2, 2, 444)] and v > 0
    assert _tree(cells.ckpt_dir(SEED, out)) == before
    assert json.loads((cells.ckpt_dir(SEED, out) / "state.json").read_text())["update"] == START


# ---------------------------------------------------------------- Aggregator


SEEDS = list(cells.SEEDS)
COMMIT = "c091"


def _e88(name):
    return json.loads((cells.E88_OUT / name).read_text())


def _steps(k, n=200):
    return [5] * k + [None] * (n - k)


def _wj(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def _cell(judge, seed, solved, **extra):
    return {"arm": f"J4V-{judge}", "judge": judge, "seed": seed, "judge_seed": seed, "k": 4,
            "k_goal": 4, "mode": "C", "no_revisit": True, "judge_updates": 40000,
            "device": "cpu", "limit_states": None, "n": 200, "solved": solved,
            "success_rate": solved / 200, "optimality": 0.9, "mean_steps": 5.0,
            "wall_s": 100.0, "git_commit": COMMIT, **extra}


KIND_REF = {"rand": lambda s: c88.set_cell_name("D40k", "rand", s),
            11: lambda s: c88.search_name("D40k", 11, s), 9: lambda s: c88.search_name("D40k", 9, s)}


def write_world(out, *, gain=0.0, gains=None, margin=0.40, jitter=True, r_equal=True,
                h_equal=True, hb_equal=True, gc=True, depth=2, batch=444, budget=31, sha_ok=True):
    """Every EXP-091 record for 12 seeds against EXP-088's real tracked D40k records. D444-40k
    sits `gain` above D40k on every kind (or `gains[kind]`). With jitter the per-seed values vary
    by +-1 state, so the sign-flip p is not degenerate."""
    g = {k: gain for k in KIND_REF} | (gains or {})
    for s in SEEDS:
        j = (s % 3 - 1) if jitter else 0
        _wj(out / cells.gatec_name(s), {"seed": s, "pass": gc, "git_commit": COMMIT})
        _wj(out / cells.count_name(s), {"seed": s, "n_distinct": 1900000 + s,
                                         "end_matches_d444": s != 3, "git_commit": COMMIT})
        base = _e88(c88.record_name(40000, s))
        _wj(out / cells.record_name(40000, s), {
            **base, "arm": "D444", "target_depth": depth, "batch": batch, "n_updates": 40000,
            "gate_l": {**base["gate_l"], "margin": margin}, "git_commit": COMMIT})
        for k, ref in KIND_REF.items():
            src = _e88(ref(s))
            n = min(200, max(0, src["solved"] + round(g[k] * 200) + j))
            if k == "rand":
                _wj(out / cells.set_cell_name("D444-40k", "rand", s), _cell(
                    "D444-40k", s, n, depth=None, set="random", budget=budget,
                    per_state_steps=_steps(n), distances=src["distances"],
                    set_sha256=src["set_sha256"] if sha_ok else "nope"))
            else:
                _wj(out / cells.search_name("D444-40k", k, s), _cell(
                    "D444-40k", s, n, depth=k, set="fixed", budget=2 * k + 3))
    for s in gater.train_picks():
        _wj(out / cells.r_train_name(s), {"arm": "D", "seed": s, "device": "cpu",
                                          "target_depth": 2, "batch": 222, "equal": r_equal,
                                          "git_commit": COMMIT})
    for judge, kind, s in gater.search_picks():
        src = json.loads(gater.source(judge, kind, s).read_text())
        _wj(out / cells.r_search_name(judge, kind, s),
            {**src, "git_commit": COMMIT, "wall_s": 1.0})
    for s in gateh.search_picks():
        src = json.loads((out / cells.set_cell_name("D444-40k", "rand", s)).read_text())
        _wj(out / cells.h_search_name("rand", s),
            {**src, "solved": src["solved"] + (not h_equal)})
    for s in gateh.train_picks():
        _wj(out / cells.h_train_name(s), {"arm": "D444", "seed": s, "device": "cpu",
                                          "equal": hb_equal, "git_commit": COMMIT})
    _wj(out / cells.PREFLIGHT_NAME, {"launch_ok": True, "s_per_update": 9.5,
                                      "git_commit": COMMIT})
    return out


def _run(tmp_path, **kw):
    return agg.run_all(write_world(tmp_path / "out", **kw))


@pytest.mark.parametrize("gates,m,p,drop,want", [
    ((0, 0, 0, 0), 0.03, 0.001, 0.999, "VOID"),
    ((1, 0, 0, 0), 0.03, 0.001, 0.999, "VOID (REFERENCE NOT REPRODUCED)"),
    ((1, 1, 0, 0), 0.03, 0.001, 0.999, "VOID (NOT REPRODUCIBLE)"),
    ((1, 1, 1, 0), 0.03, 0.001, 0.999, "UNRESOLVED (ARM UNTRAINED)"),
    ((1, 1, 1, 1), 0.02, 0.0249, 0.999, "A LARGER BATCH KEEPS PAYING"),
    ((1, 1, 1, 1), 0.0199, 0.001, 0.999, "A LARGER BATCH PAYS, BY LESS THAN 0.02"),
    ((1, 1, 1, 1), 0.03, 0.025, 0.98, "NO RESOLVED GAIN FROM A LARGER BATCH"),
    ((1, 1, 1, 1), -0.02, 0.999, 0.0249, "A LARGER BATCH HURTS"),
    ((1, 1, 1, 1), -0.0199, 0.999, 0.001, "A LARGER BATCH HURTS, BY LESS THAN 0.02"),
    ((1, 1, 1, 1), -0.03, 0.98, 0.025, "NO RESOLVED GAIN FROM A LARGER BATCH"),
    ((1, 1, 1, 1), 0.0, 0.5, 0.5, "NO RESOLVED GAIN FROM A LARGER BATCH")])
def test_verdict_has_every_row_of_spec_section_7(gates, m, p, drop, want):
    """A label drifted from the spec's table, a row out of order, or an edge on the wrong side."""
    assert agg.verdict(*map(bool, gates), m, p, drop) == want


@pytest.mark.parametrize("m,p,want", [(0.02, 0.001, True), (0.0199, 0.001, False),
                                      (0.03, 0.025, False), (0.03, 0.0249, True)])
def test_a_claim_needs_both_the_mean_and_the_p(monkeypatch, m, p, want):
    monkeypatch.setattr(agg, "one_sided_p", lambda d: p)
    c = agg.claim([m] * 12)
    assert c["holds"] is want and c["mean"] == pytest.approx(m) and c["ahead"] == 12


def test_a_mean_of_exactly_4_states_in_200_holds(tmp_path):
    """The 0.02 bar is included: rates differing by exactly 4 of 200 average one ULP off it."""
    r = _run(tmp_path, gain=0.02, jitter=False)
    assert r["claims"]["rand"]["holds"] and r["verdict"] == "A LARGER BATCH KEEPS PAYING"


@pytest.mark.parametrize("gains,want", [
    ({"rand": 0.04, 11: -0.04, 9: -0.04}, "A LARGER BATCH KEEPS PAYING"),
    ({"rand": 0.01, 11: 0.04, 9: 0.04}, "A LARGER BATCH PAYS, BY LESS THAN 0.02"),
    ({"rand": 0.0, 11: 0.04, 9: 0.04}, "NO RESOLVED GAIN FROM A LARGER BATCH"),
    ({"rand": -0.04, 11: 0.04, 9: 0.04}, "A LARGER BATCH HURTS")])
def test_random_cubes_alone_decide_the_verdict(tmp_path, gains, want):
    """Claims 2 and 3 are confirmed on their own and never move the verdict (spec section 6);
    each claim reads its own cells against D40k's."""
    r = _run(tmp_path, gains=gains)
    assert r["verdict"] == want
    for k, g in gains.items():
        assert r["claims"][k]["mean"] == pytest.approx(g, abs=1e-9), k
        assert r["claims"][k]["holds"] is (g >= 0.02), k
    assert [ln for ln in r["lines"] if ln.startswith("VERDICT: ")] == ["VERDICT: " + want]
    for num, label in (("1", "random cubes"), ("2", "depth 11"), ("3", "depth 9")):
        assert any(ln.startswith(f"CLAIM {num} D444-40k - D40k, {label}:") for ln in r["lines"])


def test_reported_lines_carry_the_count_and_d32k(tmp_path):
    text = "\n".join(_run(tmp_path)["reported"])
    assert "1900006 (mean of 12; D 951912)" in text and "on 11 of 12" in text
    assert "random cubes D444-40k - D32k" in text and "margin at distance 11" in text


def test_a_record_without_a_loss_does_not_block_the_verdict(tmp_path):
    """A kill between the 40,000 checkpoint and the record write resumes with nothing to train,
    so loss_last is None; a reported line must not cost the verdict."""
    out = write_world(tmp_path / "out", gain=0.04)
    p = out / cells.record_name(40000, 5)
    p.write_text(json.dumps({**json.loads(p.read_text()), "loss_last": None}))
    r = agg.run_all(out)
    assert r["verdict"] == "A LARGER BATCH KEEPS PAYING"
    assert any("loss_last" in ln and "11 of 12" in ln for ln in r["reported"])


@pytest.mark.parametrize("kw,want", [
    ({"gc": False}, "VOID"), ({"r_equal": False}, "VOID (REFERENCE NOT REPRODUCED)"),
    ({"h_equal": False}, "VOID (NOT REPRODUCIBLE)"),
    ({"hb_equal": False}, "VOID (NOT REPRODUCIBLE)"),
    ({"margin": 0.13}, "UNRESOLVED (ARM UNTRAINED)")])
def test_a_failed_gate_outranks_a_gain(tmp_path, kw, want):
    assert _run(tmp_path, gain=0.04, **kw)["verdict"] == want


@pytest.mark.parametrize("which", [0, 1])
def test_a_gate_r_search_mismatch_voids(tmp_path, which):
    out = write_world(tmp_path / "out")
    p = out / cells.r_search_name(*gater.search_picks()[which])
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "solved": rec["solved"] + 1}))
    assert agg.run_all(out)["verdict"] == "VOID (REFERENCE NOT REPRODUCED)"


@pytest.mark.parametrize("kw,match", [({"depth": 3}, "target_depth"), ({"batch": 222}, "batch"),
                                      ({"budget": 25}, "budget"), ({"sha_ok": False}, "sha")])
def test_a_record_with_the_wrong_depth_batch_budget_or_sha_is_refused(tmp_path, kw, match):
    """A D444 record trained at D's settings, a random cell at another budget, or one that
    searched another set than EXP-087's random set."""
    with pytest.raises(SystemExit, match=match):
        _run(tmp_path, **kw)


@pytest.mark.parametrize("name", [cells.search_name("D444-40k", 9, 4), cells.count_name(4),
                                  cells.h_train_name(6), cells.r_train_name(7)])
def test_every_exp091_record_must_come_from_one_checkout(tmp_path, name):
    p = write_world(tmp_path / "out") / name
    p.write_text(json.dumps({**json.loads(p.read_text()), "git_commit": "other"}))
    with pytest.raises(SystemExit, match="more than one checkout"):
        agg.run_all(p.parent)


@pytest.mark.parametrize("equal,code", [(True, 0), (False, 1)])
def test_aggregate_gate_r_mode_exits_on_a_mismatch(tmp_path, equal, code):
    out = write_world(tmp_path / "out")
    if not equal:
        p = out / cells.r_search_name(*gater.search_picks()[0])
        rec = json.loads(p.read_text())
        p.write_text(json.dumps({**rec, "solved": rec["solved"] + 1}))
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    r = subprocess.run([sys.executable, str(EXP / "aggregate.py"), "--gate-r", "--out-dir",
                        str(out)], env=env, capture_output=True, text=True, timeout=240)
    assert r.returncode == code, r.stdout + r.stderr[-1500:]
    assert "GATE R" in r.stdout


# ---------------------------------------------------------------- Chain, status and watcher


# Windows has a bash (Git) that cannot run the Linux stubs; the watcher only runs on the VPS,
# and the laptop's check stage runs this file (EXP-087's first launch stopped on this, 38e71e7).
_NO_BASH = sys.platform == "win32" or shutil.which("bash") is None
needs_bash = pytest.mark.skipif(_NO_BASH, reason="the watcher is a VPS bash script")


def _chain():
    return (EXP / "chain091.ps1").read_text()


def _block(text, start, end):
    return text[text.index(f'"{start}" {{'):text.index(f'"{end}" {{')]


def test_chain_has_every_stage_in_spec_order():
    """A stage missing or out of order: training before Gate R or the timing pre-flight, or the
    count before the training it compares with."""
    text = _chain()
    want = ["check", "gatec", "gater", "preflight", "gaters", "gaterchk", "train", "count",
            "search", "gateha", "gatehb", "aggregate"]
    order = re.search(r'\$order = @\(([^)]*)\)', text).group(1)
    assert [s.strip().strip('"') for s in order.split(",")] == want
    assert re.search(r'ValidateSet\(([^)]*)\)', text).group(1).replace('"', "").split(",") == want
    assert re.findall(r'^        "(\w+)" \{', text, re.M) == want
    stages = re.findall(r'(?:Stage|Inline) "(\w+)" "([\w.]+)" @\(([^)]*)\)', text)
    assert [(s, f) for s, f, _ in stages] == [
        ("gatec", "gatec.py"), ("gater", "gater.py"), ("preflight", "preflight.py"),
        ("gaters", "gater.py"), ("gaterchk", "aggregate.py"), ("train", "train.py"),
        ("count", "count.py"), ("search", "evaluate.py"), ("gateha", "gateh.py"),
        ("gatehb", "gateh.py")]
    argv = {s: a for s, _, a in stages}
    assert '"--part", "train"' in argv["gater"] and '"--part", "search"' in argv["gaters"]
    assert '"--part", "a"' in argv["gateha"] and '"--part", "b"' in argv["gatehb"]
    assert argv["train"] == '"--device", "cpu", "--workers", "4"'
    assert argv["search"] == '"--device", "cpu", "--workers", "12"'
    assert argv["count"] == '"--workers", "4"'  # count.py takes no --device


def test_chain_runs_on_the_laptop_cpu():
    text = _chain()
    assert "cuda" not in text.lower()
    assert "C:\\Users\\mlgbr\\Desktop\\Projects\\neuromorphic-nn-snn-research-project" in text
    assert "test_exp091.py" in text and "test_value_iteration.py" in text
    assert "verdict091.txt" in text and "chain091.log" in text and "090" not in text


def test_the_chain_pauses_before_each_stage_and_during_training_without_a_stop():
    """A pause that exits 1 or logs STOP reads as a crash or a deliberate stop to the watcher;
    a check after the stage switch would run one more stage (8 h of search) first."""
    text = _chain()
    loop = text[text.index("foreach ($s in $order)"):]
    before = 'if (Test-Path $pause) { Say "PAUSED before stage $s;'
    assert before in loop and loop.index(before) < loop.index("switch ($s)")
    stage = text.split("function Stage")[1].split("\n}\n")[0]
    during = next(ln for ln in stage.splitlines() if "PAUSED during" in ln)
    assert "$code -eq 3" in during and "Test-Path $pause" in during
    assert stage.index("PAUSED during") < stage.index("STOP: stage")
    for line in text.splitlines():
        if 'Say "PAUSED' in line:
            assert line.rstrip().endswith("exit 0 }") and "STOP" not in line


def test_resume_leaves_the_pause_in_place_while_the_run_is_still_stopping():
    """Review Important 1: removing the file while workers are still stopping strands the seeds
    that already paused, and the remaining ones train on alone for hours."""
    pause, resume = ((EXP / f"{n}091.ps1").read_text() for n in ("pause", "resume"))
    assert "Set-Content -Path $f" in pause and "Stop-Process" not in pause
    guard = next(ln for ln in resume.splitlines() if ln.startswith("if (($c -gt 0) -or ($n -gt 0))"))
    assert guard.rstrip().endswith("exit 1 }")
    assert resume.index(guard) < resume.index("Remove-Item $f") < resume.index('"launch091.ps1"')


def test_launch_refuses_a_second_chain():
    """The watcher and resume091.ps1 launching together would run two chains on one checkpoint."""
    text = (EXP / "launch091.ps1").read_text()
    guard = next(ln for ln in text.splitlines() if ln.startswith("if ($c -gt 0)"))
    assert "exit 0" in guard and text.index(guard) < text.index("Invoke-CimMethod")


def test_check_stops_on_records_from_another_commit(tmp_path):
    """Review Important 2: after a pull between launches, finished stages keep the old commit and
    the aggregator refuses the mix only days later. Runs the probe inside the chain's string."""
    block = _block(_chain(), "check", "gatec")
    assert 'Say "STOP: records from another commit' in block
    line = next(ln for ln in block.splitlines() if ln.strip().startswith("$mix"))
    code = line[line.index('"') + 1:line.rindex('"')].replace("$out", str(tmp_path))

    def probe():
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           timeout=60, cwd=REPO)
        assert r.returncode == 0, r.stderr
        return r.stdout
    head = count.g81._git_commit()
    assert probe() == ""
    _wj(tmp_path / cells.gatec_name(0), {"git_commit": head})
    assert probe() == ""
    _wj(tmp_path / cells.r_train_name(7), {"git_commit": "0000000"})
    assert probe() == cells.r_train_name(7)


def test_inline_returns_only_the_exit_code():
    """A PowerShell function returns all uncaptured output: an unsilenced Say inside Inline
    turns the caller's exit code into an array and every voiding gate reads as failed."""
    body = _chain().split("function Inline")[1].split("\n}\n")[0]
    says = [line for line in body.splitlines() if line.strip().startswith("Say ")]
    assert says and all(line.rstrip().endswith("| Out-Null") for line in says)


def test_check_requires_the_torch_version_and_every_input():
    """Gate R needs EXP-088's laptop-only D snapshots and the torch of its records; Gate C needs
    EXP-087's four laptop files; the claims need every D40k record."""
    block = _block(_chain(), "check", "gatec")
    assert "torch_version" in block and 'Say "STOP: torch' in block
    have = next(line for line in block.splitlines() if line.strip().startswith("$have"))
    for f in ("'judge.pt', 'jt.pt', 'opt.pt', 'state.json'", "'snap_u39751'", "exp087_randset_s",
              "exp088_J4V-D40k_{c}_s", "exp087_J4V-D32k_{c}_s", "('d9', 'd11', 'rand')",
              "range(12)"):
        assert f in have, f


def test_the_check_stages_input_probe_passes_on_the_tracked_files_names(tmp_path):
    """The probe is Python inside a PowerShell string: run it, against a tree with every name it
    needs and again with one file gone."""
    line = next(ln for ln in _chain().splitlines() if ln.strip().startswith("$have"))
    code = line[line.index('"') + 1:line.rindex('"')]
    e87, e88 = tmp_path / "e87", tmp_path / "e88"
    for s in range(12):
        for f in CKPT:
            _wj(c87.ckpt_dir(s, e87) / f, {})
        _wj(e87 / c87.set_name(s), {})
        _wj(c88.snap_dir(s, e88) / "state.json", {})
        _wj(c88.ckpt_dir(s, e88) / "judge.pt", {})
        for c in ("d9", "d11", "rand"):
            _wj(e88 / f"exp088_J4V-D40k_{c}_s{s}.json", {})
            _wj(e87 / f"exp087_J4V-D32k_{c}_s{s}.json", {})
    code = code.replace("$e87", str(e87)).replace("$e88", str(e88))

    def probe():
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              timeout=60).stdout
    assert probe() == "True"
    (c88.snap_dir(11, e88) / "state.json").unlink()
    assert probe() == "False"


def test_a_failed_gate_r_train_stops_the_chain_before_training():
    block = _block(_chain(), "gater", "preflight")
    assert "exp091_R_D_s" in block and "equal" in block
    assert 'Say "STOP: Gate R (train) failed' in block and "exit 1" in block
    assert all(cells.r_train_name(s).startswith("exp091_R_D_s") for s in gater.train_picks())


def test_a_slow_preflight_stops_and_asks_unless_michael_approved():
    """Spec section 10: above 13 s per update the chain stops and asks Michael; an approved slow
    run passes through an override file, never by rewriting the record."""
    block = _block(_chain(), "preflight", "gaters")
    assert "exp091_preflight.json" in block and "launch_ok" in block
    assert 'Say "STOP: pre-flight above 13 s per update' in block and "exit 1" in block
    assert "exp091_preflight_approved.txt" in block and "Test-Path" in block


def test_gate_r_search_is_compared_before_training():
    block = _block(_chain(), "gaterchk", "train")
    assert '"aggregate.py" @("--gate-r"' in block
    assert 'Say "STOP: Gate R (search) failed' in block and "exit 1" in block


def test_every_deliberate_stop_reads_as_one_to_the_watcher():
    stops = [m for m in re.findall(r'Say \(?"(STOP: [^"]*)"', _chain()) if "$name" not in m]
    for want in ("STOP: neuromorphic", "STOP: inputs", "STOP: torch", "STOP: tests failed",
                 "STOP: Gate C failed", "STOP: Gate R (train) failed",
                 "STOP: pre-flight above 13 s", "STOP: Gate R (search) failed",
                 "STOP: the aggregate"):
        assert any(s.startswith(want) for s in stops), want
    assert not any(re.search(r"STOP: stage .* failed", s) for s in stops)


def test_drivers_have_no_em_dashes_or_backticks_in_strings():
    for f in sorted(EXP.glob("*")):
        if f.suffix not in (".py", ".ps1", ".sh"):
            continue
        text = f.read_text()
        assert "\u2014" not in text, f.name
        if f.suffix == ".ps1":
            assert not re.search(r'"[^"\n]*`[^"\n]*"', text), f.name


def test_the_run_device_is_the_laptop_cpu_everywhere():
    for f in ("preflight.py", "train.py", "evaluate.py", "gateh.py", "gater.py"):
        assert 'ap.add_argument("--device", default=cells.DEVICE)' in (EXP / f).read_text(), f

def _watch(tmp_path, status, rounds, crashes=0, boot=None):
    """watch091.sh against a stub ssh answering `status` (None: unreachable) and recording each
    launch, and a stub push recording each message. State persists in tmp_path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    (bin_ / "ssh").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{tmp_path / "ssh.log"}"\n'
        f'case "$*" in *launch091*) echo launch >> "{log}"; exit 0;; esac\n'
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
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "WATCH091_SLEEP": "0",
           "WATCH091_ROUNDS": str(rounds), "WATCH091_STATE": str(state),
           "WATCH091_PUSH": str(bin_ / "push")}
    r = subprocess.run(["bash", str(EXP / "watch091.sh")], env=env, capture_output=True,
                       text=True, timeout=60)
    calls = log.read_text().split("\n") if log.exists() else []
    crashes = (state / "crashes").read_text().strip() if (state / "crashes").exists() else "0"
    return r.returncode, [c for c in calls if c], crashes


BOOT = "boot 2026-12-16 01:00:00"
DEAD = f"False|py 0|ch 0|T 3|S 0|H 0|pause False|{BOOT}|2026-12-16 02:00:00 STOP: stage train failed"


@needs_bash
def test_watcher_relaunches_a_crashed_chain_and_stops_after_three(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=5)
    assert code == 4 and crashes == "3"
    assert calls.count("launch") == 2 and calls[-1] == "push EXP-091: third crash, not relaunching"


@needs_bash
def test_watcher_never_relaunches_on_an_unreachable_laptop(tmp_path):
    code, calls, crashes = _watch(tmp_path, None, rounds=4)
    assert code == 5 and crashes == "0" and calls == ["push EXP-091: laptop unreachable"]


@needs_bash
def test_watcher_relaunches_after_a_reboot_without_counting_a_crash(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=1, boot="boot 2026-12-15 01:00:00")
    assert calls == ["launch"] and crashes == "0"


@needs_bash
def test_watcher_exits_on_a_verdict(tmp_path):
    code, calls, _ = _watch(tmp_path, f"True|py 0|ch 0|T 12|S 36|H 7|pause False|{BOOT}|chain done",
                            rounds=2)
    assert code == 0 and calls == ["push EXP-091: verdict ready"]


@needs_bash
def test_watcher_pushes_a_preflight_stop_without_relaunching(tmp_path):
    """The pre-flight stop asks Michael; relaunching it would loop on the same measurement."""
    status = (f"False|py 0|ch 0|T 0|S 0|H 2|pause False|{BOOT}|2026-12-16 01:30:00 STOP: pre-flight above "
              f"13 s per update (15.1), ask Michael; see exp091_preflight.json")
    code, calls, crashes = _watch(tmp_path, status, rounds=2)
    assert code == 3 and calls == ["push EXP-091: chain stopped"] and crashes == "0"


@needs_bash
def test_watcher_polls_the_laptop_exp091_checkout(tmp_path):
    _watch(tmp_path, f"False|py 4|ch 1|T 0|S 0|H 0|pause False|{BOOT}|stage train", rounds=1)
    sent = (tmp_path / "ssh.log").read_text()
    assert "experiments\\091_larger_batch\\status091.ps1" in sent

PAUSED = DEAD.replace("pause False", "pause True").split("|2026")[0] + \
    "|2026-12-23 09:00:00 PAUSED during stage train; run resume091.ps1 to continue"
SAFE = "push EXP-091: paused, safe to shut down"


@needs_bash
def test_watcher_leaves_a_paused_run_alone_and_pushes_once(tmp_path):
    """The pause mistaken for a crash: the watcher relaunches the run Michael just stopped, or
    counts crashes until it gives up. The state persists, so later timer rounds stay quiet."""
    code, calls, crashes = _watch(tmp_path, PAUSED, rounds=5)
    assert code == 5 and crashes == "0" and calls == [SAFE]
    assert _watch(tmp_path, PAUSED, rounds=1)[1] == [SAFE]


@needs_bash
def test_watcher_does_not_say_safe_while_workers_still_run(tmp_path):
    """"Safe to shut down" before the workers reach a checkpoint would cost their work."""
    for left in ("py 3|ch 1", "py 0|ch 1", "py 1|ch 0"):
        _, calls, crashes = _watch(tmp_path / left[3], PAUSED.replace("py 0|ch 0", left), rounds=2)
        assert calls == [] and crashes == "0", left


@needs_bash
def test_a_deliberate_stop_is_pushed_even_while_the_pause_file_exists(tmp_path):
    """A gate failure or a pre-flight question hidden behind "paused, safe to shut down"."""
    s = PAUSED.split("|2026")[0] + "|2026-12-23 09:00:00 STOP: Gate R (search) failed"
    code, calls, _ = _watch(tmp_path, s, rounds=1)
    assert code == 3 and calls == ["push EXP-091: chain stopped"]


@needs_bash
def test_watcher_ignores_a_reboot_while_paused_and_relaunches_after_resume(tmp_path):
    """Shut down, driven, booted: still paused, so no relaunch. Once the file is gone a dead
    chain is watched as before, and the next pause pushes again."""
    _, calls, crashes = _watch(tmp_path, PAUSED, rounds=1, boot="boot 2026-12-15 01:00:00")
    assert calls == [SAFE] and crashes == "0"
    _, calls, _ = _watch(tmp_path, DEAD, rounds=1)
    assert calls == [SAFE, "launch"]
    assert _watch(tmp_path, PAUSED, rounds=1)[1] == [SAFE, "launch", SAFE]


def test_status_counts_this_runs_records_and_the_pause_file():
    """The watcher matches "|py 0|ch 0|" and "|pause True|" in this line. -Filter knows only *
    and ?, so a [HR] class in it matches nothing on Windows."""
    text = (EXP / "status091.ps1").read_text()
    assert "091_larger_batch\\outputs" in text and "verdict091.txt" in text
    assert '"exp091_D444_u40000_s*.json"' in text and '"exp091_J4V-*.json"' in text
    assert '"exp091_Hb_*.json"' in text and '"exp091_?_*.json"' in text
    assert not re.search(r'-Filter "[^"]*\[', text) and "090" not in text
    line = text.strip().splitlines()[-1]
    assert line.startswith('"$v|py $n|ch $c|') and "|pause $p|boot $b|$last" in line


def test_launch_starts_this_runs_chain():
    text = (EXP / "launch091.ps1").read_text()
    assert "091_larger_batch\\chain091.ps1" in text and "chain091.out" in text
    assert "090" not in text


# ---------------------------------------------------------------- Pre-flight on a relaunch


def test_preflight_refuses_an_arm_past_its_start(tworld):
    """After a reboot mid-training the chain relaunches from the top;
    timing an arm already past START + updates runs zero updates and records about 0 s."""
    src, _, out, _ = tworld
    st = cells.ckpt_dir(SEED, out) / "state.json"
    s = json.loads(st.read_text())
    st.write_text(json.dumps({**s, "update": START + 3}))
    with pytest.raises(SystemExit, match="not at its start"):
        preflight.time_one(SEED, "cpu", out, 2, src_root=src)


def test_preflight_keeps_an_existing_record(tmp_path):
    """A relaunch must not re-measure (or overwrite) the pre-flight;
    its first record, and so an approved slow launch, stands."""
    first = preflight.run("cpu", tmp_path, runner=lambda seeds, **k: {s: 18.0 for s in seeds})
    calls = []
    again = preflight.run("cpu", tmp_path,
                          runner=lambda seeds, **k: calls.append(1) or {s: 0.0 for s in seeds})
    assert calls == [] and again == first and again["launch_ok"] is False
