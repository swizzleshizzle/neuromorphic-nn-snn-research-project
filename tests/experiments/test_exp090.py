"""Tests for EXP-090 (EXP-087's arm D continued from 32,000 to 40,000 with two-move targets at
batch 50 on exactly EXP-089's D3 batches, against EXP-089's D3-40k and EXP-088's D40k). Each
docstring names the defect it catches."""

from __future__ import annotations

import importlib.util
import json
import random
from statistics import mean as st_mean
from pathlib import Path

import pytest

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move
from neuromorphic.training import value_iteration as vi

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "090_batch_separation"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One module instance for every EXP-090 driver, so a monkeypatched constant reaches them all.
agg = _load("exp090_aggregate", EXP / "aggregate.py")
preflight = agg.preflight
gateh = preflight.gateh
gater = gateh.gater
evaluate = gater.evaluate
train = evaluate.train
gatec = train.gatec
gatev = gatec.gatev
cells = gatev.cells
c88, c89 = cells.c88, cells.c89
t75tests = _load("test_exp075_helpers_90", REPO / "tests" / "experiments" / "test_exp075.py")

SEED = 12


# ------------------------------------------------------------------ Task 1: cells and Gate V


def test_constants_are_the_spec_values():
    """A constant drifted from spec section 2, 6 or 10, or the plan's Global Constraints."""
    assert (cells.START, cells.END) == (32000, 40000)
    assert cells.LEGS == (39751, 40000) and cells.RECORD_LEGS == (40000,)
    assert cells.SNAP_UPDATE == 39751 and cells.ARM == "D2s"
    assert (cells.TARGET_DEPTH, cells.BATCH, cells.D_BATCH) == (2, 50, 222)
    assert (cells.R_TARGET_DEPTH, cells.R_BATCH) == (3, 50)
    assert (cells.SYNC_EVERY, cells.PROBE_EVERY, cells.DRAWS) == (100, 250, 1)
    assert cells.JUDGES == ("D2s-40k", "D3-40k", "D40k") and cells.DEPTHS == (9, 11)
    assert (cells.BUDGET_DEPTH, cells.BUDGET) == (14, 31) and cells.SET_KINDS == ("rand",)
    assert cells.DECIDING_DEPTH == 9 and cells.CARRY_MIN == 0.015
    assert (cells.S_ALPHA, cells.T_ALPHA) == (0.0125, 0.00625)
    assert cells.S_ALPHA + 2 * cells.T_ALPHA == 0.025  # the family alpha, spec section 6
    assert (cells.PREFLIGHT_UPDATES, cells.PREFLIGHT_MAX_S) == (100, 2.5)
    assert cells.PREFLIGHT_SEEDS == (0, 1, 2, 3)
    assert cells.H_SEED == 90 and cells.DEVICE == "cpu" and list(cells.SEEDS) == list(range(12))
    assert cells.OUT == EXP / "outputs"
    assert cells.E89_OUT == REPO / "experiments" / "089_three_move_targets" / "outputs"
    assert cells.E88_OUT == REPO / "experiments" / "088_two_move_40k" / "outputs"
    assert cells.E87_OUT == REPO / "experiments" / "087_two_move_longer" / "outputs"
    sched = cells.max_len_schedule()
    assert {sched(u) for u in range(cells.START, cells.END)} == {30}
    # D2s's batch and schedule are D3's own (EXP-089's cells), which "D3's batches" needs.
    assert cells.BATCH == c89.BATCH and cells.SCHEDULE_LABEL == c89.SCHEDULE_LABEL


def test_names():
    """A record name collided with EXP-089's or drifted from the plan."""
    assert cells.gatec_name(3) == "exp090_gatec_s3.json"
    assert cells.record_name(40000, 3) == "exp090_D2s_u40000_s3.json"
    assert cells.search_name("D2s-40k", 9, 3) == "exp090_J4V-D2s-40k_d9_s3.json"
    assert cells.set_cell_name("D2s-40k", "rand", 3) == "exp090_J4V-D2s-40k_rand_s3.json"
    assert cells.gatev_name(3) == "exp090_gatev_s3.json"
    assert cells.GATE_V40_NAME == "exp090_gatev40.json"
    assert cells.h_search_name("d9", 3) == "exp090_H_J4V-D2s-40k_d9_s3.json"
    assert cells.h_train_name(3) == "exp090_Hb_D2s_s3.json"
    assert cells.r_train_name(3) == "exp090_R_D3_s3.json"
    assert cells.r_search_name("D3-40k", 3) == "exp090_R_J4V-D3-40k_d9_s3.json"
    assert cells.r_search_name("D40k", 3) == "exp090_R_J4V-D40k_d9_s3.json"
    assert cells.PREFLIGHT_NAME == "exp090_preflight.json"


def test_judges_read_their_own_roots():
    """A reference read from the wrong experiment would compare an arm with itself."""
    assert cells.judge_root("D2s-40k") == EXP / "outputs" / "arm_D2s"
    assert cells.judge_root("D3-40k") == cells.E89_OUT / "arm_D3"
    assert cells.judge_root("D40k") == cells.E88_OUT / "arm_D"
    assert cells.ckpt_dir(3) == EXP / "outputs" / "arm_D2s" / "judge_X_s3"
    assert cells.snap_dir(3).name == "snap_u39751"
    assert {cells.judge_updates(j) for j in cells.JUDGES} == {40000}
    with pytest.raises(ValueError):
        cells.judge_root("D32k")


def _probe():
    return [(apply_move(SOLVED, 0), 1), (apply_move(apply_move(SOLVED, 1), 3), 2)]


def _rs(rng):
    return gatev._rstate(rng)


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
    kept, end, n_distinct = gatev.replay_leg(start, 5, 4, sched, excl, start_update=0)
    assert kept == drawn and len(kept) == 20
    assert end == json.loads((tmp_path / "ck" / "state.json").read_text())["random_state"]
    assert n_distinct == len(set(drawn))


def test_the_walk_stream_ignores_the_target_depth(tmp_path, monkeypatch):
    """The spec's premise: at the same batch, two-move and three-move training draw the same
    batches and end at the same random state. Fails if a target draws on the walk rng."""
    t75tests._fake_encoder(tmp_path, "X", SEED)
    ends, drawn = {}, {}
    real = vi.random_walk_states
    for depth in (2, 3):
        seen = []

        def spy(n, ml, rng, *a, **k):
            out = real(n, ml, rng, *a, **k)
            seen.extend(out)
            return out
        monkeypatch.setattr(vi, "random_walk_states", spy)
        judge = cells.c75.make_judge(SEED, "X", tmp_path)
        ck = tmp_path / f"ck{depth}"
        vi.train_judge(judge, "W", n_updates=3, batch=2, max_len=5, n_actions=N_ACTIONS,
                       exclude=set(), probe=_probe(), seed=SEED, sync_every=1, probe_every=1,
                       draws=1, ckpt_dir=ck, log=lambda m: None, target_depth=depth)
        ends[depth] = json.loads((ck / "state.json").read_text())["random_state"]
        drawn[depth] = seen
    assert drawn[2] == drawn[3] and len(drawn[2]) == 6 and ends[2] == ends[3]


@pytest.fixture
def tiny(monkeypatch):
    """An 8-update leg at batch 5 from a fixed start state with the real 30-move schedule; D3's
    end is the batch-5 replay's end."""
    monkeypatch.setattr(cells, "END", cells.START + 8)
    monkeypatch.setattr(cells, "BATCH", 5)
    start = _rs(random.Random(SEED))
    _, d3_end, _ = gatev.replay_leg(start, 8, 5, 30, set())
    return start, d3_end


def test_gate_v_passes_in_a_consistent_world(tiny):
    """Guards the failure tests below against passing because predict always fails."""
    start, d3_end = tiny
    r = gatev.predict(SEED, start_state=start, d3_end_state=d3_end, exclude=set())
    assert r["pass"] and r["d3_end_ok"] and r["pred_u40000"] == d3_end
    assert r["n_d2s_states"] == 40 and r["start_update"] == cells.START and r["batch"] == 5
    assert 0 < r["n_distinct"] <= 40


def test_gate_v_fails_when_d3_ended_elsewhere(tiny):
    start, _ = tiny
    r = gatev.predict(SEED, start_state=start, d3_end_state=_rs(random.Random(SEED + 1)),
                      exclude=set())
    assert r["d3_end_ok"] is False and r["pass"] is False


def test_gate_v_fails_at_a_larger_batch(tiny):
    """The gate can fail: a replay at a larger batch (22 here for 5, as D's 222 for 50) does not
    end where D3's stream did."""
    start, d3_end = tiny
    r = gatev.predict(SEED, start_state=start, d3_end_state=d3_end, exclude=set(), batch=22)
    assert r["pass"] is False


def test_gate_v_fails_when_the_walks_draw_per_batch(tiny, monkeypatch):
    """A walk function that draws on the rng per batch is not train_judge's stream."""
    real = vi.random_walk_states

    def per_batch(n, ml, rng, *a, **k):
        rng.random()
        return real(n, ml, rng, *a, **k)

    monkeypatch.setattr(gatev, "WALK", per_batch)
    start, d3_end = tiny
    assert gatev.predict(SEED, start_state=start, d3_end_state=d3_end,
                         exclude=set())["pass"] is False


def test_d3_end_reads_exp089s_tracked_state_at_40000(tmp_path, monkeypatch):
    """Gate V's reference must be D3's own 40,000 state.json, and a D3 not at 40,000 refuses."""
    ck = c89.ckpt_dir(3, tmp_path)
    ck.mkdir(parents=True)
    (ck / "state.json").write_text(json.dumps({"update": 40000, "random_state": [3, [1], None]}))
    assert gatev.d3_end(3, tmp_path) == [3, [1], None]
    (ck / "state.json").write_text(json.dumps({"update": 39751, "random_state": [3, [1], None]}))
    with pytest.raises(SystemExit, match="not 40000"):
        gatev.d3_end(3, tmp_path)


def test_d3_end_is_real_for_every_seed():
    """The tracked EXP-089 files hold 12 D3 states at 40,000 (catches a pull that lost them)."""
    for s in cells.SEEDS:
        assert len(gatev.d3_end(s)[1]) == 625


def _v40_world(out, bad_seed=None, update=40000, pre_pass=True):
    for s in cells.SEEDS:
        rs = [3, [s, 1, 2], None]
        st = {"update": update if s == bad_seed else 40000,
              "random_state": [3, [9, 9, 9], None] if (s == bad_seed and update == 40000) else rs}
        ck = cells.ckpt_dir(s, out)
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "state.json").write_text(json.dumps(st))
        (out / cells.gatev_name(s)).write_text(json.dumps(
            {"seed": s, "pred_u40000": rs, "pass": pre_pass}))


def test_check40_passes_on_equal(tmp_path):
    """Guards the failure cases against passing because check40 always fails."""
    _v40_world(tmp_path)
    r = gatev.check40(tmp_path)
    assert r["pass"] and json.loads((tmp_path / cells.GATE_V40_NAME).read_text())["pass"]


@pytest.mark.parametrize("bad", ["state", "update", "pre"])
def test_check40_fails_on_a_different_random_state_update_or_failed_prediction(tmp_path, bad):
    """D2s trained on another stream, stopped short of 40,000, or a prediction that failed."""
    if bad == "state":
        _v40_world(tmp_path, bad_seed=4)
    elif bad == "update":
        _v40_world(tmp_path, bad_seed=4, update=39751)
    else:
        _v40_world(tmp_path, pre_pass=False)
    r = gatev.check40(tmp_path, write=False)
    assert r["pass"] is False
    if bad != "pre":
        assert r["per_seed"]["4"] is False and r["per_seed"]["3"] is True


# ---------------------------------------------- Task 2: Gate C, training legs, search cells

import hashlib  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

t86 = train.t86
c87 = cells.c87
assert gatec.cells is cells and gatec.gatev is gatev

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
    encoder; an empty EXP-090 out dir. O's ramp sits before START."""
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
    """D2s starts from something other than EXP-087's arm D at 32,000 (all four files)."""
    rec = _gc(world)
    _, e87, out, _ = world
    src, dst = c87.ckpt_dir(SEED, e87), cells.ckpt_dir(SEED, out)
    assert dst.parent.name == "arm_D2s"
    for f in CKPT:
        assert (dst / f).read_bytes() == (src / f).read_bytes(), f
        assert rec["source_sha256"][f] == _sha(src / f)
    assert rec["pass"] is True and gatec.passed(SEED, out)
    assert rec["continued_from"] == {"experiment": "EXP-087 arm D", "update": START}


def test_gate_c_fails_when_the_copy_differs_from_the_commit(world):
    """A laptop judge.pt that drifted from the tracked one would start D2s elsewhere than D40k."""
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
    """A seed with no target network or optimizer on the laptop starts D2s half-fresh."""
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


def test_legs_record_depth_2_batch_50_and_snapshot(tworld, monkeypatch):
    """D2s trained with three-move targets or D's batch, a snapshot leg writing a record, a missing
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
    assert seen == [(START, 4, 2, 50), (4, 5, 2, 50)]
    assert [r["n_updates"] for r in recs] == [5]
    assert not (out / cells.record_name(4, SEED)).exists()
    for f in CKPT:
        assert (cells.snap_dir(SEED, out) / f).exists(), f
    assert json.loads((cells.snap_dir(SEED, out) / "state.json").read_text())["update"] == 4
    r = recs[-1]
    assert r["arm"] == "D2s" and r["target_depth"] == 2 and r["batch"] == 50
    assert r["continued_from"] == {"experiment": "EXP-087 arm D", "update": START}
    for k in ("s_per_update", "n_exclude", "n_probe", "encoder_drift", "gate_l", "git_commit",
              "loss_last", "device", "torch_version"):
        assert k in r, k
    assert train.run(SEED, "cpu", out, src_root=src) == []  # a rerun skips finished legs


def test_run_refuses_without_gate_c(world):
    src, _, out, _ = world
    with pytest.raises(SystemExit, match="no passing Gate C"):
        train.run(SEED, "cpu", out, batch=TBATCH, src_root=src)


S1 = apply_move(SOLVED, 0)                       # distance 1
S2 = apply_move(apply_move(SOLVED, 1), 3)        # distance 2
sets88 = gatec.gatec88.sets_mod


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
    D; D2s at 40,000 in this run's out dir."""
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
    r = evaluate.run_fixed("D2s-40k", 11, 3, "cpu", out)
    assert (seen["mode"], seen["k"], seen["k_goal"], seen["no_revisit"]) == ("C", 4, 4, True)
    assert seen["depth"] == 11 and seen["cell_depth"] == 11
    assert (seen["root"], seen["req"]) == (cells.arm_root(out), 40000)
    assert r["set"] == "fixed" and r["budget"] == 25 and r["judge_updates"] == 40000
    assert r["arm"] == "J4V-D2s-40k" and r["judge"] == "D2s-40k"
    on_disk = json.loads((out / cells.search_name("D2s-40k", 11, 3)).read_text())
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
    r = evaluate.run_set("D2s-40k", "rand", 3, "cpu", out)
    assert seen["depth"] == 14 and seen["cell_depth"] == 9 and seen["states"] == [S1, S2, S1]
    assert seen["generator"].initial_seed() == 77 and seen["rng_seed"] == 77
    assert r["set"] == "random" and r["budget"] == 31 and r["depth"] is None
    assert r["set_sha256"] == sets88.sets_sha([S1, S2, S1])
    assert r["per_state_steps"] == [1, None, 1] and r["solved"] == 2


def test_d3_cells_read_exp089s_arm(ext, monkeypatch):
    """Gate R's D3-40k cell must load EXP-089's judge, not this run's."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, _, out = ext
    e89 = out.parent / "e89"
    monkeypatch.setattr(cells, "E89_OUT", e89)
    _judge_state(cells.c89.arm_root(e89), 3, 40000)
    evaluate.run_fixed("D3-40k", 9, 3, "cpu", out, name="x.json")
    assert (seen["root"], seen["req"]) == (cells.c89.arm_root(e89), 40000)


def test_only_random_set_cells_exist(ext, monkeypatch):
    """A U or K cell would search sets the spec dropped (section 9)."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, _, out = ext
    for kind in ("U", "K", "X"):
        with pytest.raises(SystemExit, match="kind"):
            evaluate.run_set("D2s-40k", kind, 3, "cpu", out)


def test_search_pending_is_the_36_cells_long_first_and_skips_finished(tmp_path):
    """The pool starts the short depth-9 cells first, reruns a finished cell, or schedules a
    cell the spec does not (any reference cell: they are reused)."""
    (tmp_path / cells.set_cell_name("D2s-40k", "rand", 0)).write_text("{}")
    (tmp_path / cells.search_name("D2s-40k", 9, 5)).write_text("{}")
    jobs = evaluate.pending(tmp_path)
    assert len(jobs) == 36 - 2
    kinds = [j[0] for j in jobs]
    assert kinds == sorted(kinds, key=["set", "fixed"].index)
    assert [j[2] for j in jobs if j[0] == "fixed"] == [11] * 12 + [9] * 11
    assert {(j[1], j[2]) for j in jobs if j[0] == "set"} == {("D2s-40k", "rand")}
    assert {j[1] for j in jobs} == {"D2s-40k"}
    assert ("set", "D2s-40k", "rand", 0) not in jobs and ("fixed", "D2s-40k", 9, 5) not in jobs


def _driver(tmp_path, script, *argv):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, "-u", str(EXP / script), "--device", "cpu",
                           "--out-dir", str(tmp_path), *argv], env=env, capture_output=True,
                          text=True, timeout=240)


def test_search_workers_run_each_cell_in_a_spawned_process(tmp_path):
    """The search pool is not forced to spawn, or a worker cannot pickle its job."""
    r = _driver(tmp_path, "evaluate.py", "--workers", "2")
    assert "36 cells, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


def test_train_workers_run_each_seed_in_a_spawned_process(tmp_path):
    r = _driver(tmp_path, "train.py", "--workers", "2")
    assert "12 seeds, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


# --------------------------------------------------- Task 3: Gates R and H, timing pre-flight

import torch  # noqa: E402

assert gater.evaluate is evaluate and preflight.cells is cells

# Computed once from random.Random(90 + k).sample(range(12), n) on 2026-12-19 and pinned.
GATE_R_TRAIN = [6, 8]
GATE_R_SEARCH = [("D3-40k", 7), ("D40k", 9)]
GATE_H_SEARCH = [3]
GATE_H_TRAIN = [1, 9]


def test_picks_are_fixed_and_distinct():
    """A pick that moves between runs, or a gate that replays one seed twice."""
    assert gater.train_picks() == GATE_R_TRAIN
    assert gater.search_picks() == GATE_R_SEARCH
    assert gateh.search_picks() == GATE_H_SEARCH
    assert gateh.train_picks() == GATE_H_TRAIN
    for picks in (GATE_R_TRAIN, GATE_H_TRAIN, [s for _, s in GATE_R_SEARCH]):
        assert len(set(picks)) == 2


class _J:
    def __init__(self, v):
        self.v = v

    def state_dict(self):
        return {"w": torch.tensor([self.v])}


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_r_train_replays_exp089s_d3_at_depth_3_batch_50(tmp_path, monkeypatch, v, want):
    """Gate R (train) replays with D2s's depth 2 (this run's cells value), from the wrong
    snapshot or to the wrong update, or reports a replay that differs as equal."""
    e89 = tmp_path / "e89"
    for s in gater.train_picks():
        snap = c89.snap_dir(s, e89)
        snap.mkdir(parents=True)
        (snap / "state.json").write_text(json.dumps({"update": 39751, "seed": s}))
        torch.save({"w": torch.tensor([1.0])}, c89.ckpt_dir(s, e89) / "judge.pt")
    monkeypatch.setattr(gatec, "sets", lambda s: (set(), ["p"], None))
    seen = []

    def fake_train_to(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["seed"], n,
                     k["target_depth"], k["batch"]))
        return _J(v), {}
    monkeypatch.setattr(gater.t86, "train_to", fake_train_to)
    gater.run_train("cpu", tmp_path / "out", e89_out=e89)
    assert seen == [(s, 40000, 3, 50) for s in GATE_R_TRAIN]
    for s in GATE_R_TRAIN:
        rec = json.loads((tmp_path / "out" / cells.r_train_name(s)).read_text())
        assert rec["equal"] is want and (rec["target_depth"], rec["batch"]) == (3, 50)


def test_gate_r_search_runs_both_references_at_depth_9_into_its_own_records(tmp_path,
                                                                            monkeypatch):
    """Gate R (search) overwrites a tracked record, evaluates the wrong judge or depth, or runs
    without the record it must match."""
    e88, e89 = tmp_path / "e88", tmp_path / "e89"
    e88.mkdir()
    e89.mkdir()
    monkeypatch.setattr(cells, "E88_OUT", e88)
    monkeypatch.setattr(cells, "E89_OUT", e89)
    seen = []
    monkeypatch.setattr(evaluate, "run_fixed", lambda judge, d, s, device, out, name:
                        seen.append((judge, d, s, name)))
    with pytest.raises(SystemExit, match="missing"):
        gater.run_search("cpu", tmp_path / "out")
    (_, s1), (_, s2) = GATE_R_SEARCH
    (e89 / c89.search_name("D3-40k", 9, s1)).write_text("{}")
    with pytest.raises(SystemExit, match="missing"):
        gater.run_search("cpu", tmp_path / "out")
    (e88 / c88.search_name("D40k", 9, s2)).write_text("{}")
    gater.run_search("cpu", tmp_path / "out")
    assert seen == [("D3-40k", 9, s1, cells.r_search_name("D3-40k", s1)),
                    ("D40k", 9, s2, cells.r_search_name("D40k", s2))]
    assert gater.source("D3-40k", s1).name == "exp089_J4V-D3-40k_d9_s7.json"
    assert gater.source("D40k", s2).name == "exp088_J4V-D40k_d9_s9.json"


def test_gate_h_a_replays_one_d2s_depth_9_cell(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(evaluate, "run_fixed", lambda judge, d, s, device, out, name:
                        seen.append((judge, d, s, name)))
    with pytest.raises(SystemExit, match="missing"):
        gateh.run_a("cpu", tmp_path)
    (s1,) = GATE_H_SEARCH
    (tmp_path / cells.search_name("D2s-40k", 9, s1)).write_text("{}")
    gateh.run_a("cpu", tmp_path)
    assert seen == [("D2s-40k", 9, s1, cells.h_search_name("d9", s1))]


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_h_b_replays_from_39751_at_depth_2_batch_50(tmp_path, monkeypatch, v, want):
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
    assert seen == [(39751, 40000, 2, 50)] * 2
    for s in gateh.train_picks():
        assert json.loads((tmp_path / cells.h_train_name(s)).read_text())["equal"] is want


@pytest.mark.parametrize("s0,ok", [(2.4, True), (2.5, True), (2.6, False)])
def test_preflight_launch_ok_follows_seed_0_against_2_5(tmp_path, s0, ok):
    """A pre-flight that gates on another seed, another threshold, or the wrong side of it
    (spec section 10: above 2.5 s per update stops)."""
    times = {0: s0, 1: 9.0, 2: 1.0, 3: 1.0}
    seen = []
    r = preflight.run("cpu", tmp_path, runner=lambda seeds, **k: seen.append((seeds, k)) or
                      {s: times[s] for s in seeds})
    assert seen[0][0] == [0, 1, 2, 3] and seen[0][1]["updates"] == 100
    assert r["s_per_update"] == s0 and r["launch_ok"] is ok and r["max_s"] == 2.5
    assert r["others"] == {"1": 9.0, "2": 1.0, "3": 1.0} and r["updates"] == 100
    assert json.loads((tmp_path / cells.PREFLIGHT_NAME).read_text()) == r


def test_preflight_never_touches_the_arm_folder(tworld, monkeypatch):
    """The pre-flight trains from the copied start, at D2s's depth 2 and batch 50. Run in place
    it would advance D2s's checkpoint by 100 updates before training starts."""
    src, _, out, _ = tworld
    before = _tree(cells.ckpt_dir(SEED, out))
    real = t86.train_to
    seen = []

    def spy(ck, seed, device, n, **k):
        seen.append((n, k["target_depth"], k["batch"]))
        return real(ck, seed, device, n, **{**k, "batch": TBATCH})
    monkeypatch.setattr(preflight.t86, "train_to", spy)
    v = preflight.time_one(SEED, "cpu", out, 2, src_root=src)
    assert seen == [(START + 2, 2, 50)] and v > 0
    assert _tree(cells.ckpt_dir(SEED, out)) == before
    assert json.loads((cells.ckpt_dir(SEED, out) / "state.json").read_text())["update"] == START


# ---------------------------------------------------------------- Task 4: aggregator

assert agg.cells is cells
SEEDS = list(cells.SEEDS)
COMMIT = "c090"
E88_OUT = REPO / "experiments" / "088_two_move_40k" / "outputs"
E89_OUT = REPO / "experiments" / "089_three_move_targets" / "outputs"


def _e88(name):
    return json.loads((E88_OUT / name).read_text())


def _e89(name):
    return json.loads((E89_OUT / name).read_text())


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


def write_world(out, *, t9=0.0, margin=0.40, jitter=True, gate_v=True, v40=True,
                r_equal=True, h_equal=True, gc=True, depth=2, batch=50, budget=31, sha_ok=True):
    """Every EXP-090 record for 12 seeds, against EXP-089's and EXP-088's real tracked records.
    D2s-40k sits t9 above D3-40k at every depth and on random cubes (so T is about t9 and S is
    EXP-089's real gap minus t9). With jitter, the per-seed values vary by +-1 state so the
    sign-flip p is not degenerate."""
    for s in SEEDS:
        j = (s % 3 - 1) if jitter else 0
        _wj(out / cells.gatec_name(s), {"seed": s, "pass": gc, "git_commit": COMMIT})
        rs = [3, [s, 7], None]
        _wj(out / cells.gatev_name(s), {
            "seed": s, "pass": gate_v, "d3_end_ok": gate_v, "pred_u40000": rs,
            "n_d2s_states": 400000, "n_distinct": 277000, "git_commit": COMMIT})
        _wj(cells.ckpt_dir(s, out) / "state.json",
            {"update": 40000, "random_state": rs if v40 else [3, [s, 8], None]})
        base = _e89(c89.record_name(40000, s))
        _wj(out / cells.record_name(40000, s), {
            **base, "arm": "D2s", "target_depth": depth, "batch": batch, "n_updates": 40000,
            "gate_l": {**base["gate_l"], "margin": margin}, "git_commit": COMMIT})
        for d in (11, 9):
            ref = _e89(c89.search_name("D3-40k", d, s))["solved"]
            n = min(200, max(0, ref + round(t9 * 200) + j))
            _wj(out / cells.search_name("D2s-40k", d, s),
                _cell("D2s-40k", s, n, depth=d, set="fixed", budget=2 * d + 3))
        src = _e89(c89.set_cell_name("D3-40k", "rand", s))
        n = min(200, max(0, src["solved"] + round(t9 * 200) + j))
        _wj(out / cells.set_cell_name("D2s-40k", "rand", s), _cell(
            "D2s-40k", s, n, depth=None, set="random", budget=budget,
            per_state_steps=_steps(n), distances=src["distances"],
            set_sha256=src["set_sha256"] if sha_ok else "nope"))
    for s in gater.train_picks():
        _wj(out / cells.r_train_name(s), {"arm": "D3", "seed": s, "device": "cpu",
                                          "target_depth": 3, "batch": 50, "equal": r_equal,
                                          "git_commit": COMMIT})
    for judge, s in gater.search_picks():
        src = json.loads(gater.source(judge, s).read_text())
        _wj(out / cells.r_search_name(judge, s), {**src, "git_commit": COMMIT, "wall_s": 1.0})
    for s in gateh.search_picks():
        src = json.loads((out / cells.search_name("D2s-40k", 9, s)).read_text())
        if not h_equal:
            src = {**src, "solved": src["solved"] + 1}
        _wj(out / cells.h_search_name("d9", s), src)
    for s in gateh.train_picks():
        _wj(out / cells.h_train_name(s), {"arm": "D2s", "seed": s, "device": "cpu",
                                          "equal": True, "git_commit": COMMIT})
    _wj(out / cells.PREFLIGHT_NAME, {"launch_ok": True, "s_per_update": 1.3,
                                      "git_commit": COMMIT})
    return out


def _run(tmp_path, **kw):
    return agg.run_all(write_world(tmp_path / "out", **kw))


V = "VERDICT: "


def test_verdict_has_every_row_of_spec_section_7():
    """A label drifted from the spec's table, or a row is missing or out of order."""
    ok = (True,) * 5
    f = agg.verdict
    assert f(False, *ok[1:], True, False, False) == "VOID"
    assert f(True, False, True, True, True, True, False, False) == \
        "VOID (REFERENCE NOT REPRODUCED)"
    assert f(True, True, False, True, True, True, False, False) == "VOID (NOT D3'S BATCHES)"
    assert f(True, True, True, False, True, True, False, False) == "VOID (NOT REPRODUCIBLE)"
    assert f(*ok[:4], False, True, False, False) == "UNRESOLVED (ARM UNTRAINED)"
    assert f(*ok, False, False, True) == "THREE-MOVE TARGETS HELP AT MATCHED STATES"
    assert f(*ok, True, False, False) == "THE SMALLER BATCH, NOT THE TARGET"
    assert f(*ok, False, True, False) == "THE THREE-MOVE TARGET, NOT THE SMALLER BATCH"
    assert f(*ok, True, True, False) == "BOTH THE TARGET AND THE SMALLER BATCH"
    assert f(*ok, False, False, False) == "UNRESOLVED (THE GAP SPLITS BELOW RESOLUTION)"


def test_t_reversed_outranks_s():
    """Spec section 7: rows apply top to bottom, so a D3 that beats D2s at matched states reads
    HELP even when the batch piece also carries."""
    assert agg.verdict(*(True,) * 5, True, False, True) == \
        "THREE-MOVE TARGETS HELP AT MATCHED STATES"


@pytest.mark.parametrize("m,p,alpha,want", [
    (0.015, 0.001, 0.0125, True), (0.0149, 0.001, 0.0125, False),
    (0.03, 0.0125, 0.0125, False), (0.03, 0.006, 0.00625, True),
    (0.03, 0.007, 0.00625, False)])
def test_carries_needs_both_the_mean_and_the_p(monkeypatch, m, p, alpha, want):
    """A piece carries at mean >= 0.015 (bar included) and p strictly below its alpha."""
    monkeypatch.setattr(agg, "one_sided_p", lambda d: p)
    c, got_p, got_m = agg.carries([m] * 12, alpha)
    assert c is want and got_p == p and got_m == pytest.approx(m)


def test_a_d2s_equal_to_d3_reads_the_smaller_batch(tmp_path):
    """D2s on D3's level: all of EXP-089's real depth-9 gap is the batch piece."""
    r = _run(tmp_path, t9=0.0)
    s, t = r["contrasts"]["S"], r["contrasts"]["T"]
    assert s[0] is True and s[2] == pytest.approx(0.0304, abs=0.002)
    assert t[0] is False and abs(t[2]) < 0.002
    assert r["verdict"] == "THE SMALLER BATCH, NOT THE TARGET"
    line = next(l for l in r["lines"] if l.startswith(V))
    assert line == V + r["verdict"]
    assert any("EXP-089's gap" in l and "+0.0304" in l for l in r["lines"])
    assert r["reported"] and any("distinct" in l for l in r["reported"])


def test_a_d2s_equal_to_d40k_reads_the_three_move_target(tmp_path):
    """D2s 0.03 above D3 (D40k's level): the target piece carries, the batch piece does not."""
    r = _run(tmp_path, t9=0.03)
    assert r["contrasts"]["T"][0] is True and r["contrasts"]["S"][0] is False
    assert r["verdict"] == "THE THREE-MOVE TARGET, NOT THE SMALLER BATCH"


def test_a_d2s_below_d3_reads_help_even_though_s_carries(tmp_path):
    """D3 0.03 above D2s at the same batches: three-move targets help at matched states, and
    the batch piece (now about 0.06) carries too; the earlier row wins."""
    r = _run(tmp_path, t9=-0.03)
    assert r["contrasts"]["T_reversed"][0] is True and r["contrasts"]["S"][0] is True
    assert r["verdict"] == "THREE-MOVE TARGETS HELP AT MATCHED STATES"


def test_the_references_are_read_from_their_own_experiments(tmp_path):
    """S reads D40k from EXP-088 and T reads D3-40k from EXP-089: the identity S + T equals
    EXP-089's published depth-9 gap (D40k 0.8250, D3-40k 0.7946)."""
    r = _run(tmp_path, t9=0.01)
    s, t = r["contrasts"]["S"][2], r["contrasts"]["T"][2]
    assert s + t == pytest.approx(0.8250 - 0.7946, abs=1e-3)


def test_each_contrast_uses_its_own_alpha_and_direction(tmp_path, monkeypatch):
    """S at 0.0125 on D40k minus D2s; T and T reversed at 0.00625 each, in opposite directions.
    A contrast at the family's 0.025, or a T tested one way only, would pass the world tests."""
    calls = []
    real = agg.carries
    monkeypatch.setattr(agg, "carries", lambda d, a: calls.append((list(d), a)) or real(d, a))
    _run(tmp_path, t9=0.01)
    assert [a for _, a in calls] == [0.0125, 0.00625, 0.00625]
    (s, _), (t, _), (trev, _) = calls
    assert trev == [-x for x in t] and st_mean(s) > 0.015 and st_mean(t) > 0


@pytest.mark.parametrize("kw", [{"gate_v": False}, {"v40": False}])
def test_a_failed_gate_v_voids(tmp_path, kw):
    assert _run(tmp_path, **kw)["verdict"] == "VOID (NOT D3'S BATCHES)"


def test_a_gate_r_mismatch_voids(tmp_path):
    assert _run(tmp_path, r_equal=False)["verdict"] == "VOID (REFERENCE NOT REPRODUCED)"


@pytest.mark.parametrize("which", [0, 1])
def test_a_gate_r_search_mismatch_voids(tmp_path, which):
    out = write_world(tmp_path / "out")
    judge, s = gater.search_picks()[which]
    p = out / cells.r_search_name(judge, s)
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "solved": rec["solved"] + 1}))
    assert agg.run_all(out)["verdict"] == "VOID (REFERENCE NOT REPRODUCED)"


def test_a_gate_h_mismatch_voids(tmp_path):
    assert _run(tmp_path, h_equal=False)["verdict"] == "VOID (NOT REPRODUCIBLE)"


def test_untrained_d2s_is_unresolved(tmp_path):
    assert _run(tmp_path, margin=0.10)["verdict"] == "UNRESOLVED (ARM UNTRAINED)"


def test_a_failed_gate_c_is_void(tmp_path):
    assert _run(tmp_path, gc=False)["verdict"] == "VOID"


@pytest.mark.parametrize("kw,match", [({"depth": 3}, "target_depth"), ({"batch": 222}, "batch"),
                                      ({"budget": 25}, "budget"), ({"sha_ok": False}, "sha")])
def test_a_record_with_the_wrong_depth_batch_budget_or_sha_is_refused(tmp_path, kw, match):
    """A D2s record trained at D3's or D's settings, a random cell at another budget, or one
    that searched another set than EXP-087's random set."""
    with pytest.raises(SystemExit, match=match):
        _run(tmp_path, **kw)


def test_every_exp090_record_must_come_from_one_checkout(tmp_path):
    out = write_world(tmp_path / "out")
    p = out / cells.search_name("D2s-40k", 9, 4)
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "git_commit": "other"}))
    with pytest.raises(SystemExit, match="more than one checkout"):
        agg.run_all(out)


# ---------------------------------------------------------------- Task 5: chain and watcher

import re  # noqa: E402

# Windows has a bash (Git) that cannot run the Linux stubs; the watcher only runs on the VPS,
# and the laptop's check stage runs this file (EXP-087's first launch stopped on this, 38e71e7).
_NO_BASH = sys.platform == "win32" or shutil.which("bash") is None
needs_bash = pytest.mark.skipif(_NO_BASH, reason="the watcher is a VPS bash script")


def _chain():
    return (EXP / "chain090.ps1").read_text()


def _block(text, start, end):
    return text[text.index(f'"{start}" {{'):text.index(f'"{end}" {{')]


def test_chain_has_every_stage_in_spec_order():
    """A stage missing or out of order: training before Gate R (train), Gate V or the timing
    pre-flight; the search before Gate V at 40,000; Gate R (search) after training."""
    text = _chain()
    order = re.search(r'\$order = @\(([^)]*)\)', text).group(1)
    assert [s.strip().strip('"') for s in order.split(",")] == [
        "check", "gatec", "gater", "gatev", "preflight", "gaters", "gaterchk", "train", "gatev40",
        "search", "gateha", "gatehb", "aggregate"]
    stages = re.findall(r'Stage "(\w+)" "([\w.]+)" @\(([^)]*)\)', text)
    assert [(s, f) for s, f, _ in stages] == [
        ("gater", "gater.py"), ("preflight", "preflight.py"), ("gaters", "gater.py"),
        ("train", "train.py"), ("search", "evaluate.py"), ("gateha", "gateh.py"),
        ("gatehb", "gateh.py")]
    inline = re.findall(r'Inline "(\w+)" "([\w.]+)" @\(([^)]*)\)', text)
    assert [(s, f) for s, f, _ in inline] == [
        ("gatec", "gatec.py"), ("gatev", "gatev.py"), ("gaterchk", "aggregate.py"),
        ("gatev40", "gatev.py")]
    assert '"--stage", "pre", "--workers", "4"' in inline[1][2]
    assert '"--stage", "post"' in inline[3][2]
    assert '"gater" "gater.py" @("--part", "train"' in text
    assert '"gaters" "gater.py" @("--part", "search"' in text


def test_chain_runs_on_the_laptop_cpu_with_4_4_and_12_workers():
    text = _chain()
    assert "cuda" not in text.lower()
    assert "C:\\Users\\mlgbr\\Desktop\\Projects\\neuromorphic-nn-snn-research-project" in text
    for s, f, argv in re.findall(r'Stage "(\w+)" "([\w.]+)" @\(([^)]*)\)', text):
        assert '"--device", "cpu"' in argv, s
    assert '"train" "train.py" @("--device", "cpu", "--workers", "4")' in text
    assert '"search" "evaluate.py" @("--device", "cpu", "--workers", "12")' in text
    assert "test_exp090.py" in text and "test_value_iteration.py" in text
    assert "verdict090.txt" in text and "chain090.log" in text


def test_inline_returns_only_the_exit_code():
    """A PowerShell function returns all uncaptured output: an unsilenced Say inside Inline
    turns the caller's exit code into an array and every voiding gate reads as failed."""
    body = _chain().split("function Inline")[1].split("\n}\n")[0]
    says = [line for line in body.splitlines() if line.strip().startswith("Say ")]
    assert says and all(line.rstrip().endswith("| Out-Null") for line in says)


def test_check_requires_the_torch_version_and_every_input():
    """Gate R needs EXP-089's laptop-only D3 snapshots and the same torch as the references'
    records; Gate C needs EXP-087's four laptop files; Gate V needs D3's tracked state.json; the
    claims need both references' depth-9 records."""
    block = _block(_chain(), "check", "gatec")
    assert "torch_version" in block and "exp088_J4V-D40k_d11_s0.json" in block
    assert 'Say "STOP: torch' in block
    have = next(line for line in block.splitlines() if line.strip().startswith("$have"))
    assert "'exp088_J4V-D40k_d11_s0.json').exists()" in have  # the torch check's input
    for f in ("'jt.pt'", "'opt.pt'", "'arm_D3'", "'snap_u39751'", "exp087_randset_s",
              "exp089_J4V-D3-40k_d9_s", "exp088_J4V-D40k_d9_s", "087_two_move_longer",
              "088_two_move_40k", "089_three_move_targets"):
        assert f in block, f


def test_a_failed_gate_r_train_stops_the_chain_before_training():
    block = _block(_chain(), "gater", "gatev")
    assert "exp090_R_D3_s" in block and "equal" in block
    assert 'Say "STOP: Gate R (train) failed' in block and "exit 1" in block
    assert all(cells.r_train_name(s).startswith("exp090_R_D3_s") for s in gater.train_picks())


def test_a_slow_preflight_stops_and_asks_before_training():
    """Spec section 10: above 2.5 s per update the chain stops and asks Michael."""
    block = _block(_chain(), "preflight", "gaters")
    assert "exp090_preflight.json" in block and "launch_ok" in block
    assert 'Say "STOP: pre-flight above 2.5 s per update' in block and "exit 1" in block


def _deliberate_stops(text):
    return [m for m in re.findall(r'Say \(?"(STOP: [^"]*)"', text) if "$name" not in m]


def test_every_deliberate_stop_reads_as_one_to_the_watcher():
    stops = _deliberate_stops(_chain())
    for want in ("STOP: neuromorphic", "STOP: inputs", "STOP: torch", "STOP: tests failed",
                 "STOP: Gate C failed", "STOP: Gate R (train) failed",
                 "STOP: Gate V failed before training", "STOP: pre-flight above 2.5 s",
                 "STOP: Gate V failed at 40,000", "STOP: Gate R (search) failed",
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
    """watch090.sh against a stub ssh answering `status` (None: unreachable) and recording each
    launch, and a stub push recording each message. State persists in tmp_path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    (bin_ / "ssh").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{tmp_path / "ssh.log"}"\n'
        f'case "$*" in *launch090*) echo launch >> "{log}"; exit 0;; esac\n'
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
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "WATCH090_SLEEP": "0",
           "WATCH090_ROUNDS": str(rounds), "WATCH090_STATE": str(state),
           "WATCH090_PUSH": str(bin_ / "push")}
    r = subprocess.run(["bash", str(EXP / "watch090.sh")], env=env, capture_output=True,
                       text=True, timeout=60)
    calls = log.read_text().split("\n") if log.exists() else []
    crashes = (state / "crashes").read_text().strip() if (state / "crashes").exists() else "0"
    return r.returncode, [c for c in calls if c], crashes


BOOT = "boot 2026-12-16 01:00:00"
DEAD = f"False|py 0|ch 0|T 3|S 0|H 0|{BOOT}|2026-12-16 02:00:00 STOP: stage train failed"


@needs_bash
def test_watcher_relaunches_a_crashed_chain_and_stops_after_three(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=5)
    assert code == 4 and crashes == "3"
    assert calls.count("launch") == 2 and calls[-1] == "push EXP-090: third crash, not relaunching"


@needs_bash
def test_watcher_never_relaunches_on_an_unreachable_laptop(tmp_path):
    code, calls, crashes = _watch(tmp_path, None, rounds=4)
    assert code == 5 and crashes == "0" and calls == ["push EXP-090: laptop unreachable"]


@needs_bash
def test_watcher_relaunches_after_a_reboot_without_counting_a_crash(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=1, boot="boot 2026-12-15 01:00:00")
    assert calls == ["launch"] and crashes == "0"


@needs_bash
def test_watcher_exits_on_a_verdict(tmp_path):
    code, calls, _ = _watch(tmp_path, f"True|py 0|ch 0|T 12|S 36|H 7|{BOOT}|chain done",
                            rounds=2)
    assert code == 0 and calls == ["push EXP-090: verdict ready"]


@needs_bash
def test_watcher_pushes_a_preflight_stop_without_relaunching(tmp_path):
    """The pre-flight stop asks Michael; relaunching it would loop on the same measurement."""
    status = (f"False|py 0|ch 0|T 0|S 0|H 2|{BOOT}|2026-12-16 01:30:00 STOP: pre-flight above "
              f"2.5 s per update (3.1), ask Michael; see exp090_preflight.json")
    code, calls, crashes = _watch(tmp_path, status, rounds=2)
    assert code == 3 and calls == ["push EXP-090: chain stopped"] and crashes == "0"


@needs_bash
def test_watcher_polls_the_laptop_exp090_checkout(tmp_path):
    _watch(tmp_path, f"False|py 4|ch 1|T 0|S 0|H 0|{BOOT}|stage train", rounds=1)
    sent = (tmp_path / "ssh.log").read_text()
    assert "experiments\\090_batch_separation\\status090.ps1" in sent


def test_status_counts_this_runs_records():
    text = (EXP / "status090.ps1").read_text()
    assert "090_batch_separation\\outputs" in text and "verdict090.txt" in text
    assert '"exp090_D2s_u40000_s*.json"' in text and '"exp090_J4V-*.json"' in text
    assert '"exp090_Hb_*.json"' in text and "chain090" in text
    assert "089" not in text


def test_launch_starts_this_runs_chain():
    text = (EXP / "launch090.ps1").read_text()
    assert "090_batch_separation\\chain090.ps1" in text and "chain090.out" in text
    assert "089" not in text


# ---------------------------------------------------------------- Final review fixes


def test_preflight_refuses_an_arm_past_its_start(tworld):
    """Final review Important 1: after a reboot mid-training the chain relaunches from the top;
    timing an arm already past START + updates runs zero updates and records about 0 s."""
    src, _, out, _ = tworld
    st = cells.ckpt_dir(SEED, out) / "state.json"
    s = json.loads(st.read_text())
    st.write_text(json.dumps({**s, "update": START + 3}))
    with pytest.raises(SystemExit, match="not at its start"):
        preflight.time_one(SEED, "cpu", out, 2, src_root=src)


def test_preflight_keeps_an_existing_record(tmp_path):
    """Final review Important 1: a relaunch must not re-measure (or overwrite) the pre-flight;
    its first record, and so an approved slow launch, stands."""
    first = preflight.run("cpu", tmp_path, runner=lambda seeds, **k: {s: 8.0 for s in seeds})
    calls = []
    again = preflight.run("cpu", tmp_path,
                          runner=lambda seeds, **k: calls.append(1) or {s: 0.0 for s in seeds})
    assert calls == [] and again == first and again["launch_ok"] is False


def test_a_slow_preflight_can_be_overridden_by_michael():
    """The STOP asks Michael; an approved slow run proceeds through an override file, never by
    rewriting the record."""
    block = _block(_chain(), "preflight", "gaters")
    assert "exp090_preflight_approved.txt" in block and "Test-Path" in block


def test_gate_r_search_is_compared_before_training():
    """Final review Important 2: Gate R (search) records were written before training but
    compared only by the aggregate, two days later."""
    text = _chain()
    order = re.search(r'\$order = @\(([^)]*)\)', text).group(1)
    stages = [s.strip().strip('"') for s in order.split(",")]
    assert stages.index("gaterchk") == stages.index("gaters") + 1 < stages.index("train")
    block = _block(text, "gaterchk", "train")
    assert '"aggregate.py" @("--gate-r"' in block
    assert 'Say "STOP: Gate R (search) failed' in block and "exit 1" in block


@pytest.mark.parametrize("equal,code", [(True, 0), (False, 1)])
def test_aggregate_gate_r_mode_exits_on_a_mismatch(tmp_path, equal, code):
    out = write_world(tmp_path / "out")
    if not equal:
        kind, s = gater.search_picks()[0]
        p = out / cells.r_search_name(kind, s)
        rec = json.loads(p.read_text())
        p.write_text(json.dumps({**rec, "solved": rec["solved"] + 1}))
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    r = subprocess.run([sys.executable, str(EXP / "aggregate.py"), "--gate-r", "--out-dir",
                        str(out)], env=env, capture_output=True, text=True, timeout=240)
    assert r.returncode == code, r.stdout + r.stderr[-1500:]
    assert "GATE R" in r.stdout
