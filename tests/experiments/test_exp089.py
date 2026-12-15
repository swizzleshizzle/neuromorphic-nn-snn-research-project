"""Tests for EXP-089 (EXP-087's arm D continued from 32,000 to 40,000 with three-move targets at
batch 50, against EXP-088's D40k). Each docstring names the defect it catches."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move
from neuromorphic.training import value_iteration as vi

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "089_three_move_targets"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One module instance for every EXP-089 driver, so a monkeypatched constant reaches them all.
agg = _load("exp089_aggregate", EXP / "aggregate.py")
preflight = agg.preflight
gateh = preflight.gateh
gater = gateh.gater
evaluate = gater.evaluate
train = evaluate.train
gatec = train.gatec
gatev = gatec.gatev
cells = gatev.cells
c88 = cells.c88
t75tests = _load("test_exp075_helpers_89", REPO / "tests" / "experiments" / "test_exp075.py")

SEED = 12


# ------------------------------------------------------------------ Task 2: cells and Gate V


def test_constants_are_the_spec_values():
    """A constant drifted from spec section 3, 7 or 10, or the plan's Global Constraints."""
    assert (cells.START, cells.END) == (32000, 40000)
    assert cells.LEGS == (39751, 40000) and cells.RECORD_LEGS == (40000,)
    assert cells.SNAP_UPDATE == 39751 and cells.ARM == "D3"
    assert (cells.TARGET_DEPTH, cells.BATCH, cells.D_BATCH) == (3, 50, 222)
    assert (cells.R_TARGET_DEPTH, cells.R_BATCH) == (2, 222)
    assert (cells.SYNC_EVERY, cells.PROBE_EVERY, cells.DRAWS) == (100, 250, 1)
    assert cells.JUDGES == ("D3-40k", "D40k") and cells.DEPTHS == (9, 11)
    assert (cells.BUDGET_DEPTH, cells.BUDGET) == (14, 31)
    assert cells.SET_KINDS == ("rand", "U", "K")
    assert (cells.PREFLIGHT_UPDATES, cells.PREFLIGHT_MAX_S) == (100, 7.5)
    assert cells.PREFLIGHT_SEEDS == (0, 1, 2, 3)
    assert cells.H_SEED == 89 and cells.DEVICE == "cpu" and list(cells.SEEDS) == list(range(12))
    assert cells.OUT == EXP / "outputs"
    assert cells.E88_OUT == REPO / "experiments" / "088_two_move_40k" / "outputs"
    assert cells.E87_OUT == REPO / "experiments" / "087_two_move_longer" / "outputs"
    # Equal target evaluations per update (spec section 3).
    assert cells.BATCH * 120 == 6000 and cells.D_BATCH * 27 == 5994
    # The schedule sits at its 30-move ceiling for the whole leg, which the prefix argument needs.
    sched = cells.max_len_schedule()
    assert {sched(u) for u in range(cells.START, cells.END)} == {30}


def test_names():
    """A record name collided with EXP-088's or drifted from the plan."""
    assert cells.gatec_name(3) == "exp089_gatec_s3.json"
    assert cells.record_name(40000, 3) == "exp089_D3_u40000_s3.json"
    assert cells.search_name("D3-40k", 11, 3) == "exp089_J4V-D3-40k_d11_s3.json"
    assert cells.set_cell_name("D3-40k", "U", 3) == "exp089_J4V-D3-40k_U_s3.json"
    assert cells.gatev_name(3) == "exp089_gatev_s3.json"
    assert cells.GATE_V40_NAME == "exp089_gatev40.json"
    assert cells.h_search_name("U", 3) == "exp089_H_J4V-D3-40k_U_s3.json"
    assert cells.h_train_name(3) == "exp089_Hb_D3_s3.json"
    assert cells.r_train_name(3) == "exp089_R_D_s3.json"
    assert cells.r_search_name("d11", 3) == "exp089_R_J4V-D40k_d11_s3.json"
    assert cells.PREFLIGHT_NAME == "exp089_preflight.json"


def test_judges_read_their_own_roots():
    """D3-40k read from EXP-088's folder (or D40k from this one) would compare an arm with
    itself."""
    assert cells.judge_root("D3-40k") == EXP / "outputs" / "arm_D3"
    assert cells.judge_root("D40k") == REPO / "experiments" / "088_two_move_40k" / "outputs" / "arm_D"
    assert cells.ckpt_dir(3) == EXP / "outputs" / "arm_D3" / "judge_X_s3"
    assert cells.snap_dir(3).name == "snap_u39751"
    assert cells.judge_updates("D3-40k") == cells.judge_updates("D40k") == 40000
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


def test_batch_50_stream_is_a_prefix_of_the_batch_222_stream():
    """The spec's carry-over argument: at a constant walk length a smaller batch reads a prefix
    of the same stream. Catches a replay that draws anything per batch."""
    start = _rs(random.Random(7))
    small, _, _ = gatev.replay_leg(start, 8, 5, 30, set())
    big, _, _ = gatev.replay_leg(start, 2, 22, 30, set(), keep=40)
    assert len(small) == len(big) == 40 and small == big


def test_gate_v_at_batch_222_does_not_predict_d3():
    """The gate can fail: a replay at the wrong batch ends at another random state."""
    start = _rs(random.Random(7))
    _, end_small, _ = gatev.replay_leg(start, 8, 5, 30, set())
    _, end_big, _ = gatev.replay_leg(start, 8, 22, 30, set())
    assert end_small != end_big


@pytest.fixture
def tiny(monkeypatch):
    """An 8-update leg at batch 5 against D's 2-update stretch at batch 22 (and the 8 updates D
    would run), from a fixed start state, with the real 30-move schedule."""
    monkeypatch.setattr(cells, "END", cells.START + 8)
    monkeypatch.setattr(cells, "BATCH", 5)
    monkeypatch.setattr(cells, "D_BATCH", 22)
    start = _rs(random.Random(SEED))
    _, d_end, _ = gatev.replay_leg(start, 8, 22, 30, set())
    d3, _, _ = gatev.replay_leg(start, 8, 5, 30, set())
    return start, d_end, d3


def _predict(tiny, **kw):
    start, d_end, _ = tiny
    args = {"start_state": start, "u_states": [], "d_end": d_end, "exclude": set(), **kw}
    return gatev.predict(SEED, **args)


def test_gate_v_passes_in_a_consistent_world(tiny):
    """Guards the three failure tests below against passing because predict always fails."""
    r = _predict(tiny)
    assert r["pass"] and r["prefix_ok"] and r["d_end_ok"] and r["u_hits"] == 0
    assert r["n_d3_states"] == 40 and r["start_update"] == cells.START
    assert r["pred_u40000"] == gatev.replay_leg(tiny[0], 8, 5, 30, set())[1]
    assert r["n_distinct_d3"] <= 40 < r["n_distinct_d"] <= 8 * 22


def test_gate_v_fails_a_planted_u_state(tiny):
    """A never-seen state that D3 actually trains on must fail the gate."""
    absent = next(s for s in vi.random_walk_states(50, 14, random.Random(1), N_ACTIONS, set())
                  if s not in set(tiny[2]))
    r = _predict(tiny, u_states=[tiny[2][17], absent])
    assert r["u_hits"] == 1 and r["pass"] is False


def test_gate_v_fails_when_d_does_not_end_at_exp088s_state(tiny):
    """A D replay that does not reach EXP-088's recorded end state is not D's stream."""
    r = _predict(tiny, d_end=_rs(random.Random(SEED + 1)))
    assert r["d_end_ok"] is False and r["pass"] is False


def test_gate_v_fails_when_the_streams_are_not_prefixes(tiny, monkeypatch):
    """A walk function that draws per batch breaks the prefix argument; the gate must see it."""
    real = vi.random_walk_states

    def per_batch(n, ml, rng, *a, **k):
        rng.random()
        return real(n, ml, rng, *a, **k)

    monkeypatch.setattr(gatev, "WALK", per_batch)
    r = _predict(tiny)
    assert r["prefix_ok"] is False and r["pass"] is False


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
    """D3 trained on another stream, stopped short of 40,000, or a prediction that failed."""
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


# ---------------------------------------------- Task 3: Gate C, training legs, search cells

import hashlib  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

t86 = train.t86
c87 = cells.c87
assert gatec.cells is cells and gatec.gatev is not None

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
    encoder; an empty EXP-089 out dir. O's ramp sits before START."""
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
    """D3 starts from something other than EXP-087's arm D at 32,000 (all four files)."""
    rec = _gc(world)
    _, e87, out, _ = world
    src, dst = c87.ckpt_dir(SEED, e87), cells.ckpt_dir(SEED, out)
    assert dst.parent.name == "arm_D3"
    for f in CKPT:
        assert (dst / f).read_bytes() == (src / f).read_bytes(), f
        assert rec["source_sha256"][f] == _sha(src / f)
    assert rec["pass"] is True and gatec.passed(SEED, out)
    assert rec["continued_from"] == {"experiment": "EXP-087 arm D", "update": START}


def test_gate_c_fails_when_the_copy_differs_from_the_commit(world):
    """A laptop judge.pt that drifted from the tracked one would start D3 elsewhere than D40k."""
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
    """A seed with no target network or optimizer on the laptop starts D3 half-fresh."""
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


def test_legs_record_depth_3_batch_50_and_snapshot(tworld, monkeypatch):
    """D3 trained with two-move targets or D's batch, a snapshot leg writing a record, a missing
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
    assert seen == [(START, 4, 3, 50), (4, 5, 3, 50)]
    assert [r["n_updates"] for r in recs] == [5]
    assert not (out / cells.record_name(4, SEED)).exists()
    for f in CKPT:
        assert (cells.snap_dir(SEED, out) / f).exists(), f
    assert json.loads((cells.snap_dir(SEED, out) / "state.json").read_text())["update"] == 4
    r = recs[-1]
    assert r["arm"] == "D3" and r["target_depth"] == 3 and r["batch"] == 50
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


def _write_sets(root, seed, u, k, ok=True):
    root.mkdir(parents=True, exist_ok=True)
    (root / c88.sets_name(seed)).write_text(json.dumps(
        {"seed": seed, "pass": ok, "U": [list(s) for s in u], "K": [list(s) for s in k],
         "distances": {"U": [1] * len(u), "K": [2] * len(k)},
         "sha256": {"U": sets88.sets_sha(u), "K": sets88.sets_sha(k)}}))


@pytest.fixture
def ext(tmp_path, monkeypatch):
    """Fake EXP-087 and EXP-088 out dirs: seed 3's random set, D40k at 40,000 in EXP-088's arm
    D; D3 at 40,000 in this run's out dir."""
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
    r = evaluate.run_fixed("D3-40k", 11, 3, "cpu", out)
    assert (seen["mode"], seen["k"], seen["k_goal"], seen["no_revisit"]) == ("C", 4, 4, True)
    assert seen["depth"] == 11 and seen["cell_depth"] == 11
    assert (seen["root"], seen["req"]) == (cells.arm_root(out), 40000)
    assert r["set"] == "fixed" and r["budget"] == 25 and r["judge_updates"] == 40000
    assert r["arm"] == "J4V-D3-40k" and r["judge"] == "D3-40k"
    on_disk = json.loads((out / cells.search_name("D3-40k", 11, 3)).read_text())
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
    r = evaluate.run_set("D3-40k", "rand", 3, "cpu", out)
    assert seen["depth"] == 14 and seen["cell_depth"] == 9 and seen["states"] == [S1, S2, S1]
    assert seen["generator"].initial_seed() == 77 and seen["rng_seed"] == 77
    assert r["set"] == "random" and r["budget"] == 31 and r["depth"] is None
    assert r["set_sha256"] == sets88.sets_sha([S1, S2, S1])
    assert r["per_state_steps"] == [1, None, 1] and r["solved"] == 2


@pytest.mark.parametrize("kind", ["U", "K"])
def test_u_and_k_cells_read_exp088s_sets_and_record_their_sha(ext, monkeypatch, kind):
    """A U cell searching K's states (or this run's folder instead of EXP-088's), or a record
    whose sha does not name its set."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, e88, out = ext
    _write_sets(e88, 3, [S1, S2], [S2, S2, S1])
    r = evaluate.run_set("D3-40k", kind, 3, "cpu", out)
    want = [S1, S2] if kind == "U" else [S2, S2, S1]
    assert seen["states"] == want and seen["depth"] == 14
    assert r["set"] == kind and r["budget"] == 31
    assert r["set_sha256"] == sets88.sets_sha(want)
    assert r["distances"] == ([1, 1] if kind == "U" else [2, 2, 2])


def test_set_cells_refuse_a_failed_sets_record(ext, monkeypatch):
    seen = {}
    _fake_search(monkeypatch, seen)
    _, e88, out = ext
    _write_sets(e88, 3, [S1], [S2], ok=False)
    with pytest.raises(SystemExit, match="failed"):
        evaluate.run_set("D3-40k", "U", 3, "cpu", out)
    assert not (out / cells.set_cell_name("D3-40k", "U", 3)).exists()
    with pytest.raises(SystemExit, match="kind"):
        evaluate.run_set("D3-40k", "X", 3, "cpu", out)


def test_search_pending_is_the_60_cells_long_first_and_skips_finished(tmp_path):
    """The pool starts the short depth-9 cells first, reruns a finished cell, or schedules a
    cell the spec does not (any D40k cell: it is reused)."""
    (tmp_path / cells.set_cell_name("D3-40k", "U", 0)).write_text("{}")
    (tmp_path / cells.search_name("D3-40k", 9, 5)).write_text("{}")
    jobs = evaluate.pending(tmp_path)
    assert len(jobs) == 60 - 2
    kinds = [j[0] for j in jobs]
    assert kinds == sorted(kinds, key=["set", "fixed"].index)
    assert [j[2] for j in jobs if j[0] == "fixed"] == [11] * 12 + [9] * 11
    assert {(j[1], j[2]) for j in jobs if j[0] == "set"} == {("D3-40k", k) for k in "rand U K".split()}
    assert {j[1] for j in jobs} == {"D3-40k"}
    assert ("set", "D3-40k", "U", 0) not in jobs and ("fixed", "D3-40k", 9, 5) not in jobs


def _driver(tmp_path, script, *argv):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, "-u", str(EXP / script), "--device", "cpu",
                           "--out-dir", str(tmp_path), *argv], env=env, capture_output=True,
                          text=True, timeout=240)


def test_search_workers_run_each_cell_in_a_spawned_process(tmp_path):
    """The search pool is not forced to spawn, or a worker cannot pickle its job."""
    r = _driver(tmp_path, "evaluate.py", "--workers", "2")
    assert "60 cells, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


def test_train_workers_run_each_seed_in_a_spawned_process(tmp_path):
    r = _driver(tmp_path, "train.py", "--workers", "2")
    assert "12 seeds, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


# --------------------------------------------------- Task 4: Gates R and H, timing pre-flight

import torch  # noqa: E402

assert gater.evaluate is evaluate and preflight.cells is cells

# Computed once from random.Random(89 + k).sample(range(12), 2) on 2026-12-15 and pinned.
GATE_R_TRAIN = [1, 9]
GATE_R_SEARCH = [("d11", 6), ("U", 8)]
GATE_H_SEARCH = [("d11", 1), ("U", 9)]
GATE_H_TRAIN = [3, 1]


def test_picks_are_fixed_and_distinct():
    """A pick that moves between runs, or a gate that replays one seed twice."""
    assert gater.train_picks() == GATE_R_TRAIN
    assert gater.search_picks() == GATE_R_SEARCH
    assert gateh.search_picks() == GATE_H_SEARCH
    assert gateh.train_picks() == GATE_H_TRAIN
    for picks in (GATE_R_TRAIN, GATE_H_TRAIN, [s for _, s in GATE_R_SEARCH],
                  [s for _, s in GATE_H_SEARCH]):
        assert len(set(picks)) == 2


class _J:
    def __init__(self, v):
        self.v = v

    def state_dict(self):
        return {"w": torch.tensor([self.v])}


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_r_train_replays_exp088_at_depth_2_batch_222(tmp_path, monkeypatch, v, want):
    """Gate R (train) replays with D3's depth 3 or batch 50 (EXP-089's cells values), from the
    wrong snapshot or to the wrong update, or reports a replay that differs as equal."""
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
        assert json.loads((tmp_path / "out" / cells.r_train_name(s)).read_text())["equal"] is want


def test_gate_r_search_runs_d40k_into_its_own_records(tmp_path, monkeypatch):
    """Gate R (search) overwrites EXP-088's tracked records, evaluates another judge, or runs
    without the record it must match."""
    e88 = tmp_path / "e88"
    e88.mkdir()
    seen = []
    monkeypatch.setattr(evaluate, "run_fixed", lambda judge, d, s, device, out, name, root:
                        seen.append(("fixed", judge, d, s, name, root)))
    monkeypatch.setattr(evaluate, "run_set", lambda judge, kind, s, device, out, name, root:
                        seen.append(("set", judge, kind, s, name, root)))
    with pytest.raises(SystemExit, match="missing"):
        gater.run_search("cpu", tmp_path / "out", e88_out=e88)
    (s1, s2) = [s for _, s in GATE_R_SEARCH]
    (e88 / c88.search_name("D40k", 11, s1)).write_text("{}")
    (e88 / c88.set_cell_name("D40k", "U", s2)).write_text("{}")
    gater.run_search("cpu", tmp_path / "out", e88_out=e88)
    root = c88.arm_root(e88)
    assert seen == [("fixed", "D40k", 11, s1, cells.r_search_name("d11", s1), root),
                    ("set", "D40k", "U", s2, cells.r_search_name("U", s2), root)]
    assert gater.source_name("d11", s1) == "exp088_J4V-D40k_d11_s6.json"
    assert gater.source_name("U", s2) == "exp088_J4V-D40k_U_s8.json"


def test_gate_h_a_replays_one_d11_and_one_u_cell(tmp_path, monkeypatch):
    """Gate H (a) replays a cell that was never run, the wrong judge or set, or writes over the
    run's own record."""
    seen = []
    monkeypatch.setattr(evaluate, "run_fixed", lambda judge, d, s, device, out, name:
                        seen.append(("fixed", judge, d, s, name)))
    monkeypatch.setattr(evaluate, "run_set", lambda judge, kind, s, device, out, name:
                        seen.append(("set", judge, kind, s, name)))
    with pytest.raises(SystemExit, match="missing"):
        gateh.run_a("cpu", tmp_path)
    (s1, s2) = [s for _, s in GATE_H_SEARCH]
    (tmp_path / cells.search_name("D3-40k", 11, s1)).write_text("{}")
    (tmp_path / cells.set_cell_name("D3-40k", "U", s2)).write_text("{}")
    gateh.run_a("cpu", tmp_path)
    assert seen == [("fixed", "D3-40k", 11, s1, cells.h_search_name("d11", s1)),
                    ("set", "D3-40k", "U", s2, cells.h_search_name("U", s2))]


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_h_b_replays_from_39751_at_depth_3_batch_50(tmp_path, monkeypatch, v, want):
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
    assert seen == [(39751, 40000, 3, 50)] * 2
    for s in gateh.train_picks():
        assert json.loads((tmp_path / cells.h_train_name(s)).read_text())["equal"] is want


@pytest.mark.parametrize("s0,ok", [(7.4, True), (7.5, True), (7.6, False)])
def test_preflight_launch_ok_follows_seed_0_against_7_5(tmp_path, s0, ok):
    """A pre-flight that gates on another seed, another threshold, or the wrong side of it
    (spec section 10: above 7.5 s per update stops)."""
    times = {0: s0, 1: 9.0, 2: 1.0, 3: 1.0}
    seen = []
    r = preflight.run("cpu", tmp_path, runner=lambda seeds, **k: seen.append((seeds, k)) or
                      {s: times[s] for s in seeds})
    assert seen[0][0] == [0, 1, 2, 3] and seen[0][1]["updates"] == 100
    assert r["s_per_update"] == s0 and r["launch_ok"] is ok and r["max_s"] == 7.5
    assert r["others"] == {"1": 9.0, "2": 1.0, "3": 1.0} and r["updates"] == 100
    assert json.loads((tmp_path / cells.PREFLIGHT_NAME).read_text()) == r


def test_preflight_never_touches_the_arm_folder(tworld, monkeypatch):
    """The pre-flight trains from the copied start. Run in place it would advance D3's
    checkpoint by 100 updates before training starts, silently changing the experiment."""
    src, _, out, _ = tworld
    before = _tree(cells.ckpt_dir(SEED, out))
    real = t86.train_to
    seen = []

    def spy(ck, seed, device, n, **k):
        seen.append((n, k["target_depth"], k["batch"]))
        return real(ck, seed, device, n, **{**k, "batch": TBATCH})
    monkeypatch.setattr(preflight.t86, "train_to", spy)
    v = preflight.time_one(SEED, "cpu", out, 2, src_root=src)
    assert seen == [(START + 2, 3, 50)] and v > 0
    assert _tree(cells.ckpt_dir(SEED, out)) == before
    assert json.loads((cells.ckpt_dir(SEED, out) / "state.json").read_text())["update"] == START


# ---------------------------------------------------------------- Task 5: aggregator

assert agg.cells is cells
SEEDS = list(cells.SEEDS)
COMMIT = "c089"
E88_OUT = REPO / "experiments" / "088_two_move_40k" / "outputs"


def _e88(name):
    return json.loads((E88_OUT / name).read_text())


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


def write_world(out, *, d11=0.05, d9=0.0, rand=0.04, u=0.04, margin=0.40, jitter=True,
                gate_v=True, v40=True, r_equal=True, h_equal=True, gc=True, depth=3, batch=50,
                budget=31, sha_ok=True):
    """Every EXP-089 record for 12 seeds, against EXP-088's real tracked records. d11, d9, rand
    and u are D3-40k's mean gains over D40k. With jitter, the per-seed gains vary by +-1 state
    so the sign-flip p is not degenerate."""
    for s in SEEDS:
        j = (s % 3 - 1) if jitter else 0
        _wj(out / cells.gatec_name(s), {"seed": s, "pass": gc, "git_commit": COMMIT})
        rs = [3, [s, 7], None]
        _wj(out / cells.gatev_name(s), {
            "seed": s, "pass": gate_v, "prefix_ok": gate_v, "d_end_ok": True, "u_hits": 0,
            "pred_u40000": rs, "n_d3_states": 400000, "n_distinct_d3": 277000,
            "n_distinct_d": 952000, "git_commit": COMMIT})
        _wj(cells.ckpt_dir(s, out) / "state.json",
            {"update": 40000, "random_state": rs if v40 else [3, [s, 8], None]})
        base = _e88(c88.record_name(40000, s))
        _wj(out / cells.record_name(40000, s), {
            **base, "arm": "D3", "target_depth": depth, "batch": batch, "n_updates": 40000,
            "gate_l": {**base["gate_l"], "margin": margin}, "git_commit": COMMIT})
        for d, gain in ((11, d11), (9, d9)):
            ref = _e88(c88.search_name("D40k", d, s))["solved"]
            n = min(200, max(0, ref + round(gain * 200) + j))
            _wj(out / cells.search_name("D3-40k", d, s),
                _cell("D3-40k", s, n, depth=d, set="fixed", budget=2 * d + 3))
        for kind, gain in (("rand", rand), ("U", u), ("K", 0.0)):
            src = _e88(c88.set_cell_name("D40k", kind, s))
            n = min(200, max(0, src["solved"] + round(gain * 200) + j))
            sha = src["set_sha256"] if sha_ok else "nope"
            _wj(out / cells.set_cell_name("D3-40k", kind, s), _cell(
                "D3-40k", s, n, depth=None, set=src["set"], budget=budget,
                per_state_steps=_steps(n), distances=src["distances"], set_sha256=sha))
    for s in gater.train_picks():
        _wj(out / cells.r_train_name(s), {"arm": "D", "seed": s, "device": "cpu",
                                          "equal": r_equal, "git_commit": COMMIT})
    for kind, s in gater.search_picks():
        src = _e88(gater.source_name(kind, s))
        _wj(out / cells.r_search_name(kind, s), {**src, "git_commit": COMMIT, "wall_s": 1.0})
    for kind, s in gateh.search_picks():
        src = json.loads((out / gateh.source_name(kind, s)).read_text())
        if not h_equal:
            src = {**src, "solved": src["solved"] + 1}
        _wj(out / cells.h_search_name(kind, s), src)
    for s in gateh.train_picks():
        _wj(out / cells.h_train_name(s), {"arm": "D3", "seed": s, "device": "cpu",
                                          "equal": True, "git_commit": COMMIT})
    _wj(out / cells.PREFLIGHT_NAME, {"launch_ok": True, "s_per_update": 4.9,
                                      "git_commit": COMMIT})
    return out


def _run(tmp_path, **kw):
    return agg.run_all(write_world(tmp_path / "out", **kw))


V = "VERDICT: "


def test_verdict_has_every_row_of_spec_section_8():
    """A label drifted from the spec's table, or a row is missing or out of order (amended
    2026-12-15: a significant loss below 0.03 and an unresolved loss of 0.03 or more)."""
    ok = (True,) * 5
    f = agg.verdict
    good = ("CONFIRMED", 0.0, 0.1, 1.0, False)
    assert f(False, *ok[1:], *good) == "VOID"
    assert f(True, False, True, True, True, *good) == "VOID (REFERENCE NOT REPRODUCED)"
    assert f(True, True, False, True, True, *good) == "VOID (REPLAY NOT THE TRAINING STREAM)"
    assert f(True, True, True, False, True, *good) == "VOID (NOT REPRODUCIBLE)"
    assert f(*ok[:4], False, *good) == "UNRESOLVED (ARM UNTRAINED)"
    assert f(*ok, "CONFIRMED", 0.0, 0.1, 1.0, True) == \
        "THREE-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9"
    assert f(*ok, "CONFIRMED (SMALL)", 0.0, 0.02, 1.0, True) == \
        "THREE-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9"
    assert f(*ok, *good) == "THREE-MOVE TARGETS PAY AT DEPTH 11"
    assert f(*ok, "CONFIRMED (SMALL)", 0.0, 0.02, 1.0, False) == \
        "THREE-MOVE TARGETS PAY, BY LESS THAN 0.03"
    assert f(*ok, "REFUTED", 0.2, 0.03, 0.8, True) == "UNRESOLVED (GAIN BELOW RESOLUTION)"
    assert f(*ok, "REFUTED", 1.0, -0.03, 0.01, False) == "THREE-MOVE TARGETS LOSE AT DEPTH 11"
    assert f(*ok, "REFUTED", 1.0, -0.05, 0.001, True) == "THREE-MOVE TARGETS LOSE AT DEPTH 11"
    assert f(*ok, "REFUTED", 1.0, -0.02, 0.01, False) == \
        "THREE-MOVE TARGETS LOSE AT DEPTH 11, BY LESS THAN 0.03"
    assert f(*ok, "REFUTED", 0.9, -0.03, 0.1, False) == "UNRESOLVED (LOSS BELOW RESOLUTION)"
    assert f(*ok, "REFUTED", 0.5, 0.0, 0.5, True) == "THREE-MOVE TARGETS COST DEPTH 9"
    assert f(*ok, "REFUTED", 0.5, 0.01, 0.5, False) == "THREE-MOVE TARGETS DO NOT MOVE DEPTH 11"
    assert f(*ok, "REFUTED", 0.5, -0.01, 0.2, False) == "THREE-MOVE TARGETS DO NOT MOVE DEPTH 11"


def test_a_clean_world_reads_pay(tmp_path):
    """Guards the failure tests below against passing because run_all never confirms."""
    r = _run(tmp_path)
    assert r["verdict"] == "THREE-MOVE TARGETS PAY AT DEPTH 11"
    line = next(l for l in r["lines"] if l.startswith(V))
    assert line.startswith(V + r["verdict"]) and "never-seen" in line
    assert r["reported"] and any("distinct" in l for l in r["reported"])


def test_a_significant_small_loss_is_lose_not_do_not_move(tmp_path):
    """The verdict hole the amendment closed: mean -0.02 at drop p < 0.025."""
    r = _run(tmp_path, d11=-0.02)
    assert r["claims"]["1"][2] == pytest.approx(-0.02, abs=0.002)
    assert r["verdict"] == "THREE-MOVE TARGETS LOSE AT DEPTH 11, BY LESS THAN 0.03"


def test_claim_1_reads_d40k_from_exp088(tmp_path):
    """D40k at depth 11 must come from EXP-088's tracked records: D3 worse by 0.05 loses."""
    r = _run(tmp_path, d11=-0.05)
    assert r["claims"]["1"][0] == "REFUTED" and r["claims"]["1"][2] < -0.04
    assert r["verdict"] == "THREE-MOVE TARGETS LOSE AT DEPTH 11"


def test_claims_2_and_3_never_change_the_verdict(tmp_path):
    r = _run(tmp_path, d11=0.0, rand=0.1, u=0.1)
    assert r["claims"]["2"][0] == "CONFIRMED" and r["claims"]["3"][0] == "CONFIRMED"
    assert r["verdict"] == "THREE-MOVE TARGETS DO NOT MOVE DEPTH 11"


def test_the_guard_trips_on_a_depth_9_drop(tmp_path):
    r = _run(tmp_path, d9=-0.08)
    assert r["verdict"] == "THREE-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9"


@pytest.mark.parametrize("kw", [{"gate_v": False}, {"v40": False}])
def test_a_failed_gate_v_voids(tmp_path, kw):
    """Gate V failing before training, or D3's 40,000 random state differing from the
    prediction."""
    assert _run(tmp_path, **kw)["verdict"] == "VOID (REPLAY NOT THE TRAINING STREAM)"


def test_a_gate_r_mismatch_voids(tmp_path):
    assert _run(tmp_path, r_equal=False)["verdict"] == "VOID (REFERENCE NOT REPRODUCED)"


def test_a_gate_r_search_mismatch_voids(tmp_path):
    out = write_world(tmp_path / "out")
    kind, s = gater.search_picks()[0]
    p = out / cells.r_search_name(kind, s)
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "solved": rec["solved"] + 1}))
    assert agg.run_all(out)["verdict"] == "VOID (REFERENCE NOT REPRODUCED)"


def test_a_gate_h_mismatch_voids(tmp_path):
    assert _run(tmp_path, h_equal=False)["verdict"] == "VOID (NOT REPRODUCIBLE)"


def test_untrained_d3_is_unresolved(tmp_path):
    assert _run(tmp_path, margin=0.10)["verdict"] == "UNRESOLVED (ARM UNTRAINED)"


def test_a_failed_gate_c_is_void(tmp_path):
    assert _run(tmp_path, gc=False)["verdict"] == "VOID"


@pytest.mark.parametrize("kw,match", [({"depth": 2}, "target_depth"), ({"batch": 222}, "batch"),
                                      ({"budget": 25}, "budget"), ({"sha_ok": False}, "sha")])
def test_a_record_with_the_wrong_depth_batch_budget_or_sha_is_refused(tmp_path, kw, match):
    """A D3 record trained at D's settings, a set cell at another budget, or one that searched
    another set than EXP-088's (or EXP-087's random) set."""
    with pytest.raises(SystemExit, match=match):
        _run(tmp_path, **kw)


def test_every_exp089_record_must_come_from_one_checkout(tmp_path):
    out = write_world(tmp_path / "out")
    p = out / cells.search_name("D3-40k", 9, 4)
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "git_commit": "other"}))
    with pytest.raises(SystemExit, match="more than one checkout"):
        agg.run_all(out)


# ---------------------------------------------------------------- Task 6: chain and watcher

import re  # noqa: E402

# Windows has a bash (Git) that cannot run the Linux stubs; the watcher only runs on the VPS,
# and the laptop's check stage runs this file (EXP-087's first launch stopped on this, 38e71e7).
_NO_BASH = sys.platform == "win32" or shutil.which("bash") is None
needs_bash = pytest.mark.skipif(_NO_BASH, reason="the watcher is a VPS bash script")


def _chain():
    return (EXP / "chain089.ps1").read_text()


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
    assert "test_exp089.py" in text and "test_value_iteration.py" in text
    assert "verdict089.txt" in text and "chain089.log" in text


def test_inline_returns_only_the_exit_code():
    """A PowerShell function returns all uncaptured output: an unsilenced Say inside Inline
    turns the caller's exit code into an array and every voiding gate reads as failed."""
    body = _chain().split("function Inline")[1].split("\n}\n")[0]
    says = [line for line in body.splitlines() if line.strip().startswith("Say ")]
    assert says and all(line.rstrip().endswith("| Out-Null") for line in says)


def test_check_requires_exp088s_torch_version_and_inputs():
    """Gate R needs EXP-088's laptop-only snapshot and the same torch as EXP-088's records;
    Gate C needs EXP-087's four laptop files; the set cells need EXP-087's and EXP-088's sets."""
    block = _block(_chain(), "check", "gatec")
    assert "torch_version" in block and "exp088_J4V-D40k_d11_s0.json" in block
    assert 'Say "STOP: torch' in block
    for f in ("'jt.pt'", "'opt.pt'", "'snap_u39751'", "exp087_randset_s", "exp088_sets_s",
              "087_two_move_longer", "088_two_move_40k"):
        assert f in block, f


def test_a_failed_gate_r_train_stops_the_chain_before_training():
    block = _block(_chain(), "gater", "gatev")
    assert "exp089_R_D_s" in block and "equal" in block
    assert 'Say "STOP: Gate R (train) failed' in block and "exit 1" in block
    assert all(cells.r_train_name(s).startswith("exp089_R_D_s") for s in gater.train_picks())


def test_a_slow_preflight_stops_and_asks_before_training():
    """Spec section 10: above 7.5 s per update the chain stops and asks Michael."""
    block = _block(_chain(), "preflight", "gaters")
    assert "exp089_preflight.json" in block and "launch_ok" in block
    assert 'Say "STOP: pre-flight above 7.5 s per update' in block and "exit 1" in block


def _deliberate_stops(text):
    return [m for m in re.findall(r'Say \(?"(STOP: [^"]*)"', text) if "$name" not in m]


def test_every_deliberate_stop_reads_as_one_to_the_watcher():
    stops = _deliberate_stops(_chain())
    for want in ("STOP: neuromorphic", "STOP: inputs", "STOP: torch", "STOP: tests failed",
                 "STOP: Gate C failed", "STOP: Gate R (train) failed",
                 "STOP: Gate V failed before training", "STOP: pre-flight above 7.5 s",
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
    """watch089.sh against a stub ssh answering `status` (None: unreachable) and recording each
    launch, and a stub push recording each message. State persists in tmp_path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    (bin_ / "ssh").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{tmp_path / "ssh.log"}"\n'
        f'case "$*" in *launch089*) echo launch >> "{log}"; exit 0;; esac\n'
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
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "WATCH089_SLEEP": "0",
           "WATCH089_ROUNDS": str(rounds), "WATCH089_STATE": str(state),
           "WATCH089_PUSH": str(bin_ / "push")}
    r = subprocess.run(["bash", str(EXP / "watch089.sh")], env=env, capture_output=True,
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
    assert calls.count("launch") == 2 and calls[-1] == "push EXP-089: third crash, not relaunching"


@needs_bash
def test_watcher_never_relaunches_on_an_unreachable_laptop(tmp_path):
    code, calls, crashes = _watch(tmp_path, None, rounds=4)
    assert code == 5 and crashes == "0" and calls == ["push EXP-089: laptop unreachable"]


@needs_bash
def test_watcher_relaunches_after_a_reboot_without_counting_a_crash(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=1, boot="boot 2026-12-15 01:00:00")
    assert calls == ["launch"] and crashes == "0"


@needs_bash
def test_watcher_exits_on_a_verdict(tmp_path):
    code, calls, _ = _watch(tmp_path, f"True|py 0|ch 0|T 12|S 60|H 8|{BOOT}|chain done",
                            rounds=2)
    assert code == 0 and calls == ["push EXP-089: verdict ready"]


@needs_bash
def test_watcher_pushes_a_preflight_stop_without_relaunching(tmp_path):
    """The pre-flight stop asks Michael; relaunching it would loop on the same measurement."""
    status = (f"False|py 0|ch 0|T 0|S 0|H 2|{BOOT}|2026-12-16 01:30:00 STOP: pre-flight above "
              f"7.5 s per update (8.1), ask Michael; see exp089_preflight.json")
    code, calls, crashes = _watch(tmp_path, status, rounds=2)
    assert code == 3 and calls == ["push EXP-089: chain stopped"] and crashes == "0"


@needs_bash
def test_watcher_polls_the_laptop_exp089_checkout(tmp_path):
    _watch(tmp_path, f"False|py 4|ch 1|T 0|S 0|H 0|{BOOT}|stage train", rounds=1)
    sent = (tmp_path / "ssh.log").read_text()
    assert "experiments\\089_three_move_targets\\status089.ps1" in sent


def test_status_counts_this_runs_records():
    text = (EXP / "status089.ps1").read_text()
    assert "089_three_move_targets\\outputs" in text and "verdict089.txt" in text
    assert '"exp089_D3_u40000_s*.json"' in text and '"exp089_J4V-*.json"' in text
    assert '"exp089_Hb_*.json"' in text and "chain089" in text
    assert "088" not in text


def test_launch_starts_this_runs_chain():
    text = (EXP / "launch089.ps1").read_text()
    assert "089_three_move_targets\\chain089.ps1" in text and "chain089.out" in text
    assert "088" not in text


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
    assert "exp089_preflight_approved.txt" in block and "Test-Path" in block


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
