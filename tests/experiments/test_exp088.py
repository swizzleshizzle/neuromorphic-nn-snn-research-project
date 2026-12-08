"""Tests for EXP-088 (EXP-087's arm D continued to 40,000 updates, and cubes the judge never
trained on, fixed before training by replaying the walk stream). Each docstring names the defect
it catches."""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move
from neuromorphic.training import value_iteration as vi

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "088_two_move_40k"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One module instance for every EXP-088 driver, so a monkeypatched constant reaches them all.
agg = _load("exp088_aggregate", EXP / "aggregate.py")
preflight = agg.preflight
gatev, gateh, gater = preflight.gatev, preflight.gateh, preflight.gater
evaluate = gater.evaluate
train = evaluate.train
gatec = train.gatec
sets = gatec.sets_mod
cells = sets.cells
c87 = cells.c87
t75tests = _load("test_exp075_helpers_88", REPO / "tests" / "experiments" / "test_exp075.py")

SEED = 12


# ------------------------------------------------------------ Task 1: cells and the U and K sets


def test_constants_are_the_spec_values():
    """A constant drifted from spec sections 2 and 5 or the plan's Global Constraints."""
    assert (cells.START, cells.MID, cells.END) == (32000, 36000, 40000)
    assert cells.LEGS == (36000, 39751, 40000) and cells.RECORD_LEGS == (36000, 40000)
    assert cells.SNAP_UPDATE == 39751 and cells.ARM == "D"
    assert cells.JUDGES == ("D40k", "D36k", "D32k") and cells.DEPTHS == (9, 11)
    assert (cells.BUDGET_DEPTH, cells.BUDGET) == (14, 31)
    assert (cells.TARGET_DEPTH, cells.BATCH) == (2, 222)
    assert (cells.SYNC_EVERY, cells.PROBE_EVERY, cells.DRAWS) == (100, 250, 1)
    assert cells.SET_DEPTHS == (9, 10, 11, 12, 13) and cells.N_SET == 200
    assert cells.QUOTAS == {9: 20, 10: 53, 11: 77, 12: 45, 13: 5}
    assert (cells.U_BASE, cells.K_BASE) == (88_000_000, 88_500_000)
    assert (cells.K_BY, cells.U_UNTIL) == (32000, 40000)
    assert (cells.BASE_END, cells.BASE_BATCH, cells.BASE_MAX_LEN) == (16000, 1000, 14)
    assert cells.V_POINTS == (4000, 16000, 24000, 32000)
    assert cells.H_SEED == 88 and cells.DEVICE == "cpu" and list(cells.SEEDS) == list(range(12))
    assert cells.OUT == EXP / "outputs"
    assert cells.E87_OUT == REPO / "experiments" / "087_two_move_longer" / "outputs"


def test_names():
    """A record name collided with EXP-087's or drifted from the plan."""
    assert cells.gatec_name(3) == "exp088_gatec_s3.json"
    assert cells.record_name(36000, 3) == "exp088_D_u36000_s3.json"
    assert cells.search_name("D40k", 11, 3) == "exp088_J4V-D40k_d11_s3.json"
    assert cells.set_cell_name("D40k", "U", 3) == "exp088_J4V-D40k_U_s3.json"
    assert cells.set_cell_name("D36k", "rand", 3) == "exp088_J4V-D36k_rand_s3.json"
    assert cells.sets_name(3) == "exp088_sets_s3.json"
    assert cells.GATE_V40_NAME == "exp088_gatev40.json"
    assert cells.h_search_name("U", 3) == "exp088_H_J4V-D40k_U_s3.json"
    assert cells.h_train_name(3) == "exp088_Hb_D_s3.json"
    assert cells.r_train_name(3) == "exp088_R_D_s3.json"
    assert cells.r_search_name("rand", 3) == "exp088_R_J4V-D32k_rand_s3.json"
    assert cells.PREFLIGHT_NAME == "exp088_preflight.json"


def test_judge_roots_and_updates(tmp_path):
    """A judge read from the wrong experiment, or accepted at the wrong update."""
    assert cells.judge_root("D40k", tmp_path) == tmp_path / "arm_D"
    assert cells.judge_root("D36k", tmp_path) == tmp_path / "arm_D36k"
    assert cells.judge_root("D32k", tmp_path) == c87.arm_root(cells.E87_OUT)
    assert [cells.judge_updates(j) for j in cells.JUDGES] == [40000, 36000, 32000]
    assert cells.mid_dir(3, tmp_path) == tmp_path / "arm_D36k" / "judge_X_s3"
    assert cells.snap_dir(3, tmp_path) == tmp_path / "arm_D" / "judge_X_s3" / "snap_u39751"
    with pytest.raises(ValueError):
        cells.judge_root("D24k", tmp_path)


def test_v_dirs_are_the_four_tracked_checkpoints():
    """Gate V compared the replay with the wrong experiment's checkpoint."""
    c75 = cells.c75
    assert cells.v_dir(4000, 3) == c75.ckpt_dir("X", 3, cells.E75_OUT)
    assert cells.v_dir(16000, 3) == c75.ckpt_dir("X", 3, cells.E82_OUT)
    assert cells.v_dir(24000, 3) == cells.c86.ckpt_dir(3, cells.E86_OUT)
    assert cells.v_dir(32000, 3) == c87.ckpt_dir(3, cells.E87_OUT)


def test_quotas_are_the_largest_remainder_of_the_cube_counts():
    """Quotas rounded instead of largest remainder (rounding gives 21/53/77/45/5 = 201)."""
    q = cells.quotas(c87.CUBE_COUNTS, cells.SET_DEPTHS, 200)
    assert q == {9: 20, 10: 53, 11: 77, 12: 45, 13: 5} == cells.QUOTAS
    assert sum(q.values()) == 200


def test_walk_plan_matches_the_training_stages():
    """A replay that used the wrong batch or walk length in either stage."""
    assert cells.walk_plan(0) == cells.walk_plan(15999) == (1000, 14, "base")
    sched = c87.max_len_schedule()
    for u in range(16000, 20001):
        assert cells.walk_plan(u) == (222, sched(u), "probe")
    assert cells.walk_plan(16000)[1] == 14
    assert cells.walk_plan(20000)[1] == cells.walk_plan(39999)[1] == 30


def _probe():
    return [(apply_move(SOLVED, 0), 1), (apply_move(apply_move(SOLVED, 1), 3), 2)]


# A two-stage tiny world: updates 0-1 at batch 4 with BASE excluded, 2-3 at batch 3 with FULL.
TINY_PLAN = lambda u: (4, 14, "base") if u < 2 else (3, 1, "probe")  # noqa: E731
BASE = {apply_move(apply_move(SOLVED, 2), 4)}
# Stage 2 walks are one move long and FULL excludes five of the six depth-1 states, so stage 2
# redraws almost every walk: a replay that forgets the probe exclusion cannot match by luck.
FULL = BASE | {apply_move(SOLVED, a) for a in range(N_ACTIONS - 1)}


def _tiny_run(root):
    """Train a tiny judge through the plan with real vi.train_judge, copying the checkpoint at
    updates 1, 2, 3 and 4 (the Gate V points and the end)."""
    t75tests._fake_encoder(root, "X", SEED)
    judge = cells.c75.make_judge(SEED, "X", root)
    ck = root / "ck"
    dirs = {}
    for n in (1, 2, 3, 4):
        b, ml, stage = TINY_PLAN(n - 1)
        vi.train_judge(judge, "W", n_updates=n, batch=b, max_len=ml, n_actions=N_ACTIONS,
                       exclude=BASE if stage == "base" else FULL, probe=_probe(), seed=SEED,
                       sync_every=1, probe_every=1, draws=1, ckpt_dir=ck, log=lambda m: None)
        dirs[n] = root / f"at{n}"
        shutil.copytree(ck, dirs[n])
    return dirs


def _state(d):
    return json.loads((d / "state.json").read_text())


def test_replay_reproduces_train_judge_in_a_tiny_world(tmp_path):
    """A replay that drifts from training (another draw on the walk rng, a wrong batch in one
    stage, the wrong exclusion) would not reproduce the checkpoints' random states."""
    dirs = _tiny_run(tmp_path)
    _, _, at = sets.replay(SEED, BASE, FULL, (1, 2, 3, 4), k_by=3, plan=TINY_PLAN)
    for n in (1, 2, 3, 4):
        assert at[n] == _state(dirs[n])["random_state"]


def test_replay_without_probe_exclusion_fails_gate_v_at_24000(tmp_path):
    """The mistake made while checking this design: replaying stage 2 with only the base
    exclusion gives a different random state after the stage boundary."""
    dirs = _tiny_run(tmp_path)
    _, _, at = sets.replay(SEED, BASE, BASE, (2, 3, 4), k_by=3, plan=TINY_PLAN)
    assert at[2] == _state(dirs[2])["random_state"]
    assert at[3] != _state(dirs[3])["random_state"]
    assert at[4] != _state(dirs[4])["random_state"]


def test_seen_is_batch_states_only():
    """Seen must be exactly the walk outputs (the states that get a gradient): no grandchildren,
    no probe, nothing else. Also splits at k_by: late holds only states new after it."""
    calls = []

    def walk(n, ml, rng, na, exclude):
        u = len(calls)
        calls.append(u)
        return [("s", u), ("s", u + 1)]

    plan = lambda u: (2, 3, "base")  # noqa: E731
    seen_k, late, _ = sets.replay(SEED, set(), set(), (5,), k_by=3, plan=plan, walk=walk)
    assert seen_k == {("s", i) for i in range(4)}
    assert late == {("s", 4), ("s", 5)}


def test_replay_seen_matches_the_real_walks():
    """The real walk function, both stages, both exclusions passed in the right order."""
    seen_k, late, _ = sets.replay(SEED, BASE, FULL, (4,), k_by=3, plan=TINY_PLAN)
    rng, want_k, want_l = random.Random(SEED), set(), set()
    for u in range(4):
        b, ml, stage = TINY_PLAN(u)
        got = vi.random_walk_states(b, ml, rng, N_ACTIONS, BASE if stage == "base" else FULL)
        (want_k if u < 3 else want_l).update(got)
    assert seen_k == want_k and late == want_l - want_k


def test_pick_is_sorted_then_shuffled_by_the_registered_seed():
    """A pick that depends on candidate order, or that shares one RNG between U and K."""
    cands = [(i,) for i in range(300)]
    a = sets.pick(cands, "U", 9, 0, 20)
    assert sets.pick(list(reversed(cands)), "U", 9, 0, 20) == a
    want = sorted(cands)
    random.Random(88_000_000 + 9000 + 0).shuffle(want)
    assert a == want[:20]
    assert sets.pick(cands, "K", 9, 0, 20) != a
    assert sets.pick(cands, "U", 10, 0, 20) != a and sets.pick(cands, "U", 9, 1, 20) != a


QUOTAS = {9: 2, 10: 3}


def _table_world():
    """A fake distance table: 40 states per distance, the first 10 at each seen by k_by, the next
    5 first seen after it, the rest never; one excluded state and solved."""
    table, seen_k, late = {SOLVED: 0}, set(), set()
    for d in (8, 9, 10):
        for i in range(40):
            s = (d, i)
            table[s] = d
            if i < 10:
                seen_k.add(s)
            elif i < 15:
                late.add(s)
    return table, seen_k, late, {(9, 39), (9, 0)}


def test_choose_draws_quotas_from_the_right_candidates():
    """U from never-seen, K from seen-by-k_by, both by quota, excluded and solved never."""
    table, seen_k, late, excl = _table_world()
    got = sets.choose(table, seen_k, late, excl, SEED, QUOTAS)
    assert [table[s] for s in got["U"]] == [9, 9, 10, 10, 10]
    assert [table[s] for s in got["K"]] == [9, 9, 10, 10, 10]
    assert all(s not in seen_k and s not in late and s not in excl for s in got["U"])
    assert all(s in seen_k and s not in excl for s in got["K"])
    assert sets.check_sets(got, table, seen_k, late, excl, QUOTAS) == {"pass": True, "bad": []}


def test_a_state_first_seen_after_32000_is_in_neither_set():
    """A late-seen state is not K (not seen by 32,000) and not U (seen by 40,000)."""
    table, seen_k, late, excl = _table_world()
    q = {9: 25, 10: 25}  # every U and K candidate at 9 and 10 is drawn
    got = sets.choose(table, seen_k, late, excl, SEED, q)
    assert not (set(got["U"]) | set(got["K"])) & late
    assert len(got["U"]) == 24 + 25 and len(got["K"]) == 9 + 10


def test_check_sets_fails_a_planted_u_state():
    """A U state that the replay saw by 40,000 must fail Gate S, from seen_k or from late."""
    table, seen_k, late, excl = _table_world()
    got = sets.choose(table, seen_k, late, excl, SEED, QUOTAS)
    u0 = got["U"][0]
    for k, lt in ((seen_k | {u0}, late), (seen_k, late | {u0})):
        r = sets.check_sets(got, table, k, lt, excl, QUOTAS)
        assert r["pass"] is False and any(str(u0) in b for b in r["bad"])


def test_check_sets_fails_a_k_state_outside_seen_k():
    table, seen_k, late, excl = _table_world()
    got = sets.choose(table, seen_k, late, excl, SEED, QUOTAS)
    r = sets.check_sets(got, table, seen_k - {got["K"][0]}, late, excl, QUOTAS)
    assert r["pass"] is False and any(str(got["K"][0]) in b for b in r["bad"])


@pytest.mark.parametrize("how", ["fewer", "more", "wrong_distance"])
def test_check_sets_fails_quota_off_by_one(how):
    """A set one state short, one over, or holding a state at the wrong true distance."""
    table, seen_k, late, excl = _table_world()
    got = sets.choose(table, seen_k, late, excl, SEED, QUOTAS)
    if how == "fewer":
        got["U"] = got["U"][1:]
    elif how == "more":
        got["U"] = got["U"] + [(10, 30)]
    else:
        got["U"] = [(8, 30)] + got["U"][1:]
    assert sets.check_sets(got, table, seen_k, late, excl, QUOTAS)["pass"] is False


@pytest.mark.parametrize("how", ["overlap", "solved", "excluded", "repeat"])
def test_check_sets_fails_overlap_solved_excluded_or_repeat(how):
    table, seen_k, late, excl = _table_world()
    got = sets.choose(table, seen_k, late, excl, SEED, QUOTAS)
    if how == "overlap":
        got["K"] = [got["U"][0]] + got["K"][1:]
        seen_k = seen_k | {got["U"][0]}
    elif how == "solved":
        got["U"] = [SOLVED] + got["U"][1:]
    elif how == "excluded":
        excl = excl | {got["U"][0]}
    else:
        got["U"] = [got["U"][1]] + got["U"][1:]
    assert sets.check_sets(got, table, seen_k, late, excl, QUOTAS)["pass"] is False


def _build_world(tmp_path, rand_states=None):
    dirs = _tiny_run(tmp_path / "train")
    seen_k, late, _ = sets.replay(SEED, BASE, FULL, (4,), k_by=2, plan=TINY_PLAN)
    assert late, "the fixture needs a state first seen after k_by"
    table = {SOLVED: 0}
    for s in seen_k:
        table[s] = 9 if len(table) % 2 else 10
    for i in range(60):
        table[("u", i)] = 9 + i % 2
    kw = dict(provider_fn=lambda: None, sets_fn=lambda seed, prov: (BASE, FULL),
              table_fn=lambda prov: table, v_dir=lambda u, seed: dirs[u],
              rand_fn=lambda seed: rand_states or [], ends=(1, 2, 3, 4), v_points=(1, 2, 3),
              k_by=2, plan=TINY_PLAN, quotas={9: 2, 10: 2})
    return dirs, seen_k, late, kw


def test_build_writes_the_sets_record(tmp_path):
    """The record holds what the aggregator and the search read, and Gate V passed."""
    dirs, seen_k, late, kw = _build_world(tmp_path)
    out = tmp_path / "out"
    rec = sets.build(SEED, out, **kw)
    assert rec["gate_v"] == {"u1": True, "u2": True, "u3": True} and rec["pass"] is True
    assert rec["gate_s"] == {"pass": True, "bad": []}
    assert rec["replay_state_u40000"] == _state(dirs[4])["random_state"]
    assert len(rec["U"]) == len(rec["K"]) == 4
    assert all(tuple(s) in seen_k for s in rec["K"])
    assert rec["distances"]["U"] == [9, 9, 10, 10]
    assert rec["sha256"]["U"] == sets.sets_sha([tuple(s) for s in rec["U"]])
    assert rec["n_seen"] == {"32000": len(seen_k), "40000": len(seen_k) + len(late)}
    assert json.loads((out / cells.sets_name(SEED)).read_text()) == rec


def test_build_writes_empty_sets_when_gate_v_fails(tmp_path):
    """A replay that is not the training stream must not hand out sets."""
    dirs, _, _, kw = _build_world(tmp_path)
    p = dirs[2] / "state.json"
    s = json.loads(p.read_text())
    s["random_state"][1][0] += 1
    p.write_text(json.dumps(s))
    rec = sets.build(SEED, tmp_path / "out", **kw)
    assert rec["gate_v"]["u2"] is False and rec["pass"] is False
    assert rec["U"] == [] and rec["K"] == []


def test_build_records_rand_seen_flags(tmp_path):
    """The seen/unseen split of EXP-087's random cubes needs per-state flags at 32,000 and
    40,000, since the seen sets are never written."""
    _, seen_k, late, kw = _build_world(tmp_path)
    a, b = sorted(seen_k)[0], sorted(late)[0]
    rec = sets.build(SEED, tmp_path / "out", **{**kw, "rand_fn": lambda s: [a, b, ("never",)]})
    assert rec["rand_seen"] == {"32000": [True, False, False], "40000": [True, True, False]}


def test_sets_sha_is_identical_in_a_fresh_process():
    """The draw must not depend on table insertion order or the process's hash seed."""
    table, seen_k, late, excl = _table_world()
    here = sets.sets_sha(sets.choose(table, seen_k, late, excl, SEED, QUOTAS)["U"])
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('s', r'{EXP / 'sets.py'}')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "from neuromorphic.envs.cube import SOLVED\n"
        "t, k, l = {}, set(), set()\n"
        "for d in (10, 9, 8):\n"
        "    for i in reversed(range(40)):\n"
        "        t[(d, i)] = d\n"
        "        (k.add((d, i)) if i < 10 else l.add((d, i)) if i < 15 else None)\n"
        "t[SOLVED] = 0\n"
        f"print(m.sets_sha(m.choose(t, k, l, {{(9, 39), (9, 0)}}, {SEED}, {{9: 2, 10: 3}})['U']))\n")
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, env={**__import__("os").environ, "PYTHONHASHSEED": "7"})
    assert got.stdout.strip().splitlines()[-1] == here


# ---------------------------------------------------------------- Task 2: Gate C and training legs

import hashlib  # noqa: E402

t86 = train.t86
assert gatec.cells is cells and train.cells is cells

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
    targets), judge.pt and state.json committed as 33c7570 commits them; a fake laptop EXP-075
    root with the seed's encoder; an empty EXP-088 out dir. O's ramp sits before START."""
    monkeypatch.setattr(cells, "START", START)
    # The schedule train_to uses is EXP-086's train module's own c85.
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


def test_gate_c_copies_exp087s_final_d_exactly(world):
    """D40k starts from something other than EXP-087's arm D at 32,000 (all four files)."""
    rec = _gc(world)
    _, e87, out, _ = world
    src, dst = c87.ckpt_dir(SEED, e87), cells.ckpt_dir(SEED, out)
    for f in CKPT:
        assert (dst / f).read_bytes() == (src / f).read_bytes(), f
        assert rec["source_sha256"][f] == _sha(src / f)
    assert json.loads((dst / "state.json").read_text())["update"] == START
    assert rec["pass"] is True and gatec.passed(SEED, out)
    assert rec["continued_from"] == {"experiment": "EXP-087 arm D", "update": START}


def test_gate_c_fails_when_the_copy_differs_from_the_commit(world):
    """A laptop judge.pt that drifted from the tracked one passes a copy-equals-source check;
    the commit is the reference D32k's records were made with."""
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
    """A seed with no target network or optimizer on the laptop starts D40k half-fresh."""
    (c87.ckpt_dir(SEED, world[1]) / missing).unlink()
    with pytest.raises(SystemExit, match="GATE C FAILED"):
        _gc(world)
    assert json.loads((world[2] / cells.gatec_name(SEED)).read_text())["pass"] is False


def test_gate_c_never_writes_exp087(world):
    before = _tree(world[1])
    _gc(world)
    assert _tree(world[1]) == before


def test_gate_c_keeps_a_started_arm(world):
    """A relaunched chain resets a seed that has already trained past 32,000."""
    _gc(world)
    st = cells.ckpt_dir(SEED, world[2]) / "state.json"
    s = json.loads(st.read_text())
    s["update"] = START + 3
    st.write_text(json.dumps(s))
    before = st.read_bytes()
    assert _gc(world)["pass"] is True and st.read_bytes() == before


@pytest.fixture
def tworld(world, monkeypatch):
    """`world` with Gate C passed, legs shrunk to (3 recorded with the D36k judge, 4 snapshot,
    5 recorded)."""
    for k, v in (("LEGS", (3, 4, 5)), ("RECORD_LEGS", (3, 5)), ("SNAP_UPDATE", 4), ("END", 5),
                 ("MID", 3)):
        monkeypatch.setattr(cells, k, v)
    _gc(world)
    return world


def _trun(tworld, **kw):
    src, _, out, _ = tworld
    return train.run(SEED, "cpu", out, batch=TBATCH, sync_every=1, probe_every=1, src_root=src,
                     **kw)


def test_legs_record_snapshot_and_d36k_judge(tworld):
    """A snapshot leg writes a record, a snapshot or the D36k judge is missing, or a record
    lacks the fields the aggregator checks."""
    recs = _trun(tworld)
    out = tworld[2]
    assert [r["n_updates"] for r in recs] == [3, 5]
    assert not (out / cells.record_name(4, SEED)).exists()
    for f in CKPT:
        assert (cells.snap_dir(SEED, out) / f).exists(), f
    assert json.loads((cells.snap_dir(SEED, out) / "state.json").read_text())["update"] == 4
    mid = cells.mid_dir(SEED, out)
    assert json.loads((mid / "state.json").read_text())["update"] == 3
    r = recs[-1]
    assert r["arm"] == "D" and r["target_depth"] == 2 and r["batch"] == TBATCH
    assert r["max_len_schedule"] == cells.SCHEDULE_LABEL and r["device"] == "cpu"
    assert r["continued_from"] == {"experiment": "EXP-087 arm D", "update": START}
    assert (recs[0]["resumed_from"], r["resumed_from"]) == (START, 4)
    for k in ("s_per_update", "n_exclude", "n_probe", "encoder_drift", "gate_l", "git_commit",
              "loss_last"):
        assert k in r, k


def test_d36k_judge_is_the_checkpoint_at_36000(tworld):
    """The D36k copy must be the judge at MID, not the final one."""
    out = tworld[2]
    src, e87, _, _ = tworld
    _trun(tworld)
    mid = cells.mid_dir(SEED, out)
    assert (mid / "judge.pt").read_bytes() != (cells.ckpt_dir(SEED, out) / "judge.pt").read_bytes()


def test_d36k_snapshot_is_written_before_its_record(tworld, monkeypatch):
    """A crash between the 36,000 record and the D36k copy would leave a finished leg with no
    D36k judge to search."""
    real = train.g81._write_json
    calls = {"n": 0}

    def boom(path, rec):
        if Path(path).name == cells.record_name(3, SEED) and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("crash")
        return real(path, rec)
    monkeypatch.setattr(train.g81, "_write_json", boom)
    with pytest.raises(RuntimeError):
        _trun(tworld)
    mid = cells.mid_dir(SEED, tworld[2])
    assert json.loads((mid / "state.json").read_text())["update"] == 3
    recs = _trun(tworld)
    assert [r["n_updates"] for r in recs] == [3, 5]


def test_a_rerun_skips_finished_legs(tworld):
    _trun(tworld)
    p = tworld[2] / cells.record_name(5, SEED)
    before = p.read_bytes()
    assert _trun(tworld) == [] and p.read_bytes() == before


def test_run_continues_from_the_checkpoint(tworld, monkeypatch):
    """D40k's first leg restarts instead of resuming the copied update-32,000 checkpoint, or a
    leg runs one-move targets or another batch."""
    seen = []
    real = t86.train_to

    def spy(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["update"], n,
                     k["target_depth"], k["batch"]))
        return real(ck, seed, device, n, **k)
    monkeypatch.setattr(train.t86, "train_to", spy)
    monkeypatch.setattr(cells, "BATCH", TBATCH)
    src, _, out, _ = tworld
    train.run(SEED, "cpu", out, sync_every=1, probe_every=1, src_root=src)
    assert seen == [(START, 3, 2, TBATCH), (3, 4, 2, TBATCH), (4, 5, 2, TBATCH)]


def test_run_refuses_without_gate_c(world):
    src, _, out, _ = world
    with pytest.raises(SystemExit, match="no passing Gate C"):
        train.run(SEED, "cpu", out, batch=TBATCH, src_root=src)


# ---------------------------------------------------------------- Task 3: search cells

import os  # noqa: E402

import torch  # noqa: E402

assert evaluate.cells is cells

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


def _write_sets(out, seed, u, k, ok=True):
    out.mkdir(parents=True, exist_ok=True)
    (out / cells.sets_name(seed)).write_text(json.dumps(
        {"seed": seed, "pass": ok, "U": [list(s) for s in u], "K": [list(s) for s in k],
         "distances": {"U": [1] * len(u), "K": [2] * len(k)},
         "sha256": {"U": sets.sets_sha(u), "K": sets.sets_sha(k)}}))


@pytest.fixture
def e87(tmp_path, monkeypatch):
    """A fake EXP-087 out dir with seed 3's random set, D32k at 32,000."""
    root = tmp_path / "e87"
    root.mkdir()
    monkeypatch.setattr(cells, "E87_OUT", root)
    (root / c87.set_name(3)).write_text(json.dumps(
        {"seed": 3, "states": [list(S1), list(S2), list(S1)], "distances": [1, 2, 1],
         "sha256": sets.sets_sha([S1, S2, S1])}))
    _judge_state(c87.arm_root(root), 3, 32000)
    out = tmp_path / "out"
    _judge_state(cells.arm_root(out), 3, 40000)
    _judge_state(cells.mid_root(out), 3, 36000)
    return root, out


def test_fixed_cell_is_exp087s_j4v(e87, monkeypatch):
    """The fixed-depth cell drifts from EXP-087's J4V or loses a field its records carry."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, out = e87
    r = evaluate.run_fixed("D40k", 11, 3, "cpu", out)
    assert (seen["mode"], seen["k"], seen["k_goal"], seen["no_revisit"]) == ("C", 4, 4, True)
    assert seen["depth"] == 11 and seen["cell_depth"] == 11
    assert r["set"] == "fixed" and r["budget"] == 25 and r["judge_updates"] == 40000
    assert r["arm"] == "J4V-D40k" and r["judge"] == "D40k"
    on_disk = json.loads((out / cells.search_name("D40k", 11, 3)).read_text())
    for k in ("depth", "seed", "judge_seed", "k", "k_goal", "mode", "no_revisit", "fired4",
              "judge_updates", "device", "device_name", "torch_version", "limit_states",
              "wall_s", "git_commit", "solved", "success_rate"):
        assert k in on_disk, k


def test_judges_read_their_own_roots_and_updates(e87, monkeypatch):
    """A cell for D36k reads the final judge (or D32k EXP-088's), or accepts another update."""
    root, out = e87
    for judge, want, req in (("D40k", cells.arm_root(out), 40000),
                             ("D36k", cells.mid_root(out), 36000),
                             ("D32k", c87.arm_root(root), 32000)):
        seen = {}
        _fake_search(monkeypatch, seen)
        evaluate.run_fixed(judge, 11, 3, "cpu", out, name=f"x_{judge}.json")
        assert (seen["root"], seen["req"], seen["arm"]) == (want, req, cells.SRC_ARM), judge


def test_rand_cell_uses_exp087s_set_and_the_31_move_budget(e87, monkeypatch):
    """A random cell searches another set than EXP-087's, another budget, or another stream."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, out = e87
    r = evaluate.run_set("D36k", "rand", 3, "cpu", out)
    assert seen["depth"] == 14 and seen["cell_depth"] == 9 and seen["states"] == [S1, S2, S1]
    assert seen["generator"].initial_seed() == 77 and seen["rng_seed"] == 77
    assert r["set"] == "random" and r["budget"] == 31 and r["depth"] is None
    assert r["distances"] == [1, 2, 1] and r["set_sha256"] == sets.sets_sha([S1, S2, S1])
    assert r["per_state_steps"] == [1, None, 1] and r["solved"] == 2
    assert r["optimality"] == 2 / 2
    assert (out / cells.set_cell_name("D36k", "rand", 3)).exists()


@pytest.mark.parametrize("kind", ["U", "K"])
def test_u_and_k_cells_use_their_sets_and_record_their_sha(e87, monkeypatch, kind):
    """A U cell searching K's states (or the reverse), or a record whose sha does not name its
    set."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _, out = e87
    _write_sets(out, 3, [S1, S2], [S2, S2, S1])
    r = evaluate.run_set("D40k", kind, 3, "cpu", out)
    want = [S1, S2] if kind == "U" else [S2, S2, S1]
    assert seen["states"] == want and seen["depth"] == 14
    assert r["set"] == kind and r["budget"] == 31
    assert r["set_sha256"] == sets.sets_sha(want)
    assert r["distances"] == ([1, 1] if kind == "U" else [2, 2, 2])


def test_u_and_k_cells_refuse_a_sets_record_that_failed(e87, monkeypatch):
    seen = {}
    _fake_search(monkeypatch, seen)
    _, out = e87
    _write_sets(out, 3, [S1], [S2], ok=False)
    with pytest.raises(SystemExit, match="failed Gate V or Gate S"):
        evaluate.run_set("D40k", "U", 3, "cpu", out)
    assert not (out / cells.set_cell_name("D40k", "U", 3)).exists()


def test_set_cell_refuses_an_unknown_kind(e87):
    with pytest.raises(SystemExit, match="kind"):
        evaluate.run_set("D40k", "X", 3, "cpu", e87[1])


def test_search_pending_is_the_84_cells_long_first_and_skips_finished(tmp_path):
    """The pool starts the short depth-9 cells first, reruns a finished cell, or schedules a
    cell the spec does not (D36k on U or K, D32k anywhere)."""
    (tmp_path / cells.set_cell_name("D40k", "U", 0)).write_text("{}")
    (tmp_path / cells.search_name("D40k", 9, 5)).write_text("{}")
    jobs = evaluate.pending(tmp_path)
    assert len(jobs) == 84 - 2
    kinds = [j[0] for j in jobs]
    assert kinds == sorted(kinds, key=["set", "fixed"].index)
    assert [j[2] for j in jobs if j[0] == "fixed"] == [11] * 24 + [9] * 11
    want_sets = {("D36k", "rand"), ("D40k", "rand"), ("D40k", "U"), ("D40k", "K")}
    assert {(j[1], j[2]) for j in jobs if j[0] == "set"} == want_sets
    want_fixed = {("D36k", 11), ("D40k", 11), ("D40k", 9)}
    assert {(j[1], j[2]) for j in jobs if j[0] == "fixed"} == want_fixed
    assert ("set", "D40k", "U", 0) not in jobs and ("fixed", "D40k", 9, 5) not in jobs


def _driver(tmp_path, script, *argv):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, "-u", str(EXP / script), "--device", "cpu",
                           "--out-dir", str(tmp_path), *argv], env=env, capture_output=True,
                          text=True, timeout=240)


def test_search_workers_run_each_cell_in_a_spawned_process(tmp_path):
    """The search pool is not forced to spawn, or a worker cannot pickle its job. With no judges
    and no sets in the folder, every job fails inside a worker."""
    r = _driver(tmp_path, "evaluate.py", "--workers", "2")
    assert "84 cells, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


def test_train_workers_run_each_seed_in_a_spawned_process(tmp_path):
    r = _driver(tmp_path, "train.py", "--workers", "2")
    assert "12 seeds, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


# ---------------------------------------------------------------- Task 4: Gates R, H, V40, pre-flight


def test_picks_are_fixed_and_distinct():
    """A pick that moves between runs, or a gate that replays one seed twice."""
    assert gater.train_picks() == GATE_R_TRAIN
    assert gater.search_picks() == GATE_R_SEARCH
    assert gateh.search_picks() == GATE_H_SEARCH
    assert gateh.train_picks() == GATE_H_TRAIN
    for picks in (GATE_R_TRAIN, GATE_H_TRAIN, [s for _, s in GATE_R_SEARCH],
                  [s for _, s in GATE_H_SEARCH]):
        assert len(set(picks)) == 2


# Computed once from random.Random(88 + k).sample(range(12), 2) on 2026-12-08 and pinned.
GATE_R_TRAIN = [3, 1]
GATE_R_SEARCH = [("d11", 1), ("rand", 9)]
GATE_H_SEARCH = [("d11", 6), ("U", 3)]
GATE_H_TRAIN = [1, 9]


class _J:
    def __init__(self, v):
        self.v = v

    def state_dict(self):
        return {"w": torch.tensor([self.v])}


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_r_train_replays_exp087s_snapshot_to_32000(tmp_path, monkeypatch, v, want):
    """Gate R (train) replays the wrong snapshot, to the wrong update, with one-move targets or
    another batch, or reports a replay that differs as equal."""
    e87 = tmp_path / "e87"
    for s in gater.train_picks():
        snap = c87.snap_dir(s, e87)
        snap.mkdir(parents=True)
        (snap / "state.json").write_text(json.dumps({"update": 31751, "seed": s}))
        torch.save({"w": torch.tensor([1.0])}, c87.ckpt_dir(s, e87) / "judge.pt")
    monkeypatch.setattr(gatec, "sets", lambda s: (set(), ["p"], None))
    seen = []

    def fake_train_to(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["seed"], n,
                     k["target_depth"], k["batch"]))
        return _J(v), {}
    monkeypatch.setattr(gater.t86, "train_to", fake_train_to)
    gater.run_train("cpu", tmp_path / "out", e87_out=e87)
    assert seen == [(s, 32000, 2, 222) for s in GATE_R_TRAIN]
    for s in GATE_R_TRAIN:
        assert json.loads((tmp_path / "out" / cells.r_train_name(s)).read_text())["equal"] is want


def test_gate_r_search_replays_d32k_into_its_own_records(tmp_path, monkeypatch):
    """Gate R (search) overwrites EXP-087's tracked records, evaluates another judge, or runs
    without the record it must match."""
    e87 = tmp_path / "e87"
    e87.mkdir()
    seen = []
    monkeypatch.setattr(evaluate, "run_fixed", lambda judge, d, s, device, out, name, root:
                        seen.append(("fixed", judge, d, s, name, root)))
    monkeypatch.setattr(evaluate, "run_set", lambda judge, kind, s, device, out, name, root:
                        seen.append(("set", judge, kind, s, name, root)))
    with pytest.raises(SystemExit, match="missing"):
        gater.run_search("cpu", tmp_path / "out", e87_out=e87)
    (s1, s2) = [s for _, s in GATE_R_SEARCH]
    (e87 / c87.search_name("D32k", 11, s1)).write_text("{}")
    (e87 / c87.random_name("D32k", s2)).write_text("{}")
    gater.run_search("cpu", tmp_path / "out", e87_out=e87)
    root = c87.arm_root(e87)
    assert seen == [("fixed", "D32k", 11, s1, cells.r_search_name("d11", s1), root),
                    ("set", "D32k", "rand", s2, cells.r_search_name("rand", s2), root)]


def test_same_cell_ignores_labels_but_not_results():
    a = {"arm": "J4V-D32k", "solved": 60, "wall_s": 1, "git_commit": "x", "set": "random"}
    assert gater.same_cell(a, {**a, "wall_s": 9, "git_commit": "y"})
    assert not gater.same_cell(a, {**a, "solved": 61})
    assert not gater.same_cell(a, {**a, "per_state_steps": [1]})


def test_gate_h_a_replays_one_d11_and_one_u_cell(tmp_path, monkeypatch):
    """Gate H (a) replays a cell that was never run, the wrong set, or writes over the run's own
    record."""
    seen = []
    monkeypatch.setattr(evaluate, "run_fixed", lambda judge, d, s, device, out, name:
                        seen.append(("fixed", judge, d, s, name)))
    monkeypatch.setattr(evaluate, "run_set", lambda judge, kind, s, device, out, name:
                        seen.append(("set", judge, kind, s, name)))
    with pytest.raises(SystemExit, match="missing"):
        gateh.run_a("cpu", tmp_path)
    (s1, s2) = [s for _, s in GATE_H_SEARCH]
    (tmp_path / cells.search_name("D40k", 11, s1)).write_text("{}")
    (tmp_path / cells.set_cell_name("D40k", "U", s2)).write_text("{}")
    gateh.run_a("cpu", tmp_path)
    assert seen == [("fixed", "D40k", 11, s1, cells.h_search_name("d11", s1)),
                    ("set", "D40k", "U", s2, cells.h_search_name("U", s2))]


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_h_b_replays_from_39751_to_40000(tmp_path, monkeypatch, v, want):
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
    assert seen == [(39751, 40000, 2, 222)] * 2
    for s in gateh.train_picks():
        assert json.loads((tmp_path / cells.h_train_name(s)).read_text())["equal"] is want


def _v40_world(out, bad_seed=None, update=40000):
    for s in cells.SEEDS:
        ck = cells.ckpt_dir(s, out)
        ck.mkdir(parents=True, exist_ok=True)
        rs = [3, [s, 1, 2], None]
        (out / cells.sets_name(s)).write_text(json.dumps({"replay_state_u40000": rs}))
        got = [3, [s, 1, 9], None] if s == bad_seed else rs
        (ck / "state.json").write_text(json.dumps({"update": update, "random_state": got}))


def test_gate_v_40000_passes_on_equal(tmp_path):
    _v40_world(tmp_path)
    r = gatev.check(tmp_path)
    assert r["pass"] is True and json.loads((tmp_path / cells.GATE_V40_NAME).read_text()) == r


def test_gate_v_40000_fails_on_a_different_random_state(tmp_path):
    """Training drifted from the replay the sets came from, and the never-seen claim stands."""
    _v40_world(tmp_path, bad_seed=5)
    r = gatev.check(tmp_path)
    assert r["pass"] is False and r["per_seed"]["5"] is False and r["per_seed"]["4"] is True


def test_gate_v_40000_fails_on_an_unfinished_arm(tmp_path):
    _v40_world(tmp_path, update=39751)
    assert gatev.check(tmp_path)["pass"] is False


@pytest.mark.parametrize("fresh,ok", [("a:b", True), ("a:c", False)])
def test_preflight_flags_a_nondeterministic_build(tmp_path, fresh, ok):
    """A builder that draws other sets in a fresh process (the laptop's search would run other
    cubes than the record names) does not stop the launch."""
    (tmp_path / cells.sets_name(0)).write_text(json.dumps({"sha256": {"U": "a", "K": "b"}}))
    r = preflight.run("cpu", tmp_path, sha_fn=lambda seed: fresh)
    assert r["builder_deterministic"] is ok and r["launch_ok"] is ok
    assert json.loads((tmp_path / cells.PREFLIGHT_NAME).read_text()) == r


# ---------------------------------------------------------------- Task 5: aggregator

assert agg.cells is cells
SEEDS = list(cells.SEEDS)
COMMIT = "c088"
QUOTA_DISTANCES = [d for d in cells.SET_DEPTHS for _ in range(cells.QUOTAS[d])]


def _e87_rate(name):
    return json.loads((cells.E87_OUT / name).read_text())["success_rate"]


def _steps(k, n=200):
    """k solved (in 5 steps) then n - k unsolved."""
    return [5] * k + [None] * (n - k)


def _wj(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def _cell(judge, seed, solved, **extra):
    return {"arm": f"J4V-{judge}", "judge": judge, "seed": seed, "judge_seed": seed, "k": 4,
            "k_goal": 4, "mode": "C", "no_revisit": True,
            "judge_updates": cells.judge_updates(judge), "device": "cpu", "limit_states": None,
            "n": 200, "solved": solved, "success_rate": solved / 200, "optimality": 0.9,
            "mean_steps": 5.0, "goal_fired_frac": 0.5, "wall_s": 100.0,
            "git_commit": COMMIT, **extra}


def _set_cell(judge, kind, seed, solved, states_sha, distances):
    return _cell(judge, seed, solved, depth=None, set="random" if kind == "rand" else kind,
                 budget=31, per_state_steps=_steps(solved), distances=distances,
                 set_sha256=states_sha)


def write_world(out, *, d11=0.05, d9=0.0, rand=0.04, gap_k=20, margin=0.40, jitter=True,
                gate_v=True, v40=True, r_equal=True, h_equal=True, sets_ok=True):
    """Every EXP-088 record for 12 seeds, against the real tracked EXP-087 records. d11, d9 and
    rand are D40k's mean gains over D32k; gap_k is K's solved count over U's for D40k. With
    jitter, the per-seed gains vary by +-1 state so the sign-flip p is not degenerate."""
    e87 = cells.E87_OUT
    for s in SEEDS:
        j = (s % 3 - 1) if jitter else 0
        _wj(out / cells.gatec_name(s), {"seed": s, "pass": True, "git_commit": COMMIT})
        u = [(9, "u", s, i) for i in range(200)]
        k = [(9, "k", s, i) for i in range(200)]
        rs = [3, [s, 7], None]
        _wj(out / cells.sets_name(s), {
            "seed": s, "pass": sets_ok, "gate_v": {f"u{p}": gate_v for p in cells.V_POINTS},
            "gate_s": {"pass": sets_ok, "bad": []}, "replay_state_u40000": rs,
            "U": [list(x) for x in u], "K": [list(x) for x in k],
            "distances": {"U": QUOTA_DISTANCES, "K": QUOTA_DISTANCES},
            "sha256": {"U": sets.sets_sha(u), "K": sets.sets_sha(k)},
            "n_seen": {"32000": 1_900_000, "40000": 2_200_000},
            "unseen_by_distance": {"9": 29000, "10": 255000},
            "rand_seen": {"32000": [i % 2 == 0 for i in range(200)],
                          "40000": [i % 3 != 0 for i in range(200)]},
            "git_commit": COMMIT})
        _wj(cells.ckpt_dir(s, out) / "state.json",
            {"update": 40000, "random_state": rs if v40 else [3, [s, 8], None]})
        base = json.loads((e87 / c87.record_name(32000, s)).read_text())
        for upd in cells.RECORD_LEGS:
            gl = {**base["gate_l"], "margin": margin}
            _wj(out / cells.record_name(upd, s), {
                **base, "n_updates": upd, "gate_l": gl, "git_commit": COMMIT,
                "continued_from": {"experiment": "EXP-087 arm D", "update": 32000}})
        for judge, depth, gain in (("D40k", 11, d11), ("D40k", 9, d9), ("D36k", 11, d11 / 2)):
            ref = round(_e87_rate(c87.search_name("D32k", depth, s)) * 200)
            n = min(200, max(0, ref + round(gain * 200) + j))
            _wj(out / cells.search_name(judge, depth, s),
                _cell(judge, s, n, depth=depth, set="fixed", budget=2 * depth + 3))
        rset = json.loads((e87 / c87.set_name(s)).read_text())
        ref = round(_e87_rate(c87.random_name("D32k", s)) * 200)
        for judge, gain in (("D40k", rand), ("D36k", rand / 2)):
            n = min(200, max(0, ref + round(gain * 200) + j))
            _wj(out / cells.set_cell_name(judge, "rand", s),
                _set_cell(judge, "rand", s, n, rset["sha256"], rset["distances"]))
        _wj(out / cells.set_cell_name("D40k", "U", s),
            _set_cell("D40k", "U", s, 80, sets.sets_sha(u), QUOTA_DISTANCES))
        _wj(out / cells.set_cell_name("D40k", "K", s),
            _set_cell("D40k", "K", s, 80 + gap_k + j, sets.sets_sha(k), QUOTA_DISTANCES))
    for s in gater.train_picks():
        _wj(out / cells.r_train_name(s), {"arm": "D", "seed": s, "device": "cpu",
                                          "equal": r_equal, "git_commit": COMMIT})
    for kind, s in gater.search_picks():
        src = json.loads((e87 / gater.source_name(kind, s)).read_text())
        _wj(out / cells.r_search_name(kind, s), {**src, "git_commit": COMMIT, "wall_s": 1.0})
    for kind, s in gateh.search_picks():
        src = json.loads((out / gateh.source_name(kind, s)).read_text())
        if not h_equal:
            src = {**src, "solved": src["solved"] + 1}
        _wj(out / cells.h_search_name(kind, s), src)
    for s in gateh.train_picks():
        _wj(out / cells.h_train_name(s), {"arm": "D", "seed": s, "device": "cpu", "equal": True,
                                          "git_commit": COMMIT})
    _wj(out / cells.PREFLIGHT_NAME, {"launch_ok": True, "builder_deterministic": True,
                                      "git_commit": COMMIT})
    return out


def _run(tmp_path, **kw):
    return agg.run_all(write_world(tmp_path / "out", **kw))


V = "VERDICT: "


def test_verdict_has_every_row_of_spec_section_7():
    """A label drifted from the spec's table, or a row is missing (spec amended 2026-12-08:
    CONFIRMED (SMALL) with the guard tripped is STILL PAYS AT DEPTH 11, COSTS DEPTH 9)."""
    ok = (True,) * 6
    f = agg.verdict
    assert f(False, *ok[1:], "CONFIRMED", 0.0, 0.1, False) == "VOID"
    assert f(True, False, *ok[2:], "CONFIRMED", 0.0, 0.1, False) == \
        "VOID (REPLAY NOT THE TRAINING STREAM)"
    assert f(True, True, False, *ok[3:], "CONFIRMED", 0.0, 0.1, False) == \
        "VOID (REFERENCE NOT REPRODUCED)"
    assert f(True, True, True, False, True, True, "CONFIRMED", 0.0, 0.1, False) == \
        "VOID (SETS WRONG)"
    assert f(True, True, True, True, False, True, "CONFIRMED", 0.0, 0.1, False) == \
        "VOID (NOT REPRODUCIBLE)"
    assert f(*ok[:5], False, "CONFIRMED", 0.0, 0.1, False) == "UNRESOLVED (ARM UNTRAINED)"
    assert f(*ok, "CONFIRMED", 0.0, 0.1, True) == \
        "TWO-MOVE TRAINING STILL PAYS AT DEPTH 11, COSTS DEPTH 9"
    assert f(*ok, "CONFIRMED (SMALL)", 0.0, 0.02, True) == \
        "TWO-MOVE TRAINING STILL PAYS AT DEPTH 11, COSTS DEPTH 9"
    assert f(*ok, "CONFIRMED", 0.0, 0.1, False) == "TWO-MOVE TRAINING STILL PAYS AT 40,000"
    assert f(*ok, "CONFIRMED (SMALL)", 0.0, 0.02, False) == \
        "TWO-MOVE TRAINING STILL PAYS, BY LESS THAN 0.03"
    assert f(*ok, "REFUTED", 0.2, 0.03, False) == "UNRESOLVED (GAIN BELOW RESOLUTION)"
    assert f(*ok, "REFUTED", 0.2, 0.03, True) == "UNRESOLVED (GAIN BELOW RESOLUTION)"
    assert f(*ok, "REFUTED", 0.2, 0.01, True) == "MORE TWO-MOVE TRAINING COSTS DEPTH 9"
    assert f(*ok, "REFUTED", 0.9, -0.01, False) == "TWO-MOVE GAIN SATURATES BY 32,000"


def test_generalisation_has_every_row_and_is_absent_when_voided_or_untrained():
    g = agg.generalisation
    assert g(False, True, "CONFIRMED", 0.0, 0.06) == "SEEN CUBES EASIER BY 0.05 OR MORE"
    assert g(False, True, "CONFIRMED (SMALL)", 0.0, 0.04) == "SEEN CUBES EASIER, BY LESS THAN 0.05"
    assert g(False, True, "REFUTED", 0.1, 0.05) == "UNRESOLVED (GAP BELOW RESOLUTION)"
    assert g(False, True, "REFUTED", 0.5, 0.01) == "NO SEEN/UNSEEN GAP OF 0.05"
    assert g(True, True, "CONFIRMED", 0.0, 0.06) is None
    assert g(False, False, "CONFIRMED", 0.0, 0.06) is None


def test_claim_verdict_uses_its_bar():
    """Claim 3's bar is 0.05, Claims 1 and 2's 0.03."""
    d = [0.04] * 12
    assert agg.claim_verdict(d, 0.03)[0] == "CONFIRMED"
    assert agg.claim_verdict(d, 0.05)[0] == "CONFIRMED (SMALL)"
    assert agg.claim_verdict([-0.04] * 12, 0.03)[0] == "REFUTED"


def test_a_clean_world_reads_still_pays(tmp_path):
    r = _run(tmp_path)
    assert r["verdict"] == "TWO-MOVE TRAINING STILL PAYS AT 40,000"
    assert r["generalisation"] == "SEEN CUBES EASIER BY 0.05 OR MORE"
    assert any(l.startswith(V + r["verdict"]) for l in r["lines"])


def test_claim_1_reads_d32k_from_exp087(tmp_path):
    """D32k at depth 11 must come from EXP-087's tracked records: a reversed gain refutes."""
    r = _run(tmp_path, d11=-0.05)
    assert r["claims"]["1"][0] == "REFUTED" and r["claims"]["1"][2] < -0.04
    assert r["verdict"] == "TWO-MOVE GAIN SATURATES BY 32,000"


def test_claim_3_is_k_minus_u_for_d40k_with_bar_005(tmp_path):
    assert _run(tmp_path, gap_k=8)["generalisation"] == "SEEN CUBES EASIER, BY LESS THAN 0.05"
    assert _run(tmp_path / "b", gap_k=-10)["generalisation"] == "NO SEEN/UNSEEN GAP OF 0.05"


def test_claims_2_and_3_never_change_the_main_verdict(tmp_path):
    r = _run(tmp_path, d11=0.0, rand=0.1, gap_k=40)
    assert r["claims"]["2"][0] == "CONFIRMED"
    assert r["verdict"] == "TWO-MOVE GAIN SATURATES BY 32,000"


def test_the_guard_trips_on_a_depth_9_drop(tmp_path):
    r = _run(tmp_path, d9=-0.08)
    assert r["verdict"] == "TWO-MOVE TRAINING STILL PAYS AT DEPTH 11, COSTS DEPTH 9"


@pytest.mark.parametrize("kw", [{"gate_v": False}, {"v40": False}])
def test_a_failed_gate_v_voids(tmp_path, kw):
    """Gate V failing before training, or the 40,000 random state differing from the replay."""
    r = _run(tmp_path, **kw)
    assert r["verdict"] == "VOID (REPLAY NOT THE TRAINING STREAM)" and r["generalisation"] is None


@pytest.mark.parametrize("how", ["sets_fail", "quota", "overlap", "u_sha", "rand_sha"])
def test_a_failed_gate_s_voids(tmp_path, how):
    out = write_world(tmp_path / "out", sets_ok=how != "sets_fail")
    p = out / cells.sets_name(4)
    rec = json.loads(p.read_text())
    if how == "quota":
        rec["distances"]["U"] = [10] + rec["distances"]["U"][1:]
    elif how == "overlap":
        rec["K"][0] = rec["U"][0]
        rec["sha256"]["K"] = sets.sets_sha([tuple(x) for x in rec["K"]])
        q = out / cells.set_cell_name("D40k", "K", 4)  # the K cell searched the tampered set
        q.write_text(json.dumps({**json.loads(q.read_text()), "set_sha256": rec["sha256"]["K"]}))
    p.write_text(json.dumps(rec))
    if how == "u_sha":
        q = out / cells.set_cell_name("D40k", "U", 4)
        c = json.loads(q.read_text())
        q.write_text(json.dumps({**c, "set_sha256": "x"}))
    if how == "rand_sha":
        q = out / cells.set_cell_name("D36k", "rand", 4)
        c = json.loads(q.read_text())
        q.write_text(json.dumps({**c, "set_sha256": "x"}))
    assert agg.run_all(out)["verdict"] == "VOID (SETS WRONG)"


def test_a_gate_r_mismatch_voids(tmp_path):
    assert _run(tmp_path, r_equal=False)["verdict"] == "VOID (REFERENCE NOT REPRODUCED)"


def test_a_gate_r_search_mismatch_voids(tmp_path):
    out = write_world(tmp_path / "out")
    kind, s = gater.search_picks()[1]
    p = out / cells.r_search_name(kind, s)
    p.write_text(json.dumps({**json.loads(p.read_text()), "per_state_steps": [None] * 200}))
    assert agg.run_all(out)["verdict"] == "VOID (REFERENCE NOT REPRODUCED)"


def test_a_gate_h_mismatch_voids(tmp_path):
    assert _run(tmp_path, h_equal=False)["verdict"] == "VOID (NOT REPRODUCIBLE)"


def test_untrained_d40k_is_unresolved(tmp_path):
    r = _run(tmp_path, margin=0.10)
    assert r["verdict"] == "UNRESOLVED (ARM UNTRAINED)" and r["generalisation"] is None


def test_a_failed_gate_c_is_void(tmp_path):
    out = write_world(tmp_path / "out")
    _wj(out / cells.gatec_name(3), {"seed": 3, "pass": False, "git_commit": COMMIT})
    assert agg.run_all(out)["verdict"] == "VOID"


@pytest.mark.parametrize("name,field,bad", [
    (lambda: cells.set_cell_name("D40k", "U", 2), "budget", 25),
    (lambda: cells.set_cell_name("D40k", "K", 2), "set", "U"),
    (lambda: cells.search_name("D36k", 11, 2), "judge_updates", 40000),
    (lambda: cells.record_name(40000, 2), "batch", 1000),
    (lambda: cells.record_name(36000, 2), "n_updates", 40000),
])
def test_a_record_that_is_not_the_registered_cell_is_refused(tmp_path, name, field, bad):
    out = write_world(tmp_path / "out")
    p = out / name()
    p.write_text(json.dumps({**json.loads(p.read_text()), field: bad}))
    with pytest.raises(SystemExit, match=field):
        agg.run_all(out)


def test_every_exp088_record_must_come_from_one_checkout(tmp_path):
    out = write_world(tmp_path / "out")
    p = out / cells.set_cell_name("D40k", "K", 7)
    p.write_text(json.dumps({**json.loads(p.read_text()), "git_commit": "other"}))
    with pytest.raises(SystemExit, match="more than one checkout"):
        agg.run_all(out)


def test_reported_block_has_the_seen_unseen_split_of_exp087s_random_cubes(tmp_path):
    """The split needs D32k's EXP-087 outcomes by rand_seen at 32,000 and D40k's by 40,000."""
    r = _run(tmp_path)
    text = "\n".join(r["reported"])
    e87 = cells.E87_OUT
    hit = n = 0
    for s in SEEDS:
        rec = json.loads((e87 / c87.random_name("D32k", s)).read_text())
        for i, t in enumerate(rec["per_state_steps"]):
            if i % 2 == 0:
                n += 1
                hit += t is not None
    assert f"D32k seen by 32,000 {hit / n:.4f} (n {n})" in text
    assert "D40k seen by 40,000" in text and "never seen by 40,000" in text
    assert "U by distance" in text and "K by distance" in text
    assert "D36k - D32k d11" in text and "coverage" in text


# ---------------------------------------------------------------- Task 6: chain and watcher

import re  # noqa: E402

# Windows has a bash (Git) that cannot run the Linux stubs; the watcher only runs on the VPS,
# and the laptop's check stage runs this file (EXP-087's first launch stopped on this, 38e71e7).
_NO_BASH = sys.platform == "win32" or shutil.which("bash") is None
needs_bash = pytest.mark.skipif(_NO_BASH, reason="the watcher is a VPS bash script")


def _chain():
    return (EXP / "chain088.ps1").read_text()


def _block(text, start, end):
    return text[text.index(f'"{start}" {{'):text.index(f'"{end}" {{')]


def test_chain_has_every_stage_in_spec_order():
    """A stage missing or out of order: training before Gate R, the sets or the pre-flight; the
    search before Gate V at 40,000; Gate R (search) after training."""
    text = _chain()
    order = re.search(r'\$order = @\(([^)]*)\)', text).group(1)
    assert [s.strip().strip('"') for s in order.split(",")] == [
        "check", "gatec", "gater", "sets", "preflight", "gaters", "train", "gatev", "search",
        "gateha", "gatehb", "aggregate"]
    stages = re.findall(r'Stage "(\w+)" "([\w.]+)" @\(([^)]*)\)', text)
    assert [(s, f) for s, f, _ in stages] == [
        ("gater", "gater.py"), ("preflight", "preflight.py"), ("gaters", "gater.py"),
        ("train", "train.py"), ("search", "evaluate.py"), ("gateha", "gateh.py"),
        ("gatehb", "gateh.py")]
    inline = re.findall(r'Inline "(\w+)" "([\w.]+)"', text)
    assert inline == [("gatec", "gatec.py"), ("sets", "sets.py"), ("gatev", "gatev.py")]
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
    assert 'Inline "sets" "sets.py" @("--workers", "4"' in text
    assert "test_exp088.py" in text and "verdict088.txt" in text and "chain088.log" in text


def test_inline_returns_only_the_exit_code():
    """A PowerShell function returns all uncaptured output: an unsilenced Say inside Inline
    turns the caller's exit code into an array and every voiding gate reads as failed."""
    body = _chain().split("function Inline")[1].split("\n}\n")[0]
    says = [line for line in body.splitlines() if line.strip().startswith("Say ")]
    assert says and all(line.rstrip().endswith("| Out-Null") for line in says)


def test_check_requires_exp087s_torch_version_and_laptop_files():
    block = _block(_chain(), "check", "gatec")
    assert "torch_version" in block and "exp087_J4V-D32k_d11_s0.json" in block
    assert 'Say "STOP: torch' in block
    for f in ("'jt.pt'", "'opt.pt'", "'snap_u31751'", "exp087_randset_s"):
        assert f in block, f


def test_a_failed_gate_r_train_stops_the_chain_before_training():
    block = _block(_chain(), "gater", "sets")
    assert "exp088_R_D_s" in block and "equal" in block
    assert 'Say "STOP: Gate R (train) failed' in block and "exit 1" in block
    assert all(cells.r_train_name(s).startswith("exp088_R_D_s") for s in gater.train_picks())


def test_a_nondeterministic_builder_stops_before_training():
    block = _block(_chain(), "preflight", "train")
    assert "launch_ok" in block and 'Say "STOP: set builder not deterministic' in block


def _deliberate_stops(text):
    return [m for m in re.findall(r'Say \(?"(STOP: [^"]*)"', text) if "$name" not in m]


def test_every_deliberate_stop_reads_as_one_to_the_watcher():
    stops = _deliberate_stops(_chain())
    for want in ("STOP: neuromorphic", "STOP: EXP-087", "STOP: torch", "STOP: tests failed",
                 "STOP: Gate C failed", "STOP: Gate R (train) failed",
                 "STOP: Gate V or Gate S failed", "STOP: set builder not deterministic",
                 "STOP: Gate V failed at 40,000", "STOP: the aggregate"):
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
    """watch088.sh against a stub ssh answering `status` (None: unreachable) and recording each
    launch, and a stub push recording each message. State persists in tmp_path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    (bin_ / "ssh").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{tmp_path / "ssh.log"}"\n'
        f'case "$*" in *launch088*) echo launch >> "{log}"; exit 0;; esac\n'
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
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "WATCH088_SLEEP": "0",
           "WATCH088_ROUNDS": str(rounds), "WATCH088_STATE": str(state),
           "WATCH088_PUSH": str(bin_ / "push")}
    r = subprocess.run(["bash", str(EXP / "watch088.sh")], env=env, capture_output=True,
                       text=True, timeout=60)
    calls = log.read_text().split("\n") if log.exists() else []
    crashes = (state / "crashes").read_text().strip() if (state / "crashes").exists() else "0"
    return r.returncode, [c for c in calls if c], crashes


BOOT = "boot 2026-12-09 01:00:00"
DEAD = f"False|py 0|ch 0|T 3|S 0|H 0|{BOOT}|2026-12-09 02:00:00 STOP: stage train failed"


@needs_bash
def test_watcher_relaunches_a_crashed_chain_and_stops_after_three(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=5)
    assert code == 4 and crashes == "3"
    assert calls.count("launch") == 2 and calls[-1] == "push EXP-088: third crash, not relaunching"


@needs_bash
def test_watcher_never_relaunches_on_an_unreachable_laptop(tmp_path):
    code, calls, crashes = _watch(tmp_path, None, rounds=4)
    assert code == 5 and crashes == "0" and calls == ["push EXP-088: laptop unreachable"]


@needs_bash
def test_watcher_relaunches_after_a_reboot_without_counting_a_crash(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=1, boot="boot 2026-12-08 01:00:00")
    assert calls == ["launch"] and crashes == "0"


@needs_bash
def test_watcher_exits_on_a_verdict(tmp_path):
    code, calls, _ = _watch(tmp_path, f"True|py 0|ch 0|T 12|S 84|H 8|{BOOT}|chain done",
                            rounds=2)
    assert code == 0 and calls == ["push EXP-088: verdict ready"]


@needs_bash
def test_watcher_pushes_a_gate_v_stop_without_relaunching(tmp_path):
    status = (f"False|py 0|ch 0|T 12|S 0|H 2|{BOOT}|2026-12-09 01:30:00 STOP: Gate V failed "
              f"at 40,000, training is not the replayed stream; see stage_gatev.log")
    code, calls, crashes = _watch(tmp_path, status, rounds=2)
    assert code == 3 and calls == ["push EXP-088: chain stopped"] and crashes == "0"


@needs_bash
def test_watcher_polls_the_laptop_exp088_checkout(tmp_path):
    _watch(tmp_path, f"False|py 4|ch 1|T 0|S 0|H 0|{BOOT}|stage train", rounds=1)
    sent = (tmp_path / "ssh.log").read_text()
    assert "experiments\\088_two_move_40k\\status088.ps1" in sent


def test_status_counts_this_runs_records():
    text = (EXP / "status088.ps1").read_text()
    assert "088_two_move_40k\\outputs" in text and "verdict088.txt" in text
    assert '"exp088_D_u40000_s*.json"' in text and '"exp088_J4V-*.json"' in text
    assert '"exp088_Hb_*.json"' in text and "chain088" in text
    assert "087" not in text


# ---------------------------------------------------------------- Final review fixes


def _tie(counts):
    """Per-seed success-rate differences whose solved counts sum exactly to the bar times 2400,
    built the way the aggregator builds them (two float rates subtracted)."""
    return [(c + 80) / 200 - 80 / 200 for c in counts]


TIE_003 = [8, 6, 2, 8, 6, 3, 7, 8, 6, 4, 7, 7]          # sums to 72: mean exactly 0.03
TIE_005 = [11, 7, 11, 8, 7, 10, 10, 10, 19, 12, 8, 7]   # sums to 120: mean exactly 0.05


def test_a_mean_exactly_on_the_bar_reads_as_on_the_bar():
    """Final review Important 1: float means of rate differences land one ULP below a bar the
    counts reach exactly (0.02999999999999997), so a gain of exactly 0.03 read as SMALL and a
    non-significant one as SATURATES, against spec section 7's "mean >= 0.03"."""
    assert sum(TIE_003) == 72 and sum(TIE_005) == 120
    assert agg.claim_verdict(_tie(TIE_003), agg.C_MIN)[0] == "CONFIRMED"
    assert agg.claim_verdict(_tie(TIE_005), agg.C3_MIN)[0] == "CONFIRMED"
    m1 = __import__("statistics").mean(_tie(TIE_003))
    assert agg.verdict(*(True,) * 6, "REFUTED", 0.2, m1, False) == \
        "UNRESOLVED (GAIN BELOW RESOLUTION)"
    m3 = __import__("statistics").mean(_tie(TIE_005))
    assert agg.generalisation(False, True, "REFUTED", 0.2, m3) == \
        "UNRESOLVED (GAP BELOW RESOLUTION)"


def test_the_guard_trips_at_exactly_minus_005():
    """The guard's "at or below -0.05" must hold for a drop that sums exactly to it."""
    drop = [-x for x in _tie(TIE_005)]
    assert agg.guard_trips(drop) is True


def test_seen_is_exactly_what_train_step_receives(tmp_path, monkeypatch):
    """Final review Important 2: the seen set must equal the batches train_judge hands to
    train_step, recorded from inside the real training loop, so a src change that augments or
    reshapes the batch breaks this test instead of silently changing what U means."""
    got = []
    real = vi.train_step

    def rec(judge, jt, opt, states, *a, **k):
        got.append(list(states))
        return real(judge, jt, opt, states, *a, **k)
    monkeypatch.setattr(vi, "train_step", rec)
    _tiny_run(tmp_path)
    assert len(got) == 4
    seen_k, late, _ = sets.replay(SEED, BASE, FULL, (4,), k_by=2, plan=TINY_PLAN)
    early = {s for b in got[:2] for s in b}
    assert seen_k == early
    assert late == {s for b in got[2:] for s in b} - early
