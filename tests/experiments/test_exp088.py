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


sets = _load("exp088_sets", EXP / "sets.py")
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
