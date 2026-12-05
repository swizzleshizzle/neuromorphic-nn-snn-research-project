"""Tests for EXP-087 (EXP-086's arm D continued to 32,000 updates, and uniformly random cubes at a
fixed 31-move budget). Each docstring names the defect it catches."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move
from neuromorphic.envs.cube_distance import ExactBFSDistance

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "087_two_move_longer"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One module instance for every EXP-087 driver, so a monkeypatched constant reaches them all.
train = _load("exp087_train", EXP / "train.py")
gatec = train.gatec
randset = gatec.randset
cells = gatec.cells
t86 = train.t86
vi = t86.vi


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _fake_states(n=5000):
    return [(i,) for i in range(1, n + 1)]


# ---------------------------------------------------------------- Task 1: cells and the random set


def test_constants_are_the_spec_values():
    """A constant drifted from spec section 2 or the plan's Global Constraints."""
    assert (cells.START, cells.END) == (24000, 32000)
    assert cells.LEGS == (28000, 31751, 32000)
    assert cells.RECORD_LEGS == (28000, 32000)
    assert cells.SNAP_UPDATE == 31751
    assert cells.ARM == "D"
    assert cells.JUDGES == ("D32k", "D24k", "O24k")
    assert cells.DEPTHS == (9, 11)
    assert (cells.BUDGET_DEPTH, cells.BUDGET) == (14, 31)
    assert cells.BUDGET == 2 * cells.BUDGET_DEPTH + 3
    assert cells.N_RANDOM == 200
    assert cells.RANDOM_BASE == 87_000_000
    assert cells.GATE_S_TOL == 0.03
    assert cells.BANDS == ("<=9", "10", "11", "12", ">=13")
    assert sum(cells.CUBE_COUNTS.values()) == 3_674_160
    assert cells.H_SEED == 87
    assert cells.DEVICE == "cpu"
    assert (cells.TARGET_DEPTH, cells.BATCH) == (2, 222)
    assert (cells.SYNC_EVERY, cells.PROBE_EVERY, cells.DRAWS) == (100, 250, 1)
    assert cells.SCHEDULE_LABEL == "14->30 by 20000"
    assert list(cells.SEEDS) == list(range(12))


def test_names_and_roots():
    """Record names collide with EXP-086's, or a judge reads another judge's checkpoints."""
    assert cells.gatec_name(3) == "exp087_gatec_s3.json"
    assert cells.record_name(28000, 3) == "exp087_D_u28000_s3.json"
    assert cells.search_name("D32k", 11, 3) == "exp087_J4V-D32k_d11_s3.json"
    assert cells.random_name("O24k", 3) == "exp087_J4V-O24k_rand_s3.json"
    assert cells.set_name(3) == "exp087_randset_s3.json"
    assert cells.h_search_name("rand", 3) == "exp087_H_J4V-D32k_rand_s3.json"
    assert cells.h_train_name(3) == "exp087_Hb_D_s3.json"
    assert cells.r_train_name(3) == "exp087_R_D_s3.json"
    assert cells.r_search_name(9, 3) == "exp087_R_J4V-D24k_d9_s3.json"
    assert cells.judge_root("D32k") == cells.OUT / "arm_D"
    assert cells.judge_root("D24k") == cells.E86_OUT / "arm_D"
    assert cells.judge_root("O24k") == cells.E85_OUT / "arm_O"
    assert [cells.judge_updates(j) for j in cells.JUDGES] == [32000, 24000, 24000]
    with pytest.raises(ValueError):
        cells.judge_root("X")


@pytest.mark.slow
def test_cube_counts_match_the_bfs_table():
    """The pinned distance counts (Gate S's reference) are not the real cube's."""
    table = ExactBFSDistance(max_depth=None)._table
    assert dict(Counter(table.values())) == cells.CUBE_COUNTS


def test_cube_shares_are_the_spec_mix():
    """Gate S compares against a band mix other than spec section 2's."""
    shares = randset.cube_shares()
    assert {b: round(v, 3) for b, v in shares.items()} == {
        "<=9": 0.141, "10": 0.253, "11": 0.368, "12": 0.213, ">=13": 0.025}
    assert abs(sum(shares.values()) - 1.0) < 1e-12


def test_band_edges():
    """A distance lands in the wrong band (9 and 13 are the edges)."""
    assert [randset.band(d) for d in (1, 9, 10, 11, 12, 13, 14)] == [
        "<=9", "<=9", "10", "11", "12", ">=13", ">=13"]


def test_draw_has_no_repeats_and_never_solved():
    """The sampler repeats a state or hands the solver an already-solved cube."""
    states = randset.all_states({SOLVED: 0, **{s: 1 for s in _fake_states()}})
    assert SOLVED not in states
    got = randset.draw(0, states)
    assert len(got) == cells.N_RANDOM == len(set(got))
    assert SOLVED not in got


def test_draws_differ_across_seeds():
    """Every seed gets the same 200 cubes, so seeds are not independent draws."""
    states = _fake_states()
    assert randset.draw(0, states) != randset.draw(1, states)
    assert randset.draw(0, states) == randset.draw(0, states)


def test_draw_is_identical_in_a_fresh_process():
    """The draw depends on process state (hash seeds, import order), so the laptop's search
    workers and the pre-flight would see different sets."""
    code = ("import importlib.util, sys; from pathlib import Path; "
            f"s = importlib.util.spec_from_file_location('r', r'{EXP / 'randset.py'}'); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "st = [(i,) for i in range(1, 5001)]; "
            "sys.stdout.write(m.states_sha(m.draw(3, st)))")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONHASHSEED": "12345"}
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         check=True).stdout
    assert got == randset.states_sha(randset.draw(3, _fake_states()))


def test_draw_sorts_states_so_dict_order_cannot_matter():
    """The BFS table's insertion order leaks into the draw."""
    items = [(s, 1) for s in _fake_states(50)]
    assert randset.all_states(dict(items)) == randset.all_states(dict(reversed(items)))


def _records(distances_per_seed):
    return [{"seed": s, "states": [[s, i] for i in range(len(ds))], "distances": ds}
            for s, ds in enumerate(distances_per_seed)]


def _uniform_distances(rng, n):
    ds = [d for d in cells.CUBE_COUNTS if d > 0]
    return rng.choices(ds, weights=[cells.CUBE_COUNTS[d] for d in ds], k=n)


def test_gate_s_passes_a_uniform_draw():
    """Gate S fails a correct sampler (a gate that cannot pass)."""
    rng = random.Random(0)
    g = randset.gate_s(_records([_uniform_distances(rng, 200) for _ in range(12)]))
    assert g["pass"] is True and g["worst"] < 0.03


def test_gate_s_fails_an_even_distance_sampler():
    """The spec's mutation: a sampler that reaches only one parity class passes Gate S."""
    rng = random.Random(0)
    recs = _records([[d if d % 2 == 0 else d + 1 for d in _uniform_distances(rng, 200)]
                     for _ in range(12)])
    g = randset.gate_s(recs)
    assert g["pass"] is False and g["worst"] > 0.03


def test_gate_s_fails_a_repeat_or_the_solved_state():
    """A repeated state or the solved state slips past Gate S because the shares look fine."""
    rng = random.Random(0)
    recs = _records([_uniform_distances(rng, 200) for _ in range(12)])
    recs[2]["states"][5] = list(recs[2]["states"][4])
    g = randset.gate_s(recs)
    assert g["pass"] is False and g["repeats"] == [2]
    recs = _records([_uniform_distances(rng, 200) for _ in range(12)])
    recs[7]["states"][0] = list(SOLVED)
    g = randset.gate_s(recs)
    assert g["pass"] is False and g["solved_present"] == [7]


def test_both_parity_classes_appear_in_a_real_draw():
    """A fixed-length random-walk sampler reaches one parity class only; the real draw must hold
    both odd and even distances."""
    table = ExactBFSDistance(max_depth=6)._table
    ds = {table[s] for s in randset.draw(0, randset.all_states(table))}
    assert any(d % 2 for d in ds) and any(d % 2 == 0 for d in ds)


def test_write_sets_records_states_distances_and_sha(tmp_path):
    """A set record misses the distances the aggregator labels results by, or its sha does not
    pin its states."""
    table = ExactBFSDistance(max_depth=6)._table
    recs = randset.write_sets(tmp_path, [0, 1], table=table)
    for s, r in zip([0, 1], recs):
        on_disk = json.loads((tmp_path / cells.set_name(s)).read_text())
        assert on_disk["seed"] == s and len(on_disk["states"]) == cells.N_RANDOM
        assert on_disk["distances"] == [table[tuple(x)] for x in on_disk["states"]]
        assert on_disk["sha256"] == randset.states_sha([tuple(x) for x in on_disk["states"]])
        assert on_disk["rng"] == "random.Random(87000000 + seed).sample(sorted states, 200)"
        assert r == on_disk


# ---------------------------------------------------------------- Task 2: Gate C and training legs

t75tests = _load("test_exp075_helpers", REPO / "tests" / "experiments" / "test_exp075.py")

SEED = 12
START, BATCH = 2, 4
CKPT = ("judge.pt", "jt.pt", "opt.pt", "state.json")


def _probe():
    return [(apply_move(SOLVED, 0), 1), (apply_move(apply_move(SOLVED, 1), 3), 2)]


def fake_measure(judge, probe, distance, seed):
    """Stands in for Gate L (which needs the full BFS table): a number every weight moves."""
    return {"margin": sum(float(p.detach().double().sum()) for p in judge.parameters())}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake EXP-086 out dir holding arm D for SEED at update START (trained with two-move
    targets), a fake laptop EXP-075 root with the seed's encoder, and an empty EXP-087 out dir.
    O's walk ramp is moved before START, so the schedule sits at its 30-move ceiling as it does
    from 24,000 in the real run."""
    monkeypatch.setattr(cells, "START", START)
    monkeypatch.setattr(t86.cells.c85, "START", 0)
    monkeypatch.setattr(t86.cells.c85, "RAMP_END", 1)
    monkeypatch.setattr(gatec, "sets", lambda seed: (set(), _probe(), None))
    monkeypatch.setattr(gatec, "measure", fake_measure)
    src = tmp_path / "laptop"
    t75tests._fake_encoder(src, "X", SEED)
    judge = t86.cells.c75.make_judge(SEED, "X", src)
    e86 = tmp_path / "e86"
    ck = cells.c86.ckpt_dir(SEED, e86)
    vi.train_judge(judge, t86.t75.VI_ARM, n_updates=START, batch=BATCH, max_len=14,
                   n_actions=N_ACTIONS, exclude=set(), probe=_probe(), seed=SEED, sync_every=1,
                   probe_every=1, draws=1, ckpt_dir=ck, log=lambda m: None, target_depth=2)
    return src, e86, tmp_path / "out"


def _gc(world):
    src, e86, out = world
    return gatec.gate_c(SEED, e86, out)


def test_gate_c_copies_exp086s_final_d_exactly(world):
    """D32k starts from something other than EXP-086's arm D at 24,000 (all four files, so the
    target network, optimizer and both RNG streams carry over)."""
    rec = _gc(world)
    _, e86, out = world
    src, dst = cells.c86.ckpt_dir(SEED, e86), cells.ckpt_dir(SEED, out)
    for f in CKPT:
        assert (dst / f).read_bytes() == (src / f).read_bytes(), f
        assert rec["source_sha256"][f] == _sha(src / f)
    assert json.loads((dst / "state.json").read_text())["update"] == START
    assert rec["pass"] is True and gatec.passed(SEED, out)
    assert rec["continued_from"] == {"experiment": "EXP-086 arm D", "update": START}


def test_gate_c_fails_when_the_source_is_not_at_24000(world, monkeypatch):
    """A source that trained past (or stopped short of) 24,000 is copied as if it were D24k."""
    monkeypatch.setattr(cells, "START", START + 1)
    with pytest.raises(SystemExit, match="GATE C FAILED"):
        _gc(world)
    assert not gatec.passed(SEED, world[2])


@pytest.mark.parametrize("missing", CKPT)
def test_gate_c_fails_when_a_source_file_is_missing(world, missing):
    """A seed with no target network or optimizer on the laptop starts D32k half-fresh."""
    (cells.c86.ckpt_dir(SEED, world[1]) / missing).unlink()
    with pytest.raises(SystemExit, match="GATE C FAILED"):
        _gc(world)
    assert json.loads((world[2] / cells.gatec_name(SEED)).read_text())["pass"] is False


def test_gate_c_never_writes_exp086(world):
    """The chain edits EXP-086's arm D in place."""
    before = _tree(world[1])
    _gc(world)
    assert _tree(world[1]) == before


def test_gate_c_keeps_a_started_arm(world):
    """A relaunched chain resets a seed that has already trained past 24,000."""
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
    """A snapshot leg writes a record, the snapshot is missing, or a record lacks the target
    depth, batch and update count the aggregator checks."""
    recs = _trun(tworld)
    out = tworld[2]
    assert [r["n_updates"] for r in recs] == [3, 5]
    assert not (out / cells.record_name(4, SEED)).exists()
    assert json.loads((cells.snap_dir(SEED, out) / "state.json").read_text())["update"] == 4
    r = recs[-1]
    assert r["arm"] == "D" and r["target_depth"] == 2 and r["batch"] == BATCH
    assert r["max_len_schedule"] == cells.SCHEDULE_LABEL and r["device"] == "cpu"
    assert r["continued_from"] == {"experiment": "EXP-086 arm D", "update": START}
    assert (recs[0]["resumed_from"], r["resumed_from"]) == (START, 4)
    for k in ("s_per_update", "n_exclude", "n_probe", "encoder_drift", "gate_l", "git_commit",
              "loss_last"):
        assert k in r, k


def test_a_rerun_skips_finished_legs(tworld):
    _trun(tworld)
    p = tworld[2] / cells.record_name(5, SEED)
    before = p.read_bytes()
    assert _trun(tworld) == [] and p.read_bytes() == before


def test_run_continues_from_the_checkpoint_not_from_x16k(tworld, monkeypatch):
    """D32k's first leg restarts training from scratch or from X16k instead of resuming the
    copied update-24,000 checkpoint, with two-move targets at batch 222 on every leg."""
    seen = []
    real = t86.train_to

    def spy(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["update"], n,
                     k["target_depth"], k["batch"]))
        return real(ck, seed, device, n, **k)
    monkeypatch.setattr(train.t86, "train_to", spy)
    monkeypatch.setattr(cells, "BATCH", BATCH)
    src, _, out = tworld
    train.run(SEED, "cpu", out, sync_every=1, probe_every=1, src_root=src)
    assert seen == [(START, 3, 2, BATCH), (3, 4, 2, BATCH), (4, 5, 2, BATCH)]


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
    """The pool is not forced to spawn (the laptop's Windows path), or a worker cannot pickle
    its job. A folder with no Gate C makes every job refuse inside a worker."""
    r = _driver(tmp_path, "train.py", "--workers", "2")
    assert "12 seeds, 2 workers" in r.stdout
    assert r.returncode != 0 and "no passing Gate C" in r.stderr, r.stderr[-2000:]
    assert "Pickl" not in r.stderr


# ---------------------------------------------------------------- Task 3: search cells

evaluate = _load("exp087_evaluate", EXP / "evaluate.py")


def _inverse(s):
    return next(a for a in range(N_ACTIONS) if apply_move(s, a) == SOLVED)


S1 = apply_move(SOLVED, 0)                       # distance 1
S2 = apply_move(apply_move(SOLVED, 1), 3)        # distance 2
_T2 = ExactBFSDistance(max_depth=2)._table
assert _T2[S1] == 1 and _T2[S2] == 2


def _fake_search(monkeypatch, seen, solve=(True, False, True)):
    monkeypatch.setattr(evaluate.e75, "load_judge",
                        lambda arm, seed, root, required_updates, device: seen.update(
                            arm=arm, seed=seed, root=root, req=required_updates, dev=device) or "J")
    monkeypatch.setattr(evaluate.e75, "JudgeCritic", lambda j: ("critic", j))
    monkeypatch.setattr(evaluate.e75, "load_cell",
                        lambda d, s: seen.update(cell_depth=d) or ("agent", "head", ["f1", "f2"], 77))

    def fake_eval(agent, head, states, **k):
        seen.update(states=states, **k)
        tr = k.get("trace")
        solved = 0
        if tr is not None:
            for st, ok in zip(states, solve):
                if ok:
                    path, s = [], st
                    while s != SOLVED:
                        a = next(a for a in range(N_ACTIONS)
                                 if _T2.get(apply_move(s, a), 99) < _T2[s])
                        path.append(a)
                        s = apply_move(s, a)
                    tr.append([(a, False, [0.0] * N_ACTIONS) for a in path])
                    solved += 1
                else:
                    tr.append([(0, False, [0.0] * N_ACTIONS)] * 3)
        else:
            solved = 1
        return {"solved": solved, "n": len(states), "success_rate": solved / len(states),
                "first_fire_len": {"4": 1}, "optimality": 99.0, "mean_steps": 1.0}
    monkeypatch.setattr(evaluate, "evaluate_lookahead", fake_eval)


def _d32k_state(out, seed, update=32000):
    ck = cells.ckpt_dir(seed, out)
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "state.json").write_text(json.dumps({"update": update}))


def _write_set(out, seed, states, distances):
    out.mkdir(parents=True, exist_ok=True)
    (out / cells.set_name(seed)).write_text(json.dumps(
        {"seed": seed, "states": [list(s) for s in states], "distances": distances,
         "sha256": randset.states_sha(states)}))


def test_fixed_cell_is_exp086s_j4v(tmp_path, monkeypatch):
    """The fixed-depth cell drifts from EXP-086's J4V (mode C, k 4, goal check 4, no-revisit,
    the depth's own held-out set and budget) or loses a field EXP-086's records carry."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _d32k_state(tmp_path, 3)
    r = evaluate.run_fixed("D32k", 11, 3, "cpu", tmp_path)
    assert r["judge_updates"] == 32000
    assert (seen["mode"], seen["k"], seen["k_goal"], seen["no_revisit"]) == ("C", 4, 4, True)
    assert seen["depth"] == 11 and seen["cell_depth"] == 11 and seen["states"] == ["f1", "f2"]
    assert seen["root"] == cells.judge_root("D32k", tmp_path) and seen["req"] == 32000
    assert r["set"] == "fixed" and r["budget"] == 25
    assert r["arm"] == "J4V-D32k" and r["judge"] == "D32k"
    on_disk = json.loads((tmp_path / cells.search_name("D32k", 11, 3)).read_text())
    for k in ("depth", "seed", "judge_seed", "k", "k_goal", "mode", "no_revisit", "fired4",
              "judge_updates", "device", "device_name", "torch_version", "limit_states",
              "wall_s", "git_commit", "solved", "success_rate"):
        assert k in on_disk, k


def test_random_cell_uses_the_31_move_budget_and_the_seeds_set(tmp_path, monkeypatch):
    """A random cell searches with a depth-dependent budget, a different set from the seed's
    record, or another stream than the depth-9 policy cell's."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _write_set(tmp_path, 3, [S1, S2, S1], [1, 2, 1])
    r = evaluate.run_random("D24k", 3, "cpu", tmp_path)
    assert seen["depth"] == 14 and seen["cell_depth"] == 9
    assert seen["states"] == [S1, S2, S1]
    assert seen["generator"].initial_seed() == 77 and seen["rng_seed"] == 77
    assert (seen["mode"], seen["k"], seen["k_goal"], seen["no_revisit"]) == ("C", 4, 4, True)
    assert r["set"] == "random" and r["budget"] == 31 and r["depth"] is None
    assert r["arm"] == "J4V-D24k" and r["distances"] == [1, 2, 1]
    assert r["set_sha256"] == randset.states_sha([S1, S2, S1])


def test_outcomes_marks_unsolved_as_none():
    """An unsolved state is recorded with its step count (as if solved), so by-distance rates
    and optimality count failures as solves."""
    tr_solved = [(_inverse(S1), False, [])]
    tr_failed = [(0, False, [])] * 4
    assert evaluate.outcomes([S1, S2], [tr_solved, tr_failed]) == [1, None]


def test_random_optimality_uses_true_distances(tmp_path, monkeypatch):
    """Random-cube optimality uses the budget depth (14) from evaluate_lookahead instead of each
    state's true distance."""
    assert evaluate.true_optimality([4, None, 6], [2, 9, 3]) == (2 + 3) / (4 + 6)
    assert evaluate.true_optimality([None], [5]) == 0.0
    seen = {}
    _fake_search(monkeypatch, seen)
    _write_set(tmp_path, 3, [S1, S2, S1], [1, 2, 1])
    r = evaluate.run_random("O24k", 3, "cpu", tmp_path)
    assert r["per_state_steps"][1] is None and r["solved"] == 2
    assert r["optimality"] == evaluate.true_optimality(r["per_state_steps"], [1, 2, 1]) != 99.0


def test_random_cell_refuses_a_count_that_does_not_match(tmp_path, monkeypatch):
    """The replayed outcomes disagree with the search's own solved count and the record is
    written anyway."""
    seen = {}
    _fake_search(monkeypatch, seen)
    _write_set(tmp_path, 3, [S1, S2, S1], [1, 2, 1])
    real = evaluate.evaluate_lookahead
    monkeypatch.setattr(evaluate, "evaluate_lookahead",
                        lambda *a, **k: {**real(*a, **k), "solved": 3})
    with pytest.raises(SystemExit, match="solved"):
        evaluate.run_random("O24k", 3, "cpu", tmp_path)
    assert not (tmp_path / cells.random_name("O24k", 3)).exists()


def test_random_cell_judges_read_their_own_roots(tmp_path, monkeypatch):
    """A random cell for D24k or O24k reads EXP-087's own arm (or the reverse), or accepts a
    judge at another update."""
    _write_set(tmp_path, 3, [S1, S2, S1], [1, 2, 1])
    _d32k_state(tmp_path, 3)
    for judge, root, req in (("D32k", cells.arm_root(tmp_path), 32000),
                             ("D24k", cells.E86_OUT / "arm_D", 24000),
                             ("O24k", cells.E85_OUT / "arm_O", 24000)):
        seen = {}
        _fake_search(monkeypatch, seen)
        evaluate.run_random(judge, 3, "cpu", tmp_path)
        assert (seen["root"], seen["req"], seen["arm"]) == (root, req, cells.SRC_ARM), judge


def test_random_cell_refuses_an_unfinished_judge(tmp_path):
    """D32k's random cells run on a judge that has not reached 32,000 (EXP-075's load_judge
    must refuse it, not evaluate the update-28,000 checkpoint)."""
    _write_set(tmp_path, 0, [S1, S2], [1, 2])
    ck = cells.ckpt_dir(0, tmp_path)
    ck.mkdir(parents=True)
    (ck / "state.json").write_text(json.dumps({"update": 28000}))
    torch.save({}, ck / "judge.pt")
    with pytest.raises(SystemExit, match="evaluation needs 32000"):
        evaluate.run_random("D32k", 0, "cpu", tmp_path)
    assert not (tmp_path / cells.random_name("D32k", 0)).exists()


def test_trace_does_not_change_the_result():
    """Recording the trace (needed for per-state outcomes) changes the search's stream or its
    result."""
    agent, head, states, train_seed = evaluate.e75.load_cell(9, 0)
    kw = dict(depth=9, mode="G", k=0, rng_seed=train_seed, imag_seed=train_seed)
    a = evaluate.evaluate_lookahead(agent, head, states[:3],
                                    generator=torch.Generator().manual_seed(train_seed), **kw)
    tr = []
    b = evaluate.evaluate_lookahead(agent, head, states[:3],
                                    generator=torch.Generator().manual_seed(train_seed),
                                    trace=tr, **kw)
    assert a == b and len(tr) == 3


def test_search_pending_orders_long_cells_first_and_skips_finished(tmp_path):
    """The pool starts the short depth-9 cells first (the run ends with long cells on few
    workers), or reruns a finished cell."""
    (tmp_path / cells.random_name("D24k", 0)).write_text("{}")
    (tmp_path / cells.search_name("D32k", 11, 5)).write_text("{}")
    jobs = evaluate.pending(tmp_path)
    assert len(jobs) == 36 + 24 - 2
    kinds = [j[0] for j in jobs]
    assert kinds == sorted(kinds, key=["rand", "fixed"].index)
    fixed = [j for j in jobs if j[0] == "fixed"]
    assert [j[2] for j in fixed] == [11] * 11 + [9] * 12
    assert ("rand", "D24k", None, 0) not in jobs and ("fixed", "D32k", 11, 5) not in jobs
    assert {j[1] for j in jobs if j[0] == "fixed"} == {"D32k"}


def test_search_workers_run_each_cell_in_a_spawned_process(tmp_path):
    """The search pool is not forced to spawn, or a worker cannot pickle its job. With no judges
    and no sets in the folder, every job fails inside a worker."""
    r = _driver(tmp_path, "evaluate.py", "--workers", "2")
    assert "60 cells, 2 workers" in r.stdout
    assert r.returncode != 0 and "Pickl" not in r.stderr, r.stderr[-2000:]


# ---------------------------------------------------------------- Task 4: Gates R and H, pre-flight

gater = _load("exp087_gater", EXP / "gater.py")
gateh = _load("exp087_gateh", EXP / "gateh.py")
preflight = _load("exp087_preflight", EXP / "preflight.py")


def test_picks_are_fixed_and_distinct():
    """A pick that moves between runs (the gate replays different seeds on the laptop than the
    ones the record was checked for), or a gate that replays one seed twice."""
    assert gater.train_picks() == [1, 9]
    assert gater.search_picks() == [(9, 3), (11, 1)]
    assert gateh.search_picks() == [("d11", 2), ("rand", 3)]
    assert gateh.train_picks() == [6, 3]


def test_same_cell_ignores_labels_but_not_results():
    """Gate R (search) fails an honest match because EXP-087 labels the judge D24k and adds
    set/budget, or passes a cell whose result differs."""
    a = {"arm": "J4V-D", "judge": "D", "solved": 60, "success_rate": 0.3, "wall_s": 1,
         "git_commit": "x", "n": 200}
    b = {**a, "arm": "J4V-D24k", "judge": "D24k", "set": "fixed", "budget": 25, "wall_s": 9,
         "git_commit": "y"}
    assert gater.same_cell(a, b)
    assert not gater.same_cell(a, {**b, "solved": 61})
    assert not gater.same_cell(a, {**b, "optimality": 0.5})


class _J:
    def __init__(self, v):
        self.v = v

    def state_dict(self):
        return {"w": torch.tensor([self.v])}


def test_gate_r_train_replays_d_with_depth_2_batch_222_from_exp086s_snapshot(tmp_path,
                                                                           monkeypatch):
    """Gate R (train) replays the wrong snapshot, to the wrong update, or with one-move targets
    or O's batch, so it proves nothing about the code that made D24k."""
    e86 = tmp_path / "e86"
    for s in gater.train_picks():
        snap = cells.c86.snap_dir(s, e86)
        snap.mkdir(parents=True)
        (snap / "state.json").write_text(json.dumps({"update": 23751, "seed": s}))
        torch.save({"w": torch.tensor([1.0])}, cells.c86.ckpt_dir(s, e86) / "judge.pt")
    monkeypatch.setattr(gater.gatec, "sets", lambda s: (set(), ["p"], None))
    seen = []

    def fake_train_to(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["seed"], n,
                     k["target_depth"], k["batch"]))
        return _J(1.0), {}
    monkeypatch.setattr(gater.t86, "train_to", fake_train_to)
    gater.run_train("cpu", tmp_path / "out", e86_out=e86)
    assert seen == [(1, 24000, 2, 222), (9, 24000, 2, 222)]
    for s in gater.train_picks():
        r = json.loads((tmp_path / "out" / cells.r_train_name(s)).read_text())
        assert r["equal"] is True and r["seed"] == s


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_r_train_compares_tensor_by_tensor(tmp_path, v, want):
    torch.save({"w": torch.tensor([1.0])}, tmp_path / "judge.pt")
    assert (gater.tensor_mismatches(_J(v), tmp_path / "judge.pt") == []) is want


def test_gate_r_search_replays_d24k_into_its_own_records(tmp_path, monkeypatch):
    """Gate R (search) overwrites EXP-086's tracked records, evaluates another judge than
    EXP-086's arm D, or runs without the record it must match."""
    e86 = tmp_path / "e86"
    e86.mkdir()
    seen = []
    monkeypatch.setattr(gater.evaluate, "run_fixed",
                        lambda judge, d, s, device, out, name, root: seen.append(
                            (judge, d, s, name, root)))
    with pytest.raises(SystemExit, match="missing"):
        gater.run_search("cpu", tmp_path / "out", e86_out=e86)
    for d, s in gater.search_picks():
        (e86 / cells.c86.search_name("D", d, s)).write_text("{}")
    gater.run_search("cpu", tmp_path / "out", e86_out=e86)
    assert seen == [("D24k", d, s, cells.r_search_name(d, s), cells.c86.arm_root(e86))
                    for d, s in gater.search_picks()]


def test_gate_h_a_replays_one_d11_and_one_random_cell(tmp_path, monkeypatch):
    """Gate H (a) replays a cell that was never run, or writes over the run's own record."""
    seen = []
    monkeypatch.setattr(gateh.evaluate, "run_fixed",
                        lambda judge, d, s, device, out, name: seen.append(("fixed", judge, d, s, name)))
    monkeypatch.setattr(gateh.evaluate, "run_random",
                        lambda judge, s, device, out, name: seen.append(("rand", judge, s, name)))
    with pytest.raises(SystemExit, match="missing"):
        gateh.run_a("cpu", tmp_path)
    (tmp_path / cells.search_name("D32k", 11, 2)).write_text("{}")
    (tmp_path / cells.random_name("D32k", 3)).write_text("{}")
    gateh.run_a("cpu", tmp_path)
    assert seen == [("fixed", "D32k", 11, 2, cells.h_search_name("d11", 2)),
                    ("rand", "D32k", 3, cells.h_search_name("rand", 3))]


@pytest.mark.parametrize("v,want", [(1.0, True), (2.0, False)])
def test_gate_h_b_replays_from_31751_to_32000(tmp_path, monkeypatch, v, want):
    """Gate H (b) replays from the wrong snapshot or to the wrong update, or reports a replay
    that differs as equal."""
    for s in gateh.train_picks():
        snap = cells.snap_dir(s, tmp_path)
        snap.mkdir(parents=True)
        (snap / "state.json").write_text(json.dumps({"update": cells.SNAP_UPDATE}))
        torch.save({"w": torch.tensor([1.0])}, cells.ckpt_dir(s, tmp_path) / "judge.pt")
    monkeypatch.setattr(gateh.gatec, "sets", lambda s: (set(), ["p"], None))
    seen = []

    def fake_train_to(ck, seed, device, n, **k):
        seen.append((json.loads((Path(ck) / "state.json").read_text())["update"], n,
                     k["target_depth"], k["batch"]))
        return _J(v), {}
    monkeypatch.setattr(gateh.t86, "train_to", fake_train_to)
    gateh.run_b("cpu", tmp_path)
    assert seen == [(31751, 32000, 2, 222)] * 2
    for s in gateh.train_picks():
        assert json.loads((tmp_path / cells.h_train_name(s)).read_text())["equal"] is want


@pytest.mark.parametrize("fresh,ok", [("abc", True), ("zzz", False)])
def test_preflight_flags_a_nondeterministic_sampler(tmp_path, monkeypatch, fresh, ok):
    """A sampler that draws a different set in a fresh process (the laptop's workers would
    search other cubes than the record names) does not stop the launch."""
    (tmp_path / cells.set_name(0)).write_text(json.dumps({"sha256": "abc"}))
    monkeypatch.setattr(preflight.evaluate, "run_random",
                        lambda judge, s, device, out, name, limit_states: (
                            {"wall_s": 40.0, "n": limit_states, "judge": judge}))
    r = preflight.run("cpu", tmp_path, sha_fn=lambda seed: fresh)
    assert r["sampler_deterministic"] is ok and r["launch_ok"] is ok
    assert r["s_per_state"] == 2.0 and r["n_states"] == 20 and r["judge"] == "D24k"
    assert json.loads((tmp_path / cells.PREFLIGHT_NAME).read_text()) == r


def test_randset_sha_mode_prints_the_draws_sha(tmp_path):
    """The pre-flight's fresh-process draw runs other code than write_sets (so it could agree
    with itself while the records disagree)."""
    table = ExactBFSDistance(max_depth=6)._table
    assert randset.fresh_sha(0, table=table) == randset.write_sets(tmp_path, [0], table)[0]["sha256"]


# ---------------------------------------------------------------- Task 5: aggregator

S12 = list(range(12))


def _per(v):
    return list(v) if isinstance(v, (list, tuple)) else [v] * 12


def _gl(overall, far):
    bd = {str(d): {"hit": 0.6, "chance": 0.2, "n": 50} for d in (7, 8)}
    bd.update({str(d): {"hit": far, "chance": 0.0, "n": 50} for d in (9, 10, 11)})
    return {"margin": overall, "by_distance": bd, "hit": 0.5, "chance": 0.2, "n": 250}


def _w(path, obj):
    path.write_text(json.dumps(obj))


def _cell(judge, s, rate, updates, commit="abc", **extra):
    return {"arm": f"J4V-{judge}", "judge": judge, "seed": s, "judge_seed": s, "k": 4,
            "k_goal": 4, "mode": "C", "no_revisit": True, "judge_updates": updates,
            "device": "cpu", "limit_states": None, "n": 200, "solved": round(rate * 200),
            "success_rate": rate, "optimality": 0.8, "mean_steps": 11.0,
            "goal_fired_frac": 0.5, "first_fire_len": {"4": 1}, "wall_s": 300.0,
            "git_commit": commit, **extra}


def _rand_rec(judge, s, rate, setrec, updates, commit="abc"):
    k = round(rate * 200)
    steps = [10] * k + [None] * (200 - k)
    return _cell(judge, s, rate, updates, commit, depth=None, set="random", budget=31,
                 per_state_steps=steps, distances=setrec["distances"],
                 set_sha256=setrec["sha256"])


def _train(u, s, overall, far, commit="abc", **extra):
    return {"arm": "D", "seed": s, "n_updates": u, "device": "cpu", "gate_l": _gl(overall, far),
            "git_commit": commit, "loss_last": 0.7, "encoder_drift": 1.0, "s_per_update": 5.0,
            "wall_s": 400.0, "n_probe": 550, **extra}


def _agg_world(tmp, *, d11=(0.30, 0.30), d9=(0.75, 0.75), rnd=(0.35, 0.35, 0.30),
               overall=0.40, gate_c=True, r_train=True, r_same=True, h_a_same=True, h_b=True,
               even_sampler=False, wrong_set=False, commit32="abc"):
    """EXP-087's records in out; EXP-086's D24k in e86; EXP-085's O in e85; X16k in e82. Pairs
    are (D32k, D24k); rnd is (D32k, D24k, O24k)."""
    out, e86, e85, e82 = tmp / "out", tmp / "e86", tmp / "e85", tmp / "e82"
    for p in (out, e86, e85, e82):
        p.mkdir()
    rng = random.Random(0)
    c86, c85 = cells.c86, cells.c85
    for s in S12:
        ds = _uniform_distances(rng, 200)
        if even_sampler:
            ds = [d if d % 2 == 0 else d + 1 for d in ds]
        states = [[s, i] for i in range(200)]
        setrec = {"seed": s, "states": states, "distances": ds,
                  "sha256": randset.states_sha([tuple(x) for x in states]), "git_commit": "abc"}
        _w(out / cells.set_name(s), setrec)
        _w(out / cells.gatec_name(s), {"pass": gate_c or s != 5, "git_commit": "abc"})
        _w(e82 / f"exp082_J4V-X16k_d9_s{s}.json", {"success_rate": 0.62})
        _w(e82 / f"exp082_J4V-X16k_d11_s{s}.json", {"success_rate": 0.21})
        _w(e86 / c86.record_name(24000, s),
           _train(24000, s, 0.40, 0.15, "84c", max_len_schedule=cells.SCHEDULE_LABEL,
                  target_depth=2, batch=222))
        for u in cells.RECORD_LEGS:
            _w(out / cells.record_name(u, s),
               _train(u, s, _per(overall)[s], 0.16, commit32 if u == 32000 else "abc",
                      max_len_schedule=cells.SCHEDULE_LABEL, target_depth=2, batch=222))
        for d, rates in ((11, d11), (9, d9)):
            _w(out / cells.search_name("D32k", d, s),
               _cell("D32k", s, _per(rates[0])[s], 32000, depth=d, set="fixed", budget=2 * d + 3))
            _w(e86 / c86.search_name("D", d, s),
               {**_cell("D", s, _per(rates[1])[s], 24000, "84c"), "depth": d})
            _w(e85 / c85.search_name("O", d, s),
               {**_cell("O", s, 0.6 if d == 9 else 0.26, 24000, "518"), "depth": d})
        for j, rate in zip(cells.JUDGES, rnd):
            rec = _rand_rec(j, s, _per(rate)[s], setrec, cells.judge_updates(j))
            if wrong_set and j == "O24k" and s == 4:
                rec["set_sha256"] = "0" * 64
            _w(out / cells.random_name(j, s), rec)
    for kind, s in gateh.search_picks():
        src = (cells.search_name("D32k", 11, s) if kind == "d11"
               else cells.random_name("D32k", s))
        r = json.loads((out / src).read_text())
        if not h_a_same:
            r["solved"] += 1
        _w(out / cells.h_search_name(kind, s), {**r, "wall_s": 1.0})
    for s in gateh.train_picks():
        _w(out / cells.h_train_name(s), {"arm": "D", "seed": s, "device": "cpu",
                                         "equal": h_b, "git_commit": "abc"})
    for s in gater.train_picks():
        _w(out / cells.r_train_name(s), {"arm": "D", "seed": s, "device": "cpu",
                                         "equal": r_train, "git_commit": "abc"})
    for d, s in gater.search_picks():
        r = json.loads((e86 / c86.search_name("D", d, s)).read_text())
        if not r_same:
            r["solved"] += 1
        _w(out / cells.r_search_name(d, s),
           {**r, "arm": "J4V-D24k", "judge": "D24k", "set": "fixed", "budget": 2 * d + 3,
            "wall_s": 2.0, "git_commit": "abc"})
    _w(out / cells.PREFLIGHT_NAME, {"s_per_state": 60.0, "sampler_deterministic": True,
                                    "launch_ok": True, "device": "cpu", "git_commit": "abc"})
    return out, e86, e85, e82


agg = _load("exp087_aggregate", EXP / "aggregate.py")


def _verdict(tmp, **kw):
    out, e86, e85, e82 = _agg_world(tmp, **kw)
    return agg.run_all(out, e86_out=e86, e85_out=e85, e82_root=e82)


def test_verdict_has_a_line_for_every_row_of_spec_section_7():
    """A missing row, rows out of the spec's order, or the unresolved band left in the prose
    (the gate-calibration rule's EXP-068 lesson)."""
    v = agg.verdict
    C, R = "CONFIRMED", "REFUTED"
    ok = (True,) * 5
    assert v(False, True, True, True, True, C, 0.0, 0.1, False) == "VOID"
    assert v(True, False, True, True, True, C, 0.0, 0.1, False) == "VOID (REFERENCE NOT REPRODUCED)"
    assert v(True, True, False, True, True, C, 0.0, 0.1, False) == "VOID (RANDOM SET NOT UNIFORM)"
    assert v(True, True, True, False, True, C, 0.0, 0.1, False) == "VOID (NOT REPRODUCIBLE)"
    assert v(True, True, True, True, False, C, 0.0, 0.1, False) == "UNRESOLVED (ARM UNTRAINED)"
    assert (v(*ok, C, 0.0, 0.1, True)
            == "TWO-MOVE TRAINING KEEPS PAYING AT DEPTH 11, COSTS DEPTH 9")
    assert v(*ok, C, 0.0, 0.1, False) == "TWO-MOVE TRAINING KEEPS PAYING"
    assert v(*ok, R, 0.06, 0.035, True) == "UNRESOLVED (GAIN BELOW RESOLUTION)"
    assert v(*ok, R, 0.06, 0.01, True) == "MORE TWO-MOVE TRAINING COSTS DEPTH 9"
    assert v(*ok, "CONFIRMED (SMALL)", 0.01, 0.02, False) == "TWO-MOVE GAIN SATURATES BY 24,000"


def test_bars_are_the_spec_values():
    assert agg.C_MIN == 0.03 and agg.CLAIM_ALPHA == 0.025 and agg.GUARD_DROP == -0.05
    assert agg.GATE_T_THRESHOLD == 0.1356358024691358


def test_claim_1_is_d32k_minus_d24k_at_depth_11(tmp_path):
    """Claim 1 read at depth 9, against EXP-085's O, or the judges the wrong way round."""
    r = _verdict(tmp_path, d11=(0.35, 0.30))
    assert r["verdict"] == "TWO-MOVE TRAINING KEEPS PAYING" and r["claims"]["1"][0] == "CONFIRMED"


def test_claim_1_reversed_does_not_confirm(tmp_path):
    assert _verdict(tmp_path, d11=(0.30, 0.35))["verdict"] == "TWO-MOVE GAIN SATURATES BY 24,000"


def test_a_gain_of_003_that_does_not_resolve_is_unresolved(tmp_path):
    """The band spec section 7 names must come out of the aggregator as its own verdict."""
    noisy = [0.30 + x for x in (0.30, -0.15) * 6]  # mean +0.075 over D24k, signs mixed
    r = _verdict(tmp_path, d11=(noisy, 0.30))
    assert r["claims"]["1"][2] >= 0.03 and r["claims"]["1"][1] >= 0.025
    assert r["verdict"] == "UNRESOLVED (GAIN BELOW RESOLUTION)"


def test_the_guard_alone_gives_its_own_row(tmp_path):
    assert (_verdict(tmp_path, d9=(0.65, 0.75))["verdict"]
            == "MORE TWO-MOVE TRAINING COSTS DEPTH 9")


def test_claims_2_and_3_print_but_never_change_the_verdict(tmp_path):
    """A random-cube gain overrides the depth-11 primary (spec section 7 keeps verdicts
    comparable across EXP-082 to EXP-087)."""
    r = _verdict(tmp_path, rnd=(0.40, 0.35, 0.30))
    assert r["claims"]["2"][0] == "CONFIRMED" and r["claims"]["3"][0] == "CONFIRMED"
    assert r["verdict"] == "TWO-MOVE GAIN SATURATES BY 24,000"
    assert any(l.startswith("CLAIM 2 D32k - D24k random cubes") and l.endswith("CONFIRMED")
               for l in r["lines"])


def test_claim_3_is_d24k_minus_o24k_on_random_cubes(tmp_path):
    """Claim 3 compares the wrong judges (D32k against O, or O against D24k)."""
    r = _verdict(tmp_path, rnd=(0.30, 0.35, 0.30))
    assert r["claims"]["3"][0] == "CONFIRMED" and r["claims"]["2"][0] == "REFUTED"
    sub = tmp_path / "b"
    sub.mkdir()
    assert _verdict(sub, rnd=(0.40, 0.30, 0.35))["claims"]["3"][0] == "REFUTED"


def test_a_failed_gate_s_voids_the_whole_run(tmp_path):
    """A non-uniform set voids only the random claims, or not at all (spec section 7: the code
    is not the code the spec describes)."""
    assert (_verdict(tmp_path, even_sampler=True, d11=(0.35, 0.30))["verdict"]
            == "VOID (RANDOM SET NOT UNIFORM)")


def test_a_random_record_that_searched_another_set_voids(tmp_path):
    """A random cell searched states other than its seed's recorded set and still counts."""
    assert (_verdict(tmp_path, wrong_set=True, d11=(0.35, 0.30))["verdict"]
            == "VOID (RANDOM SET NOT UNIFORM)")


@pytest.mark.parametrize("kw", [{"r_train": False}, {"r_same": False}])
def test_a_gate_r_mismatch_voids(tmp_path, kw):
    assert (_verdict(tmp_path, d11=(0.35, 0.30), **kw)["verdict"]
            == "VOID (REFERENCE NOT REPRODUCED)")


@pytest.mark.parametrize("kw", [{"h_a_same": False}, {"h_b": False}])
def test_a_gate_h_mismatch_voids(tmp_path, kw):
    assert _verdict(tmp_path, d11=(0.35, 0.30), **kw)["verdict"] == "VOID (NOT REPRODUCIBLE)"


def test_untrained_d32k_is_unresolved(tmp_path):
    assert _verdict(tmp_path, overall=0.05)["verdict"] == "UNRESOLVED (ARM UNTRAINED)"


def test_a_failed_gate_c_is_void(tmp_path):
    assert _verdict(tmp_path, gate_c=False)["verdict"] == "VOID"


@pytest.mark.parametrize("field,value", [("budget", 25), ("set", "fixed"), ("depth", 11),
                                         ("judge_updates", 24000)])
def test_a_random_record_with_the_wrong_budget_or_set_is_refused(tmp_path, field, value):
    """A random cell run at a depth budget, recorded as fixed, or on the wrong judge update is
    read as a random-cube result."""
    out, e86, e85, e82 = _agg_world(tmp_path)
    p = out / cells.random_name("D32k", 7)
    r = json.loads(p.read_text())
    r[field] = value
    p.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match=field):
        agg.run_all(out, e86_out=e86, e85_out=e85, e82_root=e82)


def test_every_exp087_record_must_come_from_one_checkout(tmp_path):
    """Records from two code versions are aggregated as one run."""
    with pytest.raises(SystemExit, match="more than one checkout"):
        _verdict(tmp_path, commit32="zzz")


def test_reported_block_has_random_rates_by_distance_band(tmp_path):
    """The headline random-cube numbers, and their split by true distance, are missing from the
    output."""
    rep = _verdict(tmp_path)["reported"]
    for j in cells.JUDGES:
        assert any(l.startswith(f"  random cubes {j}:") for l in rep), j
    bands = [l for l in rep if l.startswith("    by distance:")]
    assert len(bands) == 3 and all(all(b in l for b in cells.BANDS) for l in bands)
    assert any("margin at distance 9: u24000" in l and "u32000" in l for l in rep)


# ---------------------------------------------------------------- Task 6: chain and watcher

import re  # noqa: E402

# Windows has a bash (Git) that cannot run the Linux stubs; the watcher only runs on the VPS.
_NO_BASH = sys.platform == "win32" or shutil.which("bash") is None
needs_bash = pytest.mark.skipif(_NO_BASH, reason="the watcher is a VPS bash script")


def _chain():
    return (EXP / "chain087.ps1").read_text()


def _block(text, start, end):
    return text[text.index(f'"{start}" {{'):text.index(f'"{end}" {{')]


def test_chain_has_every_stage_in_spec_order():
    """A stage missing or out of order (training before Gate R or Gate S, the search before
    training). Final review: Gate R (search) runs BEFORE training (spec section 13), so a
    reference that does not reproduce voids in an hour, not after two days."""
    text = _chain()
    order = re.search(r'\$order = @\(([^)]*)\)', text).group(1)
    assert [s.strip().strip('"') for s in order.split(",")] == [
        "check", "gatec", "gater", "randset", "preflight", "gaters", "train", "search",
        "gateha", "gatehb", "aggregate"]
    stages = re.findall(r'Stage "(\w+)" "([\w.]+)" @\(([^)]*)\)', text)
    # Gate C and the random sets run inline, so their failures are deliberate STOPs.
    assert [(s, f) for s, f, _ in stages] == [
        ("gater", "gater.py"), ("preflight", "preflight.py"), ("gaters", "gater.py"),
        ("train", "train.py"), ("search", "evaluate.py"), ("gateha", "gateh.py"),
        ("gatehb", "gateh.py")]
    assert '"gater" "gater.py" @("--part", "train"' in text
    assert '"gaters" "gater.py" @("--part", "search"' in text


def test_chain_runs_on_the_laptop_cpu_with_4_and_12_workers():
    text = _chain()
    assert "cuda" not in text.lower()
    assert "C:\\Users\\mlgbr\\Desktop\\Projects\\neuromorphic-nn-snn-research-project" in text
    for s, f, argv in re.findall(r'Stage "(\w+)" "([\w.]+)" @\(([^)]*)\)', text):
        assert '"--device", "cpu"' in argv, s
    assert '"train" "train.py" @("--device", "cpu", "--workers", "4")' in text
    assert '"search" "evaluate.py" @("--device", "cpu", "--workers", "12")' in text
    assert "test_exp087.py" in text and "verdict087.txt" in text and "chain087.log" in text


def test_the_run_device_is_the_laptop_cpu_everywhere():
    for f in ("preflight.py", "train.py", "evaluate.py", "gateh.py", "gater.py"):
        assert 'ap.add_argument("--device", default=cells.DEVICE)' in (EXP / f).read_text(), f


def test_check_requires_exp086s_torch_version_and_laptop_files():
    """A laptop whose torch changed since EXP-086 voids Gate R (search) after the whole run; a
    laptop missing EXP-086's target networks, optimizers or snapshots (the pull procedure moved
    them) fails Gate C or Gate R hours in. The check stage stops first."""
    block = _block(_chain(), "check", "gatec")
    assert "torch_version" in block and "exp086_J4V-D_d9_s0.json" in block
    assert 'Say "STOP: torch' in block
    for f in ("'jt.pt'", "'opt.pt'", "'snap_u23751'", "'arm_O'"):
        assert f in block, f


def test_a_failed_gate_r_train_stops_the_chain_before_training():
    block = _block(_chain(), "gater", "randset")
    assert "exp087_R_D_s" in block and "equal" in block
    assert 'Say "STOP: Gate R (train) failed' in block and "exit 1" in block
    assert all(cells.r_train_name(s).startswith("exp087_R_D_s") for s in gater.train_picks())


def test_a_failed_gate_c_or_gate_s_is_a_deliberate_stop_not_a_crash():
    """A voiding Gate C or Gate S the watcher relaunches twice and then reports as a crash."""
    text = _chain()
    c = _block(text, "gatec", "gater")
    assert 'Stage "gatec"' not in c and 'Say "STOP: Gate C failed' in c and "gatec.py" in c
    s = _block(text, "randset", "preflight")
    assert 'Stage "randset"' not in s and 'Say "STOP: Gate S failed' in s and "randset.py" in s


def test_a_nondeterministic_sampler_stops_before_training():
    block = _block(_chain(), "preflight", "train")
    assert "launch_ok" in block and 'Say "STOP: sampler not deterministic' in block


def _deliberate_stops(text):
    """The chain's STOP messages other than the Stage helper's own crash line."""
    return [m for m in re.findall(r'Say \(?"(STOP: [^"]*)"', text) if "$name" not in m]


def test_every_deliberate_stop_reads_as_one_to_the_watcher():
    stops = _deliberate_stops(_chain())
    for want in ("STOP: neuromorphic", "STOP: EXP-086", "STOP: torch", "STOP: tests failed",
                 "STOP: Gate C failed", "STOP: Gate R (train) failed", "STOP: Gate S failed",
                 "STOP: sampler not deterministic", "STOP: the aggregate"):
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


def _watch(tmp_path, status, rounds, crashes=0, boot=None):
    """watch087.sh against a stub ssh answering `status` (None: unreachable) and recording each
    launch, and a stub push recording each message. State persists in tmp_path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    (bin_ / "ssh").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{tmp_path / "ssh.log"}"\n'
        f'case "$*" in *launch087*) echo launch >> "{log}"; exit 0;; esac\n'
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
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "WATCH087_SLEEP": "0",
           "WATCH087_ROUNDS": str(rounds), "WATCH087_STATE": str(state),
           "WATCH087_PUSH": str(bin_ / "push")}
    r = subprocess.run(["bash", str(EXP / "watch087.sh")], env=env, capture_output=True,
                       text=True, timeout=60)
    calls = log.read_text().split("\n") if log.exists() else []
    crashes = (state / "crashes").read_text().strip() if (state / "crashes").exists() else "0"
    return r.returncode, [c for c in calls if c], crashes


BOOT = "boot 2026-12-06 01:00:00"
DEAD = f"False|py 0|ch 0|T 3|S 0|H 0|{BOOT}|2026-12-06 02:00:00 STOP: stage train failed"


@needs_bash
def test_watcher_relaunches_a_crashed_chain_and_stops_after_three(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=5)
    assert code == 4 and crashes == "3"
    assert calls.count("launch") == 2 and calls[-1] == "push EXP-087: third crash, not relaunching"


@needs_bash
def test_watcher_never_relaunches_on_an_unreachable_laptop(tmp_path):
    code, calls, crashes = _watch(tmp_path, None, rounds=4)
    assert code == 5 and crashes == "0" and calls == ["push EXP-087: laptop unreachable"]


@needs_bash
def test_watcher_relaunches_after_a_reboot_without_counting_a_crash(tmp_path):
    code, calls, crashes = _watch(tmp_path, DEAD, rounds=1, boot="boot 2026-12-05 01:00:00")
    assert calls == ["launch"] and crashes == "0"


@needs_bash
def test_watcher_exits_on_a_verdict(tmp_path):
    code, calls, _ = _watch(tmp_path, f"True|py 0|ch 0|T 12|S 60|H 8|{BOOT}|chain done",
                            rounds=2)
    assert code == 0 and calls == ["push EXP-087: verdict ready"]


@needs_bash
def test_watcher_pushes_a_gate_s_stop_without_relaunching(tmp_path):
    status = (f"False|py 0|ch 0|T 0|S 0|H 2|{BOOT}|2026-12-06 01:30:00 STOP: Gate S failed "
              f"(exit 1), the random set is not uniform; see stage_randset.log")
    code, calls, crashes = _watch(tmp_path, status, rounds=2)
    assert code == 3 and calls == ["push EXP-087: chain stopped"] and crashes == "0"


@needs_bash
def test_watcher_polls_the_laptop_exp087_checkout(tmp_path):
    _watch(tmp_path, f"False|py 4|ch 1|T 0|S 0|H 0|{BOOT}|stage train", rounds=1)
    sent = (tmp_path / "ssh.log").read_text()
    assert "experiments\\087_two_move_longer\\status087.ps1" in sent


def test_status_counts_this_runs_records():
    """The watcher's status line counts EXP-086's records, or the H/R pattern misses the Gate H
    (b) records (EXP-086's deferred M8)."""
    text = (EXP / "status087.ps1").read_text()
    assert "087_two_move_longer\\outputs" in text and "verdict087.txt" in text
    assert '"exp087_D_u32000_s*.json"' in text and '"exp087_J4V-*.json"' in text
    assert '"exp087_Hb_*.json"' in text and "chain087" in text
