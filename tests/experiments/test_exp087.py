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
