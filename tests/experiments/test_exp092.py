"""Tests for EXP-092 (three-move against two-move targets at batch 222 on the desktop GPU, every
training leg run twice). The CPU stands in for the GPU. Each docstring names the defect it
catches."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neuromorphic.envs.cube import N_ACTIONS, SOLVED, apply_move
from neuromorphic.envs.cube_distance import ExactBFSDistance
from neuromorphic.training import value_iteration as vi

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "092_three_move_full_batch"
_spec = importlib.util.spec_from_file_location("exp092_cells", EXP / "cells.py")
sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs, proc, prepare, walks, manifest, handover, leg, twin, search, gates, run = (
    cells.load(f"exp092_{n}", EXP / f"{n}.py")
    for n in ("inputs", "proc", "prepare", "walks", "manifest", "handover", "leg", "twin",
              "search", "gates", "run"))
SCRIPTS = {"leg.py": leg, "handover.py": handover, "search.py": search}

SEED = 0
START, END, LEG = 4, 10, 3


def states_of(moves):
    s = SOLVED
    for a in moves:
        s = apply_move(s, a)
    return s


@pytest.fixture(autouse=True)
def pause_path(tmp_path, monkeypatch):
    """Every test looks for its own stop file, never the desktop's."""
    p = tmp_path / "pause_flag.txt"
    monkeypatch.setenv("EXP092_PAUSE_FILE", str(p))
    return p


def inline_spawn(calls=None, before=None):
    """proc.spawn's contract (an exit code) without a new process; `before` may sabotage a unit."""
    def spawn(script, *argv):
        argv = [str(a) for a in argv]
        if calls is not None:
            calls.append((script, argv))
        undo = before(script, argv) if before else None
        old = sys.argv
        sys.argv = [script, *argv]
        try:
            proc.main_guard(SCRIPTS[script].main)
            return 0
        except SystemExit as e:
            return e.code
        finally:
            sys.argv = old
            if undo:
                undo()
    return spawn


TINY = {"START": START, "END": END, "LEG": LEG, "BATCH": 3, "SYNC_EVERY": 2, "PROBE_EVERY": 2,
        "SEEDS": (SEED,)}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """One seed at tiny size: a fake EXP-087 arm D at START, a fake D40k walk state, the bundle,
    the VPS's walk list, the manifest and a passed handover, all on the CPU."""
    for k, v in TINY.items():
        monkeypatch.setattr(cells, k, v)
    monkeypatch.setattr(cells, "max_len_schedule", lambda: (lambda u: 5))
    monkeypatch.setattr(cells, "OUT", tmp_path / "out")
    monkeypatch.setattr(cells, "E87_OUT", tmp_path / "e87")
    monkeypatch.setattr(cells, "E88_OUT", tmp_path / "e88")
    monkeypatch.setattr(cells, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(inputs, "rel", lambda p: str(Path(p).resolve()))
    exclude = {states_of([0]), states_of([0, 2])}
    probe = [(states_of([1]), 1), (states_of([1, 3]), 2)]
    judge = cells.c75.make_judge(SEED, "X", cells.E75_OUT)
    ck = cells.c87.ckpt_dir(SEED, cells.E87_OUT)
    vi.train_judge(judge, "W", n_updates=START, batch=3, max_len=5, n_actions=N_ACTIONS,
                   exclude=exclude, probe=probe, seed=SEED, sync_every=2, probe_every=2, draws=1,
                   ckpt_dir=ck, log=lambda m: None, target_depth=2)
    prepare.copy_start(SEED)
    proc.write_json(cells.bundle_path(SEED), {
        "seed": SEED, "exclude": [inputs.enc(s) for s in exclude],
        "probe": [[inputs.enc(s), d] for s, d in probe], "leaf_distance": [],
        "heldout": {"9": [inputs.enc(states_of([1, 3, 5]))], "11": []}})
    proc.write_json(cells.cubes_path(SEED), {"seed": SEED, "states": [], "distances": []})
    proc.write_json(cells.bfs_ref_path(), {"line": "BFS 1 x"})
    start = walks.tracked(ck, START)
    _, end = walks.replay(start, exclude)
    d40 = cells.c88.ckpt_dir(SEED, cells.E88_OUT)
    d40.mkdir(parents=True)
    (d40 / "state.json").write_text(json.dumps({"update": END, "random_state": end}))
    (d40 / "judge.pt").write_bytes(b"d40k")
    rec = walks.record(SEED)
    assert rec["end_matches_d40k"] is True
    proc.write_json(cells.walks_path(SEED), rec)
    proc.write_json(cells.MANIFEST, manifest.build())
    monkeypatch.setattr(proc, "spawn", inline_spawn())
    handover.run("cpu")
    return tmp_path


def legs_done(arm="D3g"):
    return [json.loads(p.read_text()) for p in sorted(cells.OUT.glob(f"exp092_X_{arm}_*.json"))]


# ------------------------------------------------------------------ Settings and hashing


def test_constants_are_the_spec_values():
    """A constant drifted from spec sections 2, 3, 6 or 7."""
    assert cells.ARMS == ("D2g", "D3g") and cells.TARGET_DEPTH == {"D2g": 2, "D3g": 3}
    assert (cells.START, cells.END, cells.LEG, cells.BATCH) == (32000, 40000, 1000, 222)
    assert (cells.SYNC_EVERY, cells.PROBE_EVERY, cells.DRAWS) == (100, 250, 1)
    assert list(cells.SEEDS) == list(range(12)) and cells.DEVICE == "cuda"
    assert (cells.N_FIRST, cells.N_RANDOM, cells.BUDGET, cells.K) == (200, 800, 31, 4)
    assert cells.CLAIMS == (("1", "rand", 0.025), ("2", "d11", 0.0125), ("3", "d9", 0.0125))
    assert (cells.CLAIM_MIN, cells.GATE_W_MIN, cells.GATE_E_TOL) == (0.02, -0.03, 2)
    assert (cells.BFS_RUNS, cells.GATE_D_UPDATES, cells.PREFLIGHT_UPDATES) == (10, 1250, 100)
    assert (cells.PREFLIGHT_MAX_H, cells.MEM_PASSES, cells.MEM_SPEED) == (96.0, 4, 2133)
    assert {cells.max_len_schedule()(u) for u in range(cells.START, cells.END)} == {30}
    assert len(cells.legs()) == 8 and cells.legs()[-1] == (39000, 40000)
    assert cells.OUT == EXP / "outputs"


def test_picks_are_three_repeats_per_arm_and_six_gate_e_cells():
    """Spec sections 5 and 6: 6 of 24 random cells, 3 per arm; 4 EXP-084 and 2 D40k cells."""
    assert all(len(set(cells.repeat_picks(a))) == 3 for a in cells.ARMS)
    e = cells.gate_e_picks()
    assert [x[:2] for x in e] == [("X16k", "u9")] * 2 + [("X4k", "u9")] * 2 + [
        ("D40k", "rand200")] * 2
    assert len(set(e)) == 6 and e == cells.gate_e_picks()


def test_checkpoints_are_the_ones_train_judge_writes():
    assert cells.checkpoints(32000, 33000) == [32001, 32251, 32501, 32751, 33000]


def test_a_flipped_bit_changes_exactly_the_hash_of_its_part(world, tmp_path):
    """A hash over file names, shapes or a rounded value would miss a single flipped bit."""
    src = cells.handover_dir(SEED)
    want = inputs.ckpt_hashes(src)

    def flip_tensor(obj):
        if isinstance(obj, torch.Tensor) and obj.dtype == torch.float32 and obj.numel() > 1:
            obj.reshape(-1).view(torch.int32)[-1] ^= 1
            return True
        vals = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, list) else []
        return any(flip_tensor(v) for v in vals)
    for part in ("judge", "jt", "opt"):
        ck = tmp_path / part
        shutil.copytree(src, ck)
        sd = torch.load(ck / f"{part}.pt")
        assert flip_tensor(sd)
        torch.save(sd, ck / f"{part}.pt")
        got = inputs.ckpt_hashes(ck)
        assert [k for k in want if got[k] != want[k]] == [part]
    for part, key, at in (("walk", "random_state", 1), ("generator", "generator_state", None)):
        ck = tmp_path / part
        shutil.copytree(src, ck)
        st = json.loads((ck / "state.json").read_text())
        (st[key] if at is None else st[key][at])[5] ^= 1
        (ck / "state.json").write_text(json.dumps(st))
        got = inputs.ckpt_hashes(ck)
        assert [k for k in want if got[k] != want[k]] == [part]


def test_the_batch_digest_covers_order_count_and_every_cube():
    a, b = states_of([0]), states_of([1])

    def d(*batches):
        x = inputs.BatchDigest()
        for y in batches:
            x.add(y)
        return x.take()
    assert d([a, b]) == d([a], [b]) and d([a, b]) != d([b, a]) and d([a, b]) != d([a])
    x = inputs.BatchDigest()
    x.add([a])
    x.take()
    x.add([b])
    assert x.take() == d([b])  # reset at each checkpoint, so a paused leg resumes cleanly


def test_check_catches_a_changed_input_but_not_line_endings(tmp_path):
    p = tmp_path / "x.json"
    p.write_bytes(b'{"a":\n 1}\n')
    listed = {"k": inputs.file_sha(p)}
    old = inputs.rel
    try:
        inputs.rel = lambda q: "k"
        p.write_bytes(b'{"a":\r\n 1}\r\n')
        inputs.check([p], listed)
        p.write_bytes(b'{"a":\n 3}\n')
        with pytest.raises(inputs.InputMismatch):
            inputs.check([p], listed)
        p.unlink()
        with pytest.raises(inputs.InputMissing):
            inputs.check([p], listed)
    finally:
        inputs.rel = old


# ------------------------------------------------------------------ Laptop preparation


def test_the_800_cubes_keep_exp087s_200_first_and_repeat_none():
    """Moving the first 200 changes their search streams, and Gate W's comparison with EXP-088."""
    table = ExactBFSDistance(max_depth=5)._table
    ordered = sorted(s for s in table if s != SOLVED)
    first = random.Random(1).sample(ordered, 200)
    got = prepare.draw_cubes(3, ordered, first)
    assert got[:200] == first and len(got) == len(set(got)) == 800 and SOLVED not in got
    assert got == prepare.draw_cubes(3, ordered, first)
    assert got[200:] != prepare.draw_cubes(4, ordered, first)[200:]


def test_first_cubes_are_exp087s_tracked_set():
    rec = json.loads((cells.E87_OUT / "exp087_randset_s5.json").read_text())
    assert prepare.first_cubes(5) == [tuple(s) for s in rec["states"]]


def test_the_bundle_reproduces_gate_ts_margin(tmp_path, monkeypatch):
    """A leaf distance shifted by one position would move every margin without an error."""
    prov = ExactBFSDistance(max_depth=8)
    near = prov.states_at_distance(5)[::300]
    probe = [(states_of([1]), 1)] + [(s, 7) for s in near]  # labelled 7 so Gate T reads them
    c75 = cells.c75
    monkeypatch.setattr(c75, "probe_set", lambda seed, p: probe)
    monkeypatch.setattr(c75, "exclusion_set", lambda seed, p: {states_of([2])})
    monkeypatch.setattr(c75, "heldout_states", lambda d, seed, p: [states_of([d % 6])])
    monkeypatch.setattr(cells, "OUT", tmp_path)
    proc.write_json(cells.bundle_path(1), prepare.bundle_record(1, prov))
    b = inputs.Bundle(1)
    assert b.exclude == {states_of([2])} | {s for s, _ in probe} and b.probe == probe
    assert b.heldout == {9: [states_of([3])], 11: [states_of([5])]}
    judge = c75.make_judge(0, "X", cells.E75_OUT)
    a = leg.gatec88.measure(judge, probe, prov.distance, 1)
    assert leg.gatec88.measure(judge, b.probe, b.distance(), 1) == a and a["n"] == len(near)
    with pytest.raises(KeyError):
        b.distance()(SOLVED)  # never a leaf here; an unknown state must not read as a distance


def test_a_bundles_depth_9_set_is_the_published_cells():
    """The shipped held-out set must be the cubes EXP-075 to EXP-091 searched."""
    prov = ExactBFSDistance(max_depth=9)
    e74 = search.e75.e74
    agent, head, states, train_seed = e74.load_cell(9, 3)
    assert cells.c75.heldout_states(9, 3, prov) == states
    agent2, head2, ts2 = search.policy(3)
    assert ts2 == train_seed
    for x, y in ((agent.sensory, agent2.sensory), (head, head2)):
        a, b = x.state_dict(), y.state_dict()
        assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.slow
def test_a_bundles_depth_11_set_is_the_published_cells():
    prov = ExactBFSDistance(max_depth=11)
    assert cells.c75.heldout_states(11, 3, prov) == search.e75.load_cell(11, 3)[2]


# ------------------------------------------------------------------ Handover, legs, twins


def test_the_handover_keeps_everything_but_the_generator(world):
    src, dst = cells.start_dir(SEED), cells.handover_dir(SEED)
    for n in ("judge.pt", "jt.pt", "opt.pt"):
        assert (src / n).read_bytes() == (dst / n).read_bytes()
    a, b = (json.loads((d / "state.json").read_text()) for d in (src, dst))
    assert [k for k in a if a[k] != b[k]] == ["generator_state"] and set(a) == set(b)
    want = torch.Generator().manual_seed(cells.GEN_BASE + SEED).get_state().tolist()
    assert b["generator_state"] == want


def test_a_gpu_handover_names_its_device(world):
    """Without generator_device, train_judge's guard would refuse the start on the GPU."""
    monkey = dict(proc.stamp("cpu"))
    old, proc.stamp = proc.stamp, lambda d: monkey
    try:
        rec = handover.gate_c(SEED, [1, 2, 3], "cuda")
    finally:
        proc.stamp = old
    st = json.loads((cells.handover_dir(SEED) / "state.json").read_text())
    assert rec["pass"] and st["generator_device"] == "cuda" and st["generator_state"] == [1, 2, 3]


def test_gate_c_fails_a_start_that_is_not_the_tracked_arm_d(world):
    p = cells.c87.ckpt_dir(SEED, cells.E87_OUT) / "judge.pt"
    p.write_bytes(p.read_bytes() + b"x")
    (cells.OUT / cells.gatec_name(SEED)).unlink()
    with pytest.raises(proc.Stop) as e:
        handover.run("cpu")
    assert e.value.code == proc.MISMATCH and proc.latch_path().exists()


def test_two_different_generator_states_are_a_mismatch(world, monkeypatch):
    n = iter(range(9))
    monkeypatch.setattr(handover, "generator_states", lambda d: {"0": [next(n)]})
    with pytest.raises(proc.Stop) as e:
        handover.generators_twice("cpu")
    assert e.value.code == proc.MISMATCH


def straight(arm, tmp):
    """The arm trained in one call from the same handover."""
    ck = tmp / f"straight_{arm}"
    shutil.copytree(cells.handover_dir(SEED), ck)
    b = inputs.Bundle(SEED)
    judge = cells.c75.make_judge(SEED, "X", cells.E75_OUT)
    vi.train_judge(judge, "W", n_updates=END, batch=3, max_len=5, n_actions=N_ACTIONS,
                   exclude=b.exclude, probe=b.probe, seed=SEED, sync_every=2, probe_every=2,
                   draws=1, ckpt_dir=ck, log=lambda m: None, device="cpu",
                   target_depth=cells.TARGET_DEPTH[arm])
    return inputs.ckpt_hashes(ck)


def test_twin_legs_equal_a_straight_run_and_only_the_target_differs(world):
    """A leg that restarts a random stream, loses the optimizer, or trains an arm at the other
    arm's depth would change the result without an error."""
    twin.run("cpu")
    ends = {}
    for arm in cells.ARMS:
        ends[arm] = inputs.ckpt_hashes(cells.arm_dir(arm, SEED))
        assert ends[arm] == straight(arm, world), arm
        recs = legs_done(arm)
        assert sorted(r["end"] for r in recs) == [7, 10] and all(r["equal"] for r in recs)
        assert {r["target_depth"] for r in recs} == {cells.TARGET_DEPTH[arm]}
        t = json.loads((cells.OUT / cells.train_name(arm, SEED)).read_text())
        assert t["hash"] == ends[arm] and t["n_updates"] == END and t["encoder_drift"] > 0
    assert ends["D2g"]["walk"] == ends["D3g"]["walk"]
    assert ends["D2g"]["judge"] != ends["D3g"]["judge"]
    assert not list((cells.OUT / "twin").glob("*/*"))


def sabotage(monkeypatch, copy, patch):
    """Apply `patch()` (returns its undo) only while copy `copy` of a leg runs."""
    def before(script, argv):
        if script == "leg.py" and "--work" in argv and Path(argv[argv.index("--work") + 1]).name in copy:
            return patch()
    calls = []
    monkeypatch.setattr(proc, "spawn", inline_spawn(calls, before))
    return calls


def flip_weight_after(update):
    """One bit of one weight, flipped in memory after one update's step."""
    real = vi.train_step
    seen = [0]

    def step(judge, *a, **k):
        out = real(judge, *a, **k)
        seen[0] += 1
        if seen[0] == update:
            with torch.no_grad():
                judge.head[0].weight.view(-1).view(torch.int32)[7] ^= 1
        return out
    vi.train_step = step
    return lambda: setattr(vi, "train_step", real)


@pytest.mark.parametrize("copy", ["a", "b"])
def test_one_flipped_weight_bit_in_one_copy_stops_the_run_for_good(world, monkeypatch, copy):
    """Gate X's whole job. It must also latch: a retry, or a best of three, would launder it."""
    sabotage(monkeypatch, [copy], lambda: flip_weight_after(2))
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.MISMATCH and "judge" in str(e.value)
    assert not cells.arm_dir("D2g", SEED).exists()
    monkeypatch.setattr(proc, "spawn", inline_spawn())
    with pytest.raises(proc.Stop) as e:
        run.run("train", "cpu")
    assert e.value.code == proc.MISMATCH
    proc.latch_path().unlink()  # even with the latch gone, the record refuses
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.MISMATCH


def swap_cube_on_call(call):
    """One training cube replaced by another valid one, in a batch that is not at a checkpoint."""
    real = vi.random_walk_states
    seen = [0]

    def draw(*a, **k):
        out = real(*a, **k)
        seen[0] += 1
        if seen[0] == call:
            out[1] = apply_move(out[1], 4)
        return out
    vi.random_walk_states = draw
    return lambda: setattr(vi, "random_walk_states", real)


def test_a_wrong_cube_seen_by_both_copies_is_caught_by_the_vps_list(world, monkeypatch):
    """The twin check cannot see a cube both copies got wrong (spec section 5, check 2)."""
    sabotage(monkeypatch, ["a", "b"], lambda: swap_cube_on_call(2))
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.MISMATCH
    rec = legs_done("D2g")[0]
    assert rec["bad"] == ["update 7: training cubes differ from the VPS's"]


def test_a_damaged_input_file_stops_the_leg(world):
    """Both copies read the same bad file, so only the manifest can see it."""
    p = cells.bundle_path(SEED)
    rec = json.loads(p.read_text())
    rec["exclude"][0] = inputs.enc(states_of([4]))
    p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.MISMATCH and proc.latch_path().exists()


def test_a_damaged_start_stops_the_next_leg(world, monkeypatch):
    """Legs 2 to 8 start from files made on the desktop, which no manifest lists."""
    real = twin.run_leg

    def leg2_from_damage(arm, seed, folder, hash_file, a, b, device):
        if a == 7:
            sd = torch.load(folder / "jt.pt")
            sd["head.0.bias"].view(torch.int32)[0] ^= 1
            torch.save(sd, folder / "jt.pt")
        return real(arm, seed, folder, hash_file, a, b, device)
    monkeypatch.setattr(twin, "run_leg", leg2_from_damage)
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.MISMATCH


def test_a_crashed_copy_is_a_crash_not_a_mismatch(world, monkeypatch):
    """Reading a config error or a segfault as "the copies differ" would discard the run and send
    it to the laptop for a week."""
    monkeypatch.setattr(proc, "spawn", lambda *a: 3221225477)
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == 1 and not proc.latch_path().exists()


@pytest.mark.parametrize("at", [1, 2, 3, 5, 7])
def test_a_pause_at_any_checkpoint_changes_nothing(world, monkeypatch, pause_path, at):
    """A pause that loses the cube hash, restarts a stream or skips a leg."""
    real, n = inputs.ckpt_hashes, [0]

    def hashes(ck):
        if Path(ck).name == "ck" and "twin" in str(ck):
            n[0] += 1
            if n[0] == at:
                pause_path.write_text("x")
        return real(ck)
    monkeypatch.setattr(inputs, "ckpt_hashes", hashes)
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.PAUSED and not proc.latch_path().exists()
    pause_path.unlink()
    twin.run("cpu")
    for arm in cells.ARMS:
        assert real(cells.arm_dir(arm, SEED)) == straight(arm, world)
        assert all(r["restarts"] == [0, 0] for r in legs_done(arm))


class Killed(BaseException):
    pass


@pytest.mark.parametrize("where", ["log", "record", "promote", "cleanup"])
def test_a_kill_at_any_step_resumes_to_the_same_result(world, monkeypatch, where):
    """A power cut between the checkpoint and its log, the record and the promotion, or the
    promotion and the cleanup must not lose, repeat or skip a leg."""
    with monkeypatch.context() as m:
        if where == "log":
            real = proc.write_json

            def wj(path, rec):
                if Path(path).name == "log.json" and len(rec["checks"]) == 2:
                    raise Killed
                return real(path, rec)
            m.setattr(proc, "write_json", wj)
        elif where == "record":
            m.setattr(twin, "_promote", lambda *a: (_ for _ in ()).throw(Killed()))
        elif where == "promote":
            def torn(src, dst, want):
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / "judge.pt", dst / "judge.pt")
                raise Killed
            m.setattr(twin, "_promote", torn)
        else:
            real_rm = shutil.rmtree

            def rm(p, *a, **k):
                if Path(p).parent.name == "twin":
                    shutil.os.remove(Path(p) / "a" / "log.json")
                    raise Killed
                return real_rm(p, *a, **k)
            m.setattr(twin.shutil, "rmtree", rm)
        with pytest.raises(Killed):
            twin.run("cpu")
    twin.run("cpu")
    for arm in cells.ARMS:
        assert inputs.ckpt_hashes(cells.arm_dir(arm, SEED)) == straight(arm, world)
        assert [r["end"] for r in sorted(legs_done(arm), key=lambda r: r["end"])] == [7, 10]
    if where == "log":
        first = next(r for r in legs_done("D2g") if r["end"] == 7)
        assert first["restarts"] == [1, 0]


def test_the_copies_really_run_in_separate_processes(world, monkeypatch, tmp_path):
    """The command line the desktop uses, end to end through two real processes."""
    d = tmp_path / "drivers"
    d.mkdir()
    patch = {**TINY, "OUT": str(cells.OUT), "E87_OUT": str(cells.E87_OUT),
             "E88_OUT": str(cells.E88_OUT), "MANIFEST": str(cells.MANIFEST)}
    (d / "leg.py").write_text(f"""
import importlib.util, json, os, sys
from pathlib import Path
E = Path({str(EXP)!r})
spec = importlib.util.spec_from_file_location("exp092_cells", E / "cells.py")
c = sys.modules["exp092_cells"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
for k, v in json.loads({json.dumps(json.dumps(patch))}).items():
    setattr(c, k, Path(v) if isinstance(v, str) else v)
c.max_len_schedule = lambda: (lambda u: 5)
inputs = c.load("exp092_inputs", E / "inputs.py")
inputs.rel = lambda p: str(Path(p).resolve())
leg = c.load("exp092_leg", E / "leg.py")
open({str(tmp_path / 'pids')!r}, "a").write(str(os.getpid()) + "\\n")
c.load("exp092_proc", E / "proc.py").main_guard(leg.main)
""")
    monkeypatch.undo()
    for k, v in {**patch}.items():
        monkeypatch.setattr(cells, k, Path(v) if isinstance(v, str) else v)
    monkeypatch.setattr(cells, "max_len_schedule", lambda: (lambda u: 5))
    monkeypatch.setattr(inputs, "rel", lambda p: str(Path(p).resolve()))
    monkeypatch.setenv("EXP092_PAUSE_FILE", str(tmp_path / "never"))
    monkeypatch.setattr(proc, "HERE", d)
    rec = twin.run_leg("D3g", SEED, cells.handover_dir(SEED), cells.OUT / cells.gatec_name(SEED),
                       START, START + LEG, "cpu")
    assert rec["equal"] is True
    pids = (tmp_path / "pids").read_text().split()
    assert len(set(pids)) == 2 and str(os.getpid()) not in pids


def test_a_gpu_process_refuses_to_run_without_the_deterministic_settings(monkeypatch):
    """rocBLAS atomics left on could make a healthy GPU fail Gate D."""
    monkeypatch.setattr(proc, "setup_device", lambda n: torch.device("cuda"))
    monkeypatch.delenv("ROCBLAS_DEFAULT_ATOMICS_MODE", raising=False)
    with pytest.raises(proc.Stop) as e:
        proc.setup("cuda")
    assert e.value.code == proc.ASK
    seen = {}
    monkeypatch.setattr(proc.subprocess, "run",
                        lambda cmd, cwd, env: seen.update(env) or type("R", (), {"returncode": 0}))
    assert proc.spawn("leg.py", "--x") == 0
    assert all(seen[k] == v for k, v in proc.GPU_ENV.items())


def _pause_first_copy(monkeypatch, pause_path):
    """Pause copy a of the first leg at its first checkpoint; return its folder."""
    real, n = inputs.ckpt_hashes, [0]

    def hashes(ck):
        if Path(ck).name == "ck":
            n[0] += 1
            if n[0] == 1:
                pause_path.write_text("x")
        return real(ck)
    with monkeypatch.context() as m:
        m.setattr(inputs, "ckpt_hashes", hashes)
        with pytest.raises(proc.Stop) as e:
            twin.run("cpu")
    assert e.value.code == proc.PAUSED
    pause_path.unlink()
    return cells.twin_dir("D2g", SEED, 7) / "a"


def _flip_jt(ck):
    sd = torch.load(ck / "jt.pt")
    sd["head.0.bias"].view(torch.int32)[0] ^= 1
    torch.save(sd, ck / "jt.pt")


def test_a_copy_that_changed_during_a_clean_pause_is_a_mismatch(world, monkeypatch, pause_path):
    """Retraining it would hide exactly the corruption this run looks for (spec section 5)."""
    _flip_jt(_pause_first_copy(monkeypatch, pause_path) / "ck")
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.MISMATCH and proc.latch_path().exists()


def test_a_finished_copy_that_changed_is_a_mismatch(world, monkeypatch):
    """Copy a waits on disk while copy b trains, possibly across a pause."""
    real = twin.start_copy

    def one(arm, seed, d, h, work, *a):
        if work.name == "b":
            raise Killed
        real(arm, seed, d, h, work, *a)
    with monkeypatch.context() as m:
        m.setattr(twin, "start_copy", one)
        with pytest.raises(Killed):
            twin.run("cpu")
    _flip_jt(cells.twin_dir("D2g", SEED, 7) / "a" / "ck")
    with pytest.raises(proc.Stop) as e:
        twin.run("cpu")
    assert e.value.code == proc.MISMATCH


def test_a_copy_torn_by_a_kill_starts_its_leg_again(world, monkeypatch, pause_path):
    """Killed while writing a checkpoint: new files beside the old state.json, whose update number
    still matches the log, so only the content hash can refuse to continue from it."""
    work = _pause_first_copy(monkeypatch, pause_path)
    log = json.loads((work / "log.json").read_text())
    assert log.pop("paused") is True
    proc.write_json(work / "log.json", log)
    _flip_jt(work / "ck")
    twin.run("cpu")
    assert inputs.ckpt_hashes(cells.arm_dir("D2g", SEED)) == straight("D2g", world)
    assert next(r for r in legs_done("D2g") if r["end"] == 7)["restarts"] == [1, 0]


def test_a_resumed_copy_drops_its_pause_mark(world, monkeypatch, pause_path):
    """Kept, a later kill would read as corruption and discard a healthy run."""
    work = _pause_first_copy(monkeypatch, pause_path)
    start = json.loads((cells.OUT / cells.gatec_name(SEED)).read_text())["hash"]
    assert "paused" not in leg._open(work, cells.handover_dir(SEED), start, START)
    assert "paused" not in json.loads((work / "log.json").read_text())
