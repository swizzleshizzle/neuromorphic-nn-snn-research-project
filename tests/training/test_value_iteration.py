"""Tests for value iteration (EXP-073). Each docstring names the bug it catches."""

from __future__ import annotations

import inspect
import random

import pytest
import torch
import torch.nn as nn

from neuromorphic.envs.cube import SOLVED, N_ACTIONS, apply_move, inverse_action, is_solved
from neuromorphic.training import value_iteration as vi
from neuromorphic.training.cube_baseline import CubeConfig, make_agent


def _judge(seed=0):
    torch.manual_seed(seed)
    return vi.judge_from_brain(make_agent(CubeConfig(arm="regionalized", seed=seed)))


def test_module_never_imports_the_bfs_provider():
    """Catches an answer leak at the source level."""
    src = inspect.getsource(vi)
    assert "cube_distance" not in src and "ExactBFSDistance" not in src


def test_random_walks_respect_length_and_exclusions():
    """Catches walks longer than max_len, length-0 walks, or an ignored exclusion list."""
    rng = random.Random(0)
    one_move = {apply_move(SOLVED, a) for a in range(N_ACTIONS)}
    states = vi.random_walk_states(200, 1, rng, N_ACTIONS, exclude=set())
    assert set(states) <= one_move
    banned = {apply_move(SOLVED, 0)}
    states = vi.random_walk_states(200, 1, random.Random(1), N_ACTIONS, exclude=banned)
    assert not (set(states) & banned) and len(states) == 200


class _ConstJudge(nn.Module):
    """Jt stub: value looked up per state (default 5.0)."""

    def __init__(self, values):
        super().__init__()
        self.values = {tuple(k): v for k, v in values.items()}

    def forward(self, states, generator):
        return torch.tensor([float(self.values.get(tuple(s), 5.0)) for s in states])


def test_bellman_target_is_zero_at_solved_and_one_next_to_it():
    """Catches a solved state getting 1 + min, or a solved child not counted as 0."""
    s1 = apply_move(SOLVED, 2)
    y = vi.bellman_targets([SOLVED, s1], _ConstJudge({}), N_ACTIONS, torch.Generator())
    assert y.tolist() == [0.0, 1.0]


def test_bellman_target_takes_one_plus_the_minimum_child():
    """Catches max instead of min, or a missing +1."""
    s = apply_move(apply_move(SOLVED, 0), 2)
    child = apply_move(s, 4)
    y = vi.bellman_targets([s], _ConstJudge({child: 2.0}), N_ACTIONS, torch.Generator())
    assert y.item() == pytest.approx(3.0)


def test_jt_is_a_frozen_copy_of_encoder_and_head():
    """Catches Jt sharing the live encoder (targets would move every update) or keeping grads."""
    judge = _judge()
    jt = vi.sync_target(judge)
    assert all(not p.requires_grad for p in jt.parameters())
    before = [p.detach().clone() for p in jt.parameters()]
    opt = vi.make_optimizer(judge, "A")
    states = vi.random_walk_states(16, 4, random.Random(0), N_ACTIONS, exclude=set())
    vi.train_step(judge, jt, opt, states, N_ACTIONS, torch.Generator().manual_seed(0))
    after = list(jt.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    moved = sum(float((p - q).abs().sum()) for p, q in
                zip(judge.sensory.parameters(), jt.sensory.parameters()))
    assert moved > 0.0


def test_arm_a_gradient_reaches_the_encoder_and_arm_b_leaves_it_untouched():
    """THE GATE E MECHANISM. Catches the EXP-047 failure (encoder silently frozen in arm A) and a
    leaky control (encoder moving in arm B). Inputs carry a live graph: no no_grad fixture."""
    states = vi.random_walk_states(16, 4, random.Random(0), N_ACTIONS, exclude=set())
    a = _judge()
    jt_a = vi.sync_target(a)
    w0 = a.sensory.fc1.weight.detach().clone()
    vi.train_step(a, jt_a, vi.make_optimizer(a, "A"), states, N_ACTIONS,
                  torch.Generator().manual_seed(0))
    assert not torch.equal(a.sensory.fc1.weight, w0)

    b = _judge()
    jt_b = vi.sync_target(b)
    w0 = b.sensory.fc1.weight.detach().clone()
    h0 = b.head[0].weight.detach().clone()
    vi.train_step(b, jt_b, vi.make_optimizer(b, "B"), states, N_ACTIONS,
                  torch.Generator().manual_seed(0))
    assert torch.equal(b.sensory.fc1.weight, w0)
    assert not torch.equal(b.head[0].weight, h0)


def test_judge_output_is_nonnegative_and_batched():
    """Catches a missing softplus or a shape bug in the batched forward."""
    states = vi.random_walk_states(8, 6, random.Random(2), N_ACTIONS, exclude=set())
    v = _judge()(states, torch.Generator().manual_seed(0))
    assert v.shape == (8,) and bool((v >= 0).all())


def test_targets_use_one_batched_call_per_draw():
    """Catches per-child encoding (n times slower) by counting judge calls."""
    calls = []

    class Spy(_ConstJudge):
        def forward(self, states, generator):
            calls.append(len(states))
            return super().forward(states, generator)

    states = vi.random_walk_states(5, 4, random.Random(3), N_ACTIONS, exclude=set())
    vi.bellman_targets(states, Spy({}), N_ACTIONS, torch.Generator(), draws=2)
    assert calls == [5 * N_ACTIONS, 5 * N_ACTIONS]


def test_sync_target_survives_a_judge_that_already_ran_a_live_graph_forward():
    """Catches sync_target deepcopying graph-attached membrane state. SensoryCortex.forward
    stores self.mem1/self.mem2 as plain attributes; after a grad-enabled forward (exactly what
    train_step does in arm A) those are non-leaf tensors, and torch's deepcopy protocol raises
    on a non-leaf tensor. Task 2's train_judge calls sync_target mid-training, after the judge has
    already run forward passes with gradients on, so this is not a hypothetical: the literal
    plan code raises RuntimeError here before any fix. A sync_target that resets the membrane
    state (or otherwise avoids deepcopying a graph-attached tensor) first must pass this."""
    judge = _judge()
    jt = vi.sync_target(judge)
    opt = vi.make_optimizer(judge, "A")
    states = vi.random_walk_states(8, 3, random.Random(0), N_ACTIONS, exclude=set())
    vi.train_step(judge, jt, opt, states, N_ACTIONS, torch.Generator().manual_seed(0))
    # judge.sensory now holds graph-attached mem1/mem2 from the training forward above.
    jt2 = vi.sync_target(judge)
    assert all(not p.requires_grad for p in jt2.parameters())
    assert all(torch.equal(p, q) for p, q in zip(judge.parameters(), jt2.parameters()))


def test_spearman_known_values():
    """Catches Pearson-on-values instead of ranks, and wrong tie handling."""
    assert vi.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert vi.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert vi.spearman([1, 2, 3, 4], [1, 4, 9, 1000]) == pytest.approx(1.0)
    assert vi.spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(0.8944, abs=1e-4)


def test_probe_restricts_the_gate_quantity_to_distances_7_to_11():
    """Catches Gate T computed over all distances (dominated by the easy shallow end)."""

    class Fake(nn.Module):
        def forward(self, states, generator):
            # perfect below 7, inverted from 7 to 11
            return torch.tensor([float(s[0]) for s in states])

    probe = [((d if d < 7 else 18 - d,), d) for d in range(1, 12) for _ in range(3)]
    out = vi.probe_judge(Fake(), probe, torch.Generator())
    assert out["spearman_all"] > 0.5
    assert out["spearman_7_11"] < -0.9
    assert out["monotone_7_11"] is False


def _tiny(tmp_path, n_updates, seed=0):
    judge = _judge(seed)
    probe = [(apply_move(SOLVED, a), 1) for a in range(3)]
    # sync_every=3, not the plan's literal 2: with sync_every=2 the resume split at update 2
    # lands exactly on a sync boundary (2 % 2 == 0), so the loop's own resync at the first
    # resumed update immediately overwrites whatever jt resume-loading produced, before any
    # train_step ever sees it. That masked the "resume re-syncs Jt from judge instead of loading
    # jt.pt" mutation: confirmed empirically that test_resume_equals_an_uninterrupted_run PASSED
    # even with that mutation applied, with sync_every=2. sync_every=3 does not divide the resume
    # point evenly, so the wrongly-resynced jt survives into the first resumed train_step and the
    # mutation is now observed (see commit c3ae237's body for the before/after run).
    return vi.train_judge(judge, "A", n_updates=n_updates, batch=8, max_len=3,
                          n_actions=N_ACTIONS, exclude=set(), probe=probe, seed=seed,
                          sync_every=3, probe_every=2, draws=1, ckpt_dir=tmp_path,
                          log=lambda *_: None), judge


def test_training_is_deterministic(tmp_path):
    """Catches unseeded randomness (global torch RNG, Python's random module)."""
    r1, j1 = _tiny(tmp_path / "a", 4)
    r2, j2 = _tiny(tmp_path / "b", 4)
    assert r1["loss_last"] == r2["loss_last"]
    assert all(torch.equal(p, q) for p, q in zip(j1.parameters(), j2.parameters()))


def test_resume_equals_an_uninterrupted_run(tmp_path):
    """Catches a resume that restarts the RNGs or the target net (a Windows Update restart
    would then silently change the run)."""
    full, jf = _tiny(tmp_path / "full", 4)
    _tiny(tmp_path / "split", 2)
    resumed, jr = _tiny(tmp_path / "split", 4)
    assert resumed["loss_last"] == full["loss_last"]
    assert all(torch.equal(p, q) for p, q in zip(jf.parameters(), jr.parameters()))


def _sched_train(tmp_path, n_updates, max_len):
    judge = _judge(0)
    probe = [(apply_move(SOLVED, a), 1) for a in range(3)]
    return vi.train_judge(judge, "A", n_updates=n_updates, batch=4, max_len=max_len,
                          n_actions=N_ACTIONS, exclude=set(), probe=probe, seed=0,
                          sync_every=1, probe_every=1, draws=1, ckpt_dir=tmp_path,
                          log=lambda *_: None)


def test_max_len_schedule_is_called_with_the_absolute_update(tmp_path, monkeypatch):
    """EXP-085. Catches a schedule indexed by updates-since-resume instead of the absolute update
    (an arm resumed mid-ramp would restart its ramp), or a schedule never consulted."""
    seen = []
    real = vi.random_walk_states
    monkeypatch.setattr(vi, "random_walk_states",
                        lambda n, ml, *a, **k: (seen.append(ml), real(n, ml, *a, **k))[1])
    sched = lambda u: 2 + u  # noqa: E731
    _sched_train(tmp_path, 3, sched)
    _sched_train(tmp_path, 5, sched)
    assert seen == [2, 3, 4, 5, 6]


def test_int_max_len_matches_a_constant_schedule(tmp_path):
    """EXP-085. Catches the schedule path drawing walks differently from the int path. That the int
    path itself is unchanged is pinned by tests/training/test_device_port.py's golden pins."""
    _sched_train(tmp_path / "a", 3, 4)
    _sched_train(tmp_path / "b", 3, lambda u: 4)
    assert (tmp_path / "a" / "judge.pt").read_bytes() == (tmp_path / "b" / "judge.pt").read_bytes()


# EXP-086: two-move targets.

def _brute2(s, values, n=N_ACTIONS):
    """Spec section 2 by hand: min over a of 1 if c_a is solved, else 1 + min over b != inv(a)
    of (1 if c_ab is solved else 1 + V(c_ab))."""
    if is_solved(s):
        return 0.0
    best = float("inf")
    for a in range(n):
        c = apply_move(s, a)
        if is_solved(c):
            best = min(best, 1.0)
            continue
        inner = min(1.0 if is_solved(g) else 1.0 + values.get(g, 5.0)
                    for b in range(n) if b != inverse_action(a) for g in [apply_move(c, b)])
        best = min(best, 1.0 + inner)
    return best


def test_two_move_target_matches_brute_force_on_random_states():
    """Catches any slip in the min and plus structure against a hand-written reference."""
    states = vi.random_walk_states(20, 8, random.Random(5), N_ACTIONS, exclude=set())
    grand = {apply_move(apply_move(s, a), b) for s in states for a in range(N_ACTIONS)
             for b in range(N_ACTIONS)}
    vals = {g: float(i % 7) for i, g in enumerate(sorted(grand))}
    y = vi.two_move_targets(states, _ConstJudge(vals), N_ACTIONS, torch.Generator())
    assert y.tolist() == pytest.approx([_brute2(s, vals) for s in states])


def test_two_move_target_is_0_1_2_near_solved():
    """Catches a solved state, a solved child or a solved grandchild not short-circuiting."""
    s1 = apply_move(SOLVED, 2)
    s2 = apply_move(apply_move(SOLVED, 0), 2)
    y = vi.two_move_targets([SOLVED, s1, s2], _ConstJudge({}), N_ACTIONS, torch.Generator())
    assert y.tolist() == [0.0, 1.0, 2.0]


def test_two_move_target_finds_a_best_grandchild_behind_a_worse_child():
    """Catches a greedy target that takes the best child first and then its best child, and a
    target that reads children at all: c_good's low value must change nothing."""
    s = apply_move(apply_move(apply_move(SOLVED, 0), 2), 4)
    c_good, c_bad = apply_move(s, 0), apply_move(s, 2)
    g = apply_move(c_bad, 4)
    vals = {c_good: 0.5, g: 1.0}
    y = vi.two_move_targets([s], _ConstJudge(vals), N_ACTIONS, torch.Generator())
    assert y.item() == pytest.approx(3.0) == _brute2(s, vals)


def test_two_move_target_never_reads_children_or_backtracks():
    """Catches a target that also takes 1 + V(child), or that evaluates the backtrack to s.
    Each state's 27 evaluated states are its distinct non-backtracking grandchildren."""
    seen = []

    class Spy(_ConstJudge):
        def forward(self, states, generator):
            seen.append(list(states))
            return super().forward(states, generator)

    states = vi.random_walk_states(3, 9, random.Random(7), N_ACTIONS, exclude=set())
    vi.two_move_targets(states, Spy({}), N_ACTIONS, torch.Generator(), draws=2)
    assert [len(x) for x in seen] == [27 * 3, 27 * 3]
    for i, s in enumerate(states):
        mine = seen[0][27 * i:27 * (i + 1)]
        want = {apply_move(apply_move(s, a), b) for a in range(N_ACTIONS)
                for b in range(N_ACTIONS) if b != inverse_action(a)}
        assert set(mine) == want and len(set(mine)) == 27
        assert not ({apply_move(s, a) for a in range(N_ACTIONS)} | {s}) & set(mine)


def test_two_move_target_gives_duplicate_states_their_own_targets():
    """Catches deduplication across the batch (it changes the encoding stream and the cost)."""
    s = apply_move(apply_move(apply_move(SOLVED, 1), 3), 5)
    calls = []

    class Spy(_ConstJudge):
        def forward(self, states, generator):
            calls.append(len(states))
            return super().forward(states, generator)

    y = vi.two_move_targets([s, s], Spy({}), N_ACTIONS, torch.Generator())
    assert calls == [54] and y.shape == (2,) and y[0] == y[1]


def test_train_judge_target_depth_2_trains_differently_and_deterministically(tmp_path):
    """Catches target_depth being ignored, and a non-deterministic two-move path."""
    def run(depth, d):
        j = _judge(0)
        vi.train_judge(j, "A", n_updates=3, batch=4, max_len=6, n_actions=N_ACTIONS,
                       exclude=set(), probe=[(apply_move(SOLVED, 0), 1)], seed=0, sync_every=1,
                       probe_every=10, draws=1,
                       ckpt_dir=tmp_path / d, log=lambda m: None, target_depth=depth)
        return j.state_dict()

    a, b, c = run(2, "a"), run(2, "b"), run(1, "c")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


@pytest.mark.parametrize("depth", [0, 4])
def test_target_depth_outside_1_2_3_is_refused(depth):
    """Catches a typo'd depth silently training with one-move targets. (EXP-089 made 3 valid, so
    the invalid examples moved to 0 and 4.)"""
    with pytest.raises(ValueError):
        vi.train_step(_judge(0), _ConstJudge({}), None, [SOLVED], N_ACTIONS,
                      torch.Generator(), target_depth=depth)


# EXP-089: three-move targets.

def _children(s, n=N_ACTIONS):
    return {apply_move(s, a) for a in range(n)}


def _endpoints3(s, n=N_ACTIONS):
    """Distinct non-backtracking three-move endpoints of s, minus the children of s."""
    out = set()
    for a in range(n):
        c = apply_move(s, a)
        for b in range(n):
            if b == inverse_action(a):
                continue
            g = apply_move(c, b)
            for d in range(n):
                if d != inverse_action(b):
                    out.add(apply_move(g, d))
    return out - _children(s, n)


def _brute3(s, values, n=N_ACTIONS):
    """Spec section 2 by hand, endpoints equal to a child of s left out."""
    if is_solved(s):
        return 0.0
    kids = _children(s, n)
    best = float("inf")
    for a in range(n):
        c = apply_move(s, a)
        if is_solved(c):
            best = min(best, 1.0)
            continue
        mid = float("inf")
        for b in range(n):
            if b == inverse_action(a):
                continue
            g = apply_move(c, b)
            if is_solved(g):
                mid = min(mid, 1.0)
                continue
            ends = [apply_move(g, d) for d in range(n) if d != inverse_action(b)]
            ends = [e for e in ends if e not in kids]
            if ends:
                mid = min(mid, 1.0 + min(1.0 if is_solved(e) else 1.0 + values.get(e, 5.0)
                                         for e in ends))
        best = min(best, 1.0 + mid)
    return best


def test_three_move_target_matches_brute_force_on_random_states():
    """Catches any slip in the three-level min and plus structure against a hand reference."""
    states = vi.random_walk_states(20, 10, random.Random(5), N_ACTIONS, exclude=set())
    ends = sorted(set().union(*(_endpoints3(s) for s in states)))
    vals = {e: float(i % 7) for i, e in enumerate(ends)}
    y = vi.three_move_targets(states, _ConstJudge(vals), N_ACTIONS, torch.Generator())
    assert y.tolist() == pytest.approx([_brute3(s, vals) for s in states])


def test_three_move_target_is_exact_within_3_moves_with_garbage_v():
    """Spec section 2 (amended): within 3 moves of solved the target is the true distance
    whatever non-negative value the judge returns. Catches a solved node at any level that does
    not short-circuit, and an off-by-one in the plus chain. The BFS table is a test instrument."""
    from neuromorphic.envs.cube_distance import ExactBFSDistance
    bfs = ExactBFSDistance(max_depth=3)
    states = [s for d in range(4) for s in bfs.states_at_distance(d)]
    rng = random.Random(3)

    class Garbage(nn.Module):
        def forward(self, xs, generator):
            return torch.tensor([rng.uniform(0.0, 50.0) for _ in xs])

    y = vi.three_move_targets(states, Garbage(), N_ACTIONS, torch.Generator())
    assert y.tolist() == [float(bfs.distance(s)) for s in states]


def test_three_move_target_evaluates_exactly_the_120_non_child_endpoints():
    """Catches a child evaluated (the d-1 guess the target exists to remove), a dropped endpoint
    that is not a child, a grandchild or s evaluated, or dedup missing. One call per draw."""
    seen = []

    class Spy(_ConstJudge):
        def forward(self, states, generator):
            seen.append(list(states))
            return super().forward(states, generator)

    states = vi.random_walk_states(3, 12, random.Random(7), N_ACTIONS, exclude=set())
    vi.three_move_targets(states, Spy({}), N_ACTIONS, torch.Generator(), draws=2)
    assert [len(x) for x in seen] == [120 * 3, 120 * 3]
    for i, s in enumerate(states):
        mine = seen[0][120 * i:120 * (i + 1)]
        grand = {apply_move(c, b) for c in _children(s) for b in range(N_ACTIONS)}
        assert set(mine) == _endpoints3(s) and len(set(mine)) == 120
        assert not (_children(s) | grand | {s}) & set(mine)


def test_three_move_target_with_a_solved_child_is_1():
    """Catches a solved child not short-circuiting when the judge reads 0 everywhere (it would
    give 3 through an endpoint)."""
    s = apply_move(SOLVED, 3)
    vals = {e: 0.0 for e in _endpoints3(s)}
    y = vi.three_move_targets([s], _ConstJudge(vals), N_ACTIONS, torch.Generator())
    assert y.item() == 1.0


def test_three_move_target_with_a_solved_grandchild_is_2():
    """Catches a solved grandchild not short-circuiting (it would give 3 through an endpoint)."""
    s = apply_move(apply_move(SOLVED, 0), 2)
    vals = {e: 0.0 for e in _endpoints3(s)}
    y = vi.three_move_targets([s], _ConstJudge(vals), N_ACTIONS, torch.Generator())
    assert y.item() == 2.0


def test_three_move_target_gives_duplicate_states_their_own_targets():
    """Catches deduplication across the batch (it changes the encoding stream and the cost)."""
    s = apply_move(apply_move(apply_move(apply_move(SOLVED, 1), 3), 5), 0)
    calls = []

    class Spy(_ConstJudge):
        def forward(self, states, generator):
            calls.append(len(states))
            return super().forward(states, generator)

    y = vi.three_move_targets([s, s], Spy({}), N_ACTIONS, torch.Generator())
    assert calls == [240] and y.shape == (2,) and y[0] == y[1]


def test_train_judge_target_depth_3_trains_differently_and_deterministically(tmp_path):
    """Catches target_depth=3 being ignored or falling back to depth 2, and a non-deterministic
    three-move path."""
    def run(depth, d):
        j = _judge(0)
        vi.train_judge(j, "A", n_updates=2, batch=3, max_len=6, n_actions=N_ACTIONS,
                       exclude=set(), probe=[(apply_move(SOLVED, 0), 1)], seed=0, sync_every=1,
                       probe_every=10, draws=1,
                       ckpt_dir=tmp_path / d, log=lambda m: None, target_depth=depth)
        return j.state_dict()

    a, b, c = run(3, "a"), run(3, "b"), run(2, "c")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


def test_on_batch_sees_every_trained_batch_and_changes_nothing(tmp_path, monkeypatch):
    """EXP-092's hook: a hook called before the step, on a copy drawn separately, or only at
    checkpoints would let the logged cubes differ from the trained ones; one that draws from a
    generator would change the run."""
    kw = dict(n_updates=4, batch=5, max_len=6, n_actions=N_ACTIONS, exclude=set(),
              probe=[(apply_move(SOLVED, 0), 1)], seed=3, sync_every=2, probe_every=3, draws=1,
              log=lambda m: None, target_depth=2)
    events = []
    real = vi.train_step

    def spy(judge, jt, opt, states, *a, **k):
        out = real(judge, jt, opt, states, *a, **k)
        events.append(("step", list(states)))
        return out
    monkeypatch.setattr(vi, "train_step", spy)

    vi.train_judge(_judge(), "W", ckpt_dir=tmp_path / "plain", **kw)
    plain = [s for _, s in events]
    events.clear()
    vi.train_judge(_judge(), "W", ckpt_dir=tmp_path / "hook",
                   on_batch=lambda u, s: events.append((u, list(s))), **kw)
    assert [e[0] for e in events] == ["step", 0, "step", 1, "step", 2, "step", 3]
    assert [s for u, s in events if u != "step"] == plain
    for f in ("judge.pt", "jt.pt", "opt.pt", "state.json"):
        assert (tmp_path / "plain" / f).read_bytes() == (tmp_path / "hook" / f).read_bytes(), f
