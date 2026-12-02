# EXP-086 Two-Move Targets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and launch EXP-086: arm D continues X16k from update 16,000 to 24,000 with two-move value-iteration targets at batch 222, compared against EXP-085's arm O (reused, checked by Gate R), on the laptop CPU.

**Architecture:** `value_iteration` gains `two_move_targets` and a `target_depth` argument (default 1, byte-identical to today). A new `experiments/086_two_step_targets/` reuses EXP-085's modules (rebase, Gate C helpers, the J4V cell, the aggregator's claim helpers) by loading them by path, as EXP-085 reused EXP-082. A laptop chain runs Gate C, Gate R (training part), pre-flight with the cost guard, training, search, Gate H with Gate R's search part, and the aggregator; a VPS timer watches it.

**Tech Stack:** Python 3 / PyTorch (CPU), pytest, PowerShell on the laptop, bash and systemd on the VPS.

**Spec:** `docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md`

## Global Constraints

- Distance-to-solved is an instrument only: `value_iteration` must never import `cube_distance` (an existing test enforces it).
- With `target_depth=1` every existing run is byte-identical: `tests/training/test_device_port.py` golden pins and `tests/experiments/test_exp085.py` pass unchanged.
- Arm D: start update 16,000, end 24,000, legs `(20000, 23751, 24000)`, records at 20,000 and 24,000, snapshot at 23,751; walk schedule = EXP-085 arm O's (`c85.max_len_schedule("O")`, 14 rising to 30 by 20,000); sync_every 100, probe_every 250, draws 1; **batch 222, target depth 2**.
- Gate T bar `a80.GATE_T_THRESHOLD` (0.13564) via `a80.gate_t`. Claim 1 bar 0.03, alpha `a80.CLAIM_ALPHA` (0.025), guard drop -0.05. Claim 2 via `a80.claim_verdict`.
- Cost guard: D's pre-flight s/update more than **1.5x** O's stops the chain deliberately.
- Device `cpu` on every record; 4 training workers, 12 search workers, spawn context.
- `H_SEED = 86`. Seeds `c75.EVAL_SEEDS` (0 to 11).
- No em-dashes in repo files; plain commit messages, no Co-Authored-By trailer; stage explicit paths.
- Worktree at `/root/projects/.wt/exp086`, branch `exp086-two-step-targets`; run python as `PYTHONPATH=src /root/projects/neuromorphic-nn-snn-research-project/.venv/bin/python`.
- Every Bash call passes an explicit timeout; no single call over 600 s.

## Review Focus

1. A batch holding the same state twice must give both copies a target (grandchildren are deduplicated per state, never across the batch, so the encoding stream is the spec's 27 per state). Test in Task 1.
2. A resumed D seed must keep target depth 2 and batch 222: `run` must pass the cells constants, never defaults. Test in Task 2.
3. Gate R's O search replay must produce exactly EXP-085's record field set, or Gate R voids spuriously. Test in Task 3.
4. The cost guard must stop the chain as a deliberate STOP (watcher exits 3 and pushes), not a failed stage (watcher relaunches). Test in Task 5.
5. Pulling `8ce5a4a` on the laptop collides with EXP-085's untracked output files of the same names; the deploy must move them aside, pull, and verify the tracked copies equal them before anything reads them. Check step in Task 6.

---

### Task 1: Two-move targets in `value_iteration`

**Files:**
- Modify: `src/neuromorphic/training/value_iteration.py` (after `bellman_targets`; `train_step`; `train_judge`)
- Test: `tests/training/test_value_iteration.py`

**Interfaces:**
- Produces: `two_move_targets(states, jt, n_actions, generator, draws=1, *, apply_fn=apply_move, goal_fn=is_solved, inverse_fn=inverse_action) -> torch.Tensor` (shape `(len(states),)`); `train_step(judge, jt, optimizer, states, n_actions, generator, draws=1, target_depth=1) -> float`; `train_judge(..., device="cpu", target_depth=1)`. `target_depth` not in (1, 2) raises `ValueError`.

- [ ] **Step 1: Write the failing tests** (reuse the file's `_ConstJudge`, `_judge`)

```python
def _brute2(s, values, n=N_ACTIONS):
    """Spec section 2 by hand: min over a of 1 if c_a solved, else 1 + min over b != inv(a) of
    (1 if c_ab solved else 1 + V(c_ab))."""
    if is_solved(s):
        return 0.0
    best = float("inf")
    for a in range(n):
        c = apply_move(s, a)
        if is_solved(c):
            best = min(best, 1.0); continue
        inner = min((1.0 if is_solved(g) else 1.0 + values.get(g, 5.0))
                    for b in range(n) if b != inverse_action(a) for g in [apply_move(c, b)])
        best = min(best, 1.0 + inner)
    return best

def test_two_move_target_matches_brute_force_on_random_states():
    """Catches any slip in the min/plus structure against a hand-written reference."""
    states = vi.random_walk_states(20, 8, random.Random(5), N_ACTIONS, exclude=set())
    vals = {g: float(i % 7) for i, g in enumerate(
        {apply_move(apply_move(s, a), b) for s in states for a in range(N_ACTIONS)
         for b in range(N_ACTIONS)})}
    y = vi.two_move_targets(states, _ConstJudge(vals), N_ACTIONS, torch.Generator())
    assert y.tolist() == pytest.approx([_brute2(s, vals) for s in states])

def test_two_move_target_is_0_1_2_near_solved():
    """Catches a solved state, a solved child or a solved grandchild not short-circuiting."""
    s1 = apply_move(SOLVED, 2)
    s2 = apply_move(apply_move(SOLVED, 0), 2)
    y = vi.two_move_targets([SOLVED, s1, s2], _ConstJudge({}), N_ACTIONS, torch.Generator())
    assert y.tolist() == [0.0, 1.0, 2.0]

def test_two_move_target_finds_a_best_grandchild_behind_a_worse_child():
    """Catches a greedy target that picks the best child first, then its best child."""
    s = apply_move(apply_move(apply_move(SOLVED, 0), 2), 4)
    c_good, c_bad = apply_move(s, 0), apply_move(s, 2)
    g = apply_move(c_bad, 4)
    vals = {c_good: 0.5, g: 1.0}  # children are never read, so c_good's 0.5 must not matter
    y = vi.two_move_targets([s], _ConstJudge(vals), N_ACTIONS, torch.Generator())
    assert y.item() == pytest.approx(min(_brute2(s, vals), 3.0)) and y.item() == pytest.approx(3.0)

def test_two_move_target_never_reads_children_or_backtracks():
    """Catches a target that also takes 1 + V(child), or that evaluates the backtrack to s.
    The spy sees exactly 27 states per state, none of them a child or s itself."""
    seen = []
    class Spy(_ConstJudge):
        def forward(self, states, generator):
            seen.append(list(states)); return super().forward(states, generator)
    states = vi.random_walk_states(3, 9, random.Random(7), N_ACTIONS, exclude=set())
    vi.two_move_targets(states, Spy({}), N_ACTIONS, torch.Generator(), draws=2)
    assert [len(x) for x in seen] == [27 * 3, 27 * 3]
    for s in states:
        kids = {apply_move(s, a) for a in range(N_ACTIONS)}
        assert not (kids | {s}) & set(seen[0][:27 * len(states)])

def test_two_move_target_gives_duplicate_states_their_own_targets():
    """Catches deduplication across the batch (it changes the encoding stream and the cost)."""
    s = apply_move(apply_move(apply_move(SOLVED, 1), 3), 5)
    calls = []
    class Spy(_ConstJudge):
        def forward(self, states, generator):
            calls.append(len(states)); return super().forward(states, generator)
    y = vi.two_move_targets([s, s], Spy({}), N_ACTIONS, torch.Generator())
    assert calls == [54] and y.shape == (2,) and y[0] == y[1]

def test_train_judge_target_depth_2_trains_differently_and_deterministically(tmp_path):
    """Catches target_depth being ignored, and a non-deterministic two-move path."""
    def run(depth, d):
        j = _judge(0)
        vi.train_judge(j, "A", n_updates=3, batch=4, max_len=6, n_actions=N_ACTIONS,
                       exclude=set(), probe=[], seed=0, sync_every=1, probe_every=10, draws=1,
                       ckpt_dir=tmp_path / d, log=lambda m: None, target_depth=depth)
        return j.state_dict()
    a, b, c = run(2, "a"), run(2, "b"), run(1, "c")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)

def test_target_depth_outside_1_2_is_refused():
    with pytest.raises(ValueError):
        vi.train_step(_judge(0), _ConstJudge({}), None, [SOLVED], N_ACTIONS,
                      torch.Generator(), target_depth=3)
```

Also extend the import line with `inverse_action` (already imported) and nothing else.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/training/test_value_iteration.py -q -k "two_move or target_depth"` (timeout 300000)
Expected: FAIL with `AttributeError: ... has no attribute 'two_move_targets'` / unexpected keyword `target_depth`.

- [ ] **Step 3: Implement** `two_move_targets` in `value_iteration.py` after `bellman_targets`. Per state, build the ordered list of grandchildren over `a` ascending then `b` ascending, skipping `b == inverse_fn(a)`, keeping first occurrences only (per state, never across states); concatenate all states' lists and make **one** `jt(...)` call per draw, mean over draws, as `bellman_targets` does. Solved grandchildren count 0 after evaluation (mask, like `bellman_targets`); a solved child gives that `a` the value 1; solved states get 0. Runs under `torch.no_grad()`. `train_step` gains `target_depth=1` and picks `bellman_targets` (1) or `two_move_targets` (2), raising `ValueError` otherwise, before any forward. `train_judge` gains `target_depth=1` (last keyword) and passes it to `train_step`; nothing is added to `state.json`. Update the module docstring with one sentence on EXP-086.

- [ ] **Step 4: Run tests to verify they pass, and the golden pins**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/training/test_value_iteration.py tests/training/test_device_port.py -q` (timeout 600000)
Expected: all pass.

- [ ] **Step 5: Mutation check.** Temporarily (a) drop the backtrack skip, (b) also take `1 + V(child)`, (c) dedupe across the batch; each must fail a named test above. Revert each; `git diff` shows only the intended change.

- [ ] **Step 6: Commit**

```bash
git add src/neuromorphic/training/value_iteration.py tests/training/test_value_iteration.py
git commit -m "EXP-086: two-move value-iteration targets behind target_depth (default 1 unchanged)"
```

### Task 2: EXP-086 cells, Gate C (start rebuild) and training

**Files:**
- Create: `experiments/086_two_step_targets/cells.py`, `gatec.py`, `train.py`
- Test: `tests/experiments/test_exp086.py`

**Interfaces:**
- Consumes: Task 1's `train_judge(..., target_depth=)`; EXP-085's `rebase.write_rebased(src, dst, seed, device)`, `rebase.rebase_seed`, `rebase.TENSOR_FILES`, `gatec.sets`, `gatec.measure`, `cells.max_len_schedule`, `cells.start_dir`, `cells.arm_root`, `cells.ckpt_dir`, `cells.snap_dir`, `cells.rebase_name`, `g81._write_json`, `g81._copy_atomic`, `g81._git_commit`, `c75.make_judge`, `t75.VI_ARM`, `t75._encoder_drift`, `t75._resumed_from`.
- Produces (cells): `ARM = "D"`, `CONTROL = "O"`, `ARMS = ("D",)`, `SRC_ARM = "X"`, `START = 16000`, `END = 24000`, `LEGS = (20000, 23751, 24000)`, `RECORD_LEGS = (20000, 24000)`, `SNAP_UPDATE = 23751`, `BATCH = 222`, `TARGET_DEPTH = 2`, `CONTROL_BATCH = 1000`, `SYNC_EVERY = 100`, `PROBE_EVERY = 250`, `DRAWS = 1`, `DEPTHS = (9, 11)`, `DEVICE = "cpu"`, `SEEDS`, `H_SEED = 86`, `OUT`, `E75_OUT`, `E82_OUT`, `E85_OUT`, `c85` (EXP-085 cells module), `max_len_schedule()` (= `c85.max_len_schedule("O")`), `SCHEDULE_LABEL = c85.schedule_label("O")`; paths `arm_root(out=None)`, `ckpt_dir(seed, out=None)`, `snap_dir(seed, out=None)`; names `gatec_name(seed)` `exp086_gatec_s{seed}.json`, `record_name(update, seed)` `exp086_D_u{update}_s{seed}.json`, `search_name(arm, depth, seed)` `exp086_J4V-{arm}_d{depth}_s{seed}.json`, `h_search_name(depth, seed)` `exp086_H_J4V-D_d{depth}_s{seed}.json`, `h_train_name(seed)` `exp086_Hb_D_s{seed}.json`, `r_train_name(seed)` `exp086_R_O_s{seed}.json`, `r_search_name(depth, seed)` `exp086_R_J4V-O_d{depth}_s{seed}.json`, `PREFLIGHT_NAME = "exp086_preflight.json"`.
- Produces (gatec): `gate_c(seed, e85_out=cells.E85_OUT, out=cells.OUT, *, device="cpu") -> dict`, `passed(seed, out) -> bool`, `pending(seeds, out) -> list[int]`.
- Produces (train): `train_to(ck, seed, device, n_updates, *, target_depth, batch, exclude=frozenset(), probe=None, sync_every=None, probe_every=None, draws=None, src_root=None, log=print) -> (judge, result)`; `run(seed, device, out=cells.OUT, *, batch=None, sync_every=None, probe_every=None, draws=None, src_root=None) -> list`; `pending(out) -> list[int]`; `main()` with `--device`, `--workers` (default 1), `--out-dir`.

- [ ] **Step 1: Write the failing tests.** Build fixtures the EXP-085 way (`t75tests._fake_encoder`, `_train_straight`, monkeypatched `START = 2`, `sets`, `measure`), with a fake EXP-085 out dir holding `start/judge_X_s12/` and an `exp085_rebase_O_s12.json` whose `source_sha256` is computed from it. Tests:
  - `test_constants_are_the_spec_values`: `BATCH == 222`, `TARGET_DEPTH == 2`, `CONTROL_BATCH == 1000`, `LEGS == (20000, 23751, 24000)`, `START == 16000`, `END == 24000`, `DEVICE == "cpu"`, `H_SEED == 86`, `max_len_schedule()(16000) == 14`, `(18000) == 22`, `(20000) == 30`, `(23999) == 30`, `BATCH * 27 <= c85.BATCH * 6`.
  - `test_gate_c_rebuilds_os_start_exactly`: after `gate_c`, D's `judge.pt`/`jt.pt`/`opt.pt` bytes equal `start/`'s; `state.json` has `update == START`, `random_state` and `probes` equal `start/`'s, `generator_state == torch.Generator().manual_seed(rebase_seed(12)).get_state().tolist()`; the record has `pass: True`.
  - `test_gate_c_fails_when_the_start_is_not_what_o_started_from`: change one byte of `start/opt.pt` (or the rebase record's hash), `gate_c` raises `SystemExit` and writes `pass: False`.
  - `test_gate_c_fails_on_a_start_at_another_update`.
  - `test_gate_c_never_writes_exp085`: hashes of every file under the fake EXP-085 dir unchanged.
  - `test_gate_c_keeps_a_started_arm`: a second `gate_c` on a D checkpoint already past START refuses to rebuild it (it re-checks the record and keeps the arm).
  - `test_legs_record_and_snapshot` (legs shrunk as EXP-085's `tworld`): records at the two record legs carry `arm "D"`, `target_depth 2`, `batch 222` (cells values, monkeypatched batch stays the cells constant in the record only if passed; assert the record equals what `run` passed), `max_len_schedule` = `SCHEDULE_LABEL`, `device "cpu"`, `continued_from` from the Gate C record; snapshot dir exists.
  - `test_run_trains_with_the_cells_target_and_batch` (Review Focus 2): monkeypatch `vi.train_judge` to capture kwargs; `run(SEED, "cpu", out)` passes `target_depth == cells.TARGET_DEPTH` and `batch == cells.BATCH` on a fresh run and on a resumed one.
  - `test_run_refuses_without_gate_c`.
  - `test_pending_lists_seeds_without_a_final_record`.
  - `test_train_workers_run_each_seed_in_a_spawned_process` (EXP-085's `_driver` pattern: "12 seeds, 2 workers" in stdout, non-zero exit with "no passing Gate C" in stderr, no "Pickl").

- [ ] **Step 2: Run to verify they fail**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/experiments/test_exp086.py -q` (timeout 600000)
Expected: FAIL (module files missing).

- [ ] **Step 3: Implement** `cells.py` (loads EXP-085's cells as `c85` and EXP-075's as `c75`, as EXP-085 loads EXP-075), `gatec.py` and `train.py`. Gate C order: refuse if the D checkpoint exists past START (keep it; a passing record must already exist); hash `start/`'s four files against `exp085_rebase_O_s{seed}.json`'s `source_sha256`; `rebase.write_rebased(start, ckpt_dir(seed), seed, device)`; re-read and check the three tensor files' hashes, `update`, `random_state`, `probes`, `generator_state`; write `exp086_gatec_s{seed}.json` with `pass`, every check, `continued_from: {"experiment": "EXP-085 start", "update": 16000}`, `git_commit`. `train.run` mirrors EXP-085's `run` legs (snapshot, past-leg refusal, record fields) for arm D with `target_depth=cells.TARGET_DEPTH`, `batch=batch or cells.BATCH`, schedule `cells.max_len_schedule()`, and adds `"target_depth"` to the record. `main` uses a spawn `ProcessPoolExecutor` and prints `EXP-086 train: {n} seeds, {w} workers, on {device}, legs {LEGS}`.

- [ ] **Step 4: Run tests to verify they pass** (same command). Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add experiments/086_two_step_targets/cells.py experiments/086_two_step_targets/gatec.py experiments/086_two_step_targets/train.py tests/experiments/test_exp086.py
git commit -m "EXP-086: cells, Gate C rebuilding O's start, and arm D training legs"
```

### Task 3: Search, Gate R, Gate H and the pre-flight

**Files:**
- Create: `experiments/086_two_step_targets/evaluate.py`, `gater.py`, `gateh.py`, `preflight.py`
- Test: `tests/experiments/test_exp086.py`

**Interfaces:**
- Consumes: Task 2's `train.train_to`, `cells.*`; EXP-085's `evaluate.run_cell` (for the field-set test), `e75.load_judge`, `e75.load_cell`, `e75.JudgeCritic`, `evaluate_lookahead`.
- Produces: `evaluate.run_cell(arm, depth, seed, device, out=cells.OUT, *, root=None, name=None, limit_states=None) -> dict` (arm "D" reads `cells.arm_root(out)`, arm "O" reads `c85.arm_root("O", cells.E85_OUT)` unless `root` is given), `evaluate.pending(out)` (D cells, depth 11 first), `evaluate.main()`; `gater.train_picks() -> list[int]` (2 seeds, `random.Random(H_SEED + 2)`), `gater.search_picks() -> list[tuple[int, int]]` (one `(depth, seed)` per depth, `random.Random(H_SEED + 3)`), `gater.run_train(device, out, *, e85_out=cells.E85_OUT)`, `gater.run_search(device, out, *, e85_out=cells.E85_OUT)`, `gater.same(a, b)`; `gateh.search_picks()` (2 D cells per depth, `random.Random(H_SEED)`), `gateh.train_picks()` (2 seeds, `random.Random(H_SEED + 1)`), `gateh.run_a`, `gateh.run_b`; `preflight.run(device, out, *, seed=0, train_fn=None) -> dict` writing `exp086_preflight.json` with `deterministic`, `s_per_update_d`, `s_per_update_o`, `ratio`, `launch_ok` (`ratio <= 1.5`), `processes`, `git_commit`.

- [ ] **Step 1: Write the failing tests**
  - `test_search_cell_is_exp085s_j4v` (copy EXP-085's search-cell test, monkeypatched `evaluate_lookahead` capturing kwargs: depth, mode "C", k 4, k_goal 4, `no_revisit=True`, generator seeded with the train seed).
  - `test_o_replay_record_has_exp085s_field_set` (Review Focus 3): run EXP-085's `run_cell` and EXP-086's `run_cell("O", ...)` against the same fake judge root with `evaluate_lookahead` stubbed; key sets are equal and every value but `wall_s` and `git_commit` is equal.
  - `test_picks_are_fixed_and_distinct`: Gate H and Gate R picks are the same on two calls, Gate R has one pick per depth, and seeds within each list are distinct.
  - `test_gate_r_train_replays_o_with_depth_1_batch_1000`: monkeypatch `train.train_to` to capture kwargs; `target_depth == 1`, `batch == cells.CONTROL_BATCH`, `n_updates == cells.END`, the checkpoint copied from `c85.snap_dir("O", seed, e85_out)` into a temp dir (the EXP-085 snapshot is untouched).
  - `test_gate_r_train_compares_tensor_by_tensor` (parametrized equal / one tensor off): record `equal` follows.
  - `test_gate_r_search_compares_everything_but_wall_and_commit`.
  - `test_gate_h_b_is_unavailable_when_preflight_says_not_deterministic` and `test_gate_h_b_replays_d_with_depth_2_batch_222`.
  - `test_preflight_reports_determinism_ratio_and_guard` (parametrized: D 1.0 s vs O 1.0 s -> `launch_ok` True; D 1.6 vs O 1.0 -> False; D 1.5 vs O 1.0 -> True), with a fake `train_fn` returning state dicts and walls.
  - `test_preflight_trains_each_run_in_its_own_process` (EXP-085's pattern).
  - `test_search_workers_run_each_cell_in_a_spawned_process` ("24 cells, 2 workers").
  - `test_both_pools_force_spawn` for `train.py` and `evaluate.py`.

- [ ] **Step 2: Run to verify they fail** (command as Task 2). Expected: FAIL, modules missing.

- [ ] **Step 3: Implement** the four modules on EXP-085's patterns. `preflight.run`: two D runs of 100 updates (`target_depth 2`, batch 222) from fresh `write_rebased` copies of `c85.start_dir(seed, cells.E85_OUT)`, each in its own subprocess (`--part train-once --which D`), then one O timing run (`--which O`: depth 1, batch 1000). `main` skips if the record exists and prints `pre-flight: deterministic {d}, D {x:.3f} s/update, O {y:.3f}, ratio {r:.2f}, launch_ok {ok}`. Gate R search reads O's tracked record from `cells.E85_OUT / c85.search_name("O", d, s)` and writes its replay into `out / cells.r_search_name(d, s)`.

- [ ] **Step 4: Run tests to verify they pass.** Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add experiments/086_two_step_targets/evaluate.py experiments/086_two_step_targets/gater.py experiments/086_two_step_targets/gateh.py experiments/086_two_step_targets/preflight.py tests/experiments/test_exp086.py
git commit -m "EXP-086: J4V search, Gate R (O training and search replay), Gate H, pre-flight with the cost guard"
```

### Task 4: Aggregator

**Files:**
- Create: `experiments/086_two_step_targets/aggregate.py`
- Test: `tests/experiments/test_exp086.py`

**Interfaces:**
- Consumes: `a80.one_sided_p`, `a80.far`, `a80.overall`, `a80.gate_t`, `a80.claim_verdict`, `a80.CLAIM_ALPHA`, `a80.GATE_T_THRESHOLD`; EXP-085 aggregate's `claim1_verdict`, `guard_trips`, `read_train`, `read_search` (for O's records, under EXP-085's own checks); Task 3's picks and `same`.
- Produces: `verdict(c_ok, r_ok, h_ok, t_ok, c1, p1, m1, c2, guard) -> str` returning exactly one of: `VOID`, `VOID (CONTROL NOT REPRODUCED)`, `VOID (NOT REPRODUCIBLE)`, `UNRESOLVED (ARM UNTRAINED)`, `TWO-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9`, `TWO-MOVE TARGETS PAY AT DEPTH 11`, `UNRESOLVED (GAIN BELOW RESOLUTION)`, `TWO-MOVE TARGETS COST DEPTH 9`, `ORDERING IMPROVES FAR OUT, SEARCH DOES NOT PAY`, `TWO-MOVE TARGETS DO NOT MOVE DEPTH 11`, in spec section 8's order; the UNRESOLVED (GAIN) row fires when `c1 != "CONFIRMED"` and `m1 >= 0.03` and `p1 >= CLAIM_ALPHA`. `run_all(out=cells.OUT, e85_out=cells.E85_OUT, e82_root=cells.E82_OUT) -> {"verdict", "lines", "reported"}`; `main()`.

- [ ] **Step 1: Write the failing tests** (an `_agg_world` like EXP-085's, writing D records into `out` and O records into a fake `e85_out` with EXP-085's names and fields):
  - `test_verdict_has_a_line_for_every_row_of_spec_section_8` (one call per row, each returning the row's exact text).
  - `test_claim_1_is_d_minus_o_at_depth_11`, `test_claim_1_reversed_does_not_confirm`.
  - `test_a_gain_of_003_that_does_not_resolve_is_unresolved_not_do_not_move` (diffs with mean 0.035 and p >= 0.025 -> `UNRESOLVED (GAIN BELOW RESOLUTION)`); and mean 0.02, p >= 0.025 -> `TWO-MOVE TARGETS DO NOT MOVE DEPTH 11`.
  - `test_the_guard_alone_gives_its_own_row` (Claim 1 refuted, d9 drop 0.08 significant -> `TWO-MOVE TARGETS COST DEPTH 9`).
  - `test_claim_2_is_d_minus_o_far_band`.
  - `test_untrained_d_is_unresolved`, `test_a_failed_gate_c_is_void`, `test_a_gate_r_training_mismatch_voids_as_control_not_reproduced`, `test_a_gate_r_search_mismatch_voids_as_control_not_reproduced`, `test_a_gate_h_mismatch_is_void_not_reproducible`.
  - `test_a_d_record_with_the_wrong_target_depth_or_batch_is_refused` (parametrized `target_depth` 1, `batch` 1000, `device` other, `n_updates` 20000 on a u24000 record).
  - `test_every_exp086_record_must_come_from_one_checkout` (O's EXP-085 records are exempt, their commit is 518ae04).

- [ ] **Step 2: Run to verify they fail.** Expected: FAIL, module missing.

- [ ] **Step 3: Implement** `aggregate.py` on EXP-085's shape: Gate C lines, Gate R line (`(train) PASS/FAIL; (search) PASS/FAIL`), Gate H line, Gate T for D, Claim 1 `J4V-D - J4V-O d11`, Claim 2, guard, `VERDICT:`; reported block: D and O against EXP-085's C and EXP-082's X16k at depths 9 and 11, margins at distances 7 to 11 (u16000 from EXP-082's X16k records, D and O at 20,000 and 24,000), D's loss, encoder drift, s/update, search secondaries and wall times, and the pre-flight ratio.

- [ ] **Step 4: Run tests to verify they pass.**

- [ ] **Step 5: Commit**

```bash
git add experiments/086_two_step_targets/aggregate.py tests/experiments/test_exp086.py
git commit -m "EXP-086: aggregator with section 8's rows, including the unresolved band and the guard row"
```

### Task 5: Laptop chain and VPS watcher

**Files:**
- Create: `experiments/086_two_step_targets/chain086.ps1`, `launch086.ps1`, `status086.ps1`, `watch086.sh`
- Modify: `CLAUDE.md` (test count line)
- Test: `tests/experiments/test_exp086.py`

**Interfaces:**
- Chain stage order: `check, gatec, gater, preflight, train, search, gateha, gatehb, aggregate`. `check`: neuromorphic resolves under the checkout's `src`, EXP-085's start dirs and O snapshots exist for every seed, `pytest tests/experiments/test_exp086.py tests/training/test_value_iteration.py -q -m "not slow"` passes. `gatec`: `gatec.py`. `gater`: `gater.py --part train`. `preflight`: `preflight.py`, then the chain reads `exp086_preflight.json` and, if `launch_ok` is not true, `Say "STOP: cost guard ..."` and exits 1 (a deliberate STOP, not `stage ... failed`). `train`: `--workers 4`. `search`: `--workers 12`. `gateha`: `gateh.py --part a` then `gater.py --part search`. `gatehb`: `gateh.py --part b`. Log `C:\Users\mlgbr\chain086.log`, verdict `C:\Users\mlgbr\verdict086.txt`, out `C:\Users\mlgbr\chain086.out`.
- `watch086.sh`: EXP-085's watcher with `086` names (`WATCH086_*` variables, state default `/root/scratch/exp086`, push titles `EXP-086: ...`).

- [ ] **Step 1: Write the failing tests**: `test_chain_has_every_stage_in_spec_order`; `test_chain_runs_on_the_laptop_cpu_with_4_and_12_workers`; `test_the_cost_guard_is_a_deliberate_stop` (the chain text contains `STOP: cost guard` and reads `launch_ok`; and the watcher, given a status line ending `STOP: cost guard ratio 1.80`, exits 3 with one push and no relaunch); `test_watcher_relaunches_a_crashed_chain_and_stops_after_three`, `test_watcher_never_relaunches_on_an_unreachable_laptop`, `test_watcher_relaunches_after_a_reboot_without_counting_a_crash`, `test_watcher_exits_on_a_verdict` (EXP-085's `_watch` helper, retargeted); `test_drivers_have_no_em_dashes_or_backticks_in_strings`; `test_the_run_device_is_the_laptop_cpu_everywhere`.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement** the four scripts from EXP-085's, with the names and stages above.

- [ ] **Step 4: Run the EXP-086 file and the EXP-085 file, then the count**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/experiments/test_exp086.py tests/experiments/test_exp085.py tests/training/test_value_iteration.py tests/training/test_device_port.py -q -m "not slow"` (timeout 600000), then `... -m pytest tests/ --collect-only -q | tail -1` and `-m "not slow" --collect-only` for the split.
Expected: all pass; update CLAUDE.md's count line to the new total (`as of 2026-12-02 (... not slow, ... slow; EXP-086 code)`), keeping 1486 in the history list.

- [ ] **Step 5: Commit**

```bash
git add experiments/086_two_step_targets/chain086.ps1 experiments/086_two_step_targets/launch086.ps1 experiments/086_two_step_targets/status086.ps1 experiments/086_two_step_targets/watch086.sh tests/experiments/test_exp086.py CLAUDE.md
git commit -m "EXP-086: laptop chain with the cost-guard stop, status, launch and VPS watcher"
```

### Task 6: Final review, merge and launch

- [ ] **Step 1:** Whole-branch review (executing-plans Final Review), fix pass, then the remaining `tests/training` and `tests/experiments` files in chunks under 600 s (the `tests/training` remainder in the background).
- [ ] **Step 2:** Merge `--no-ff` as `Merge exp086-two-step-targets: ...`, push, delete the branch and worktree.
- [ ] **Step 3 (Review Focus 5):** On the laptop (no ML job running there; check first): list the EXP-085 output files that `8ce5a4a` tracks and that exist untracked locally, move them to `C:\Users\mlgbr\exp085_pre_pull\` keeping paths, `git pull`, then compare each moved file with the checked-out one (JSON compared after normalising line endings, `.pt` byte for byte). Any difference: stop and report. Then confirm the 12 `start/` dirs and 12 `arm_O/.../snap_u23751/` dirs are untouched.
- [ ] **Step 4:** Install `exp086-watch.service` and `.timer` on the VPS from the EXP-085 units with `086` names and `WATCH086_STATE=/root/scratch/exp086/watch-laptop`, with the `notify-failure` OnFailure; launch the chain with `launch086.ps1`; enable the timer; confirm the first poll and the chain log reach `stage train` after Gate C, Gate R (train) and the pre-flight; read the pre-flight's ratio.
- [ ] **Step 5:** `secretary log`, a `pm note` on #29, and the vault tracker row for week 35.
