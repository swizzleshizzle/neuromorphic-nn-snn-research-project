# EXP-089 Implementation Plan: three-move targets from 32,000 to 40,000

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue EXP-087's arm D from its update-32,000 checkpoint to 40,000 with three-move value-iteration targets at batch 50 (arm D3), and compare it head to head with EXP-088's D40k (reused) at depth 11, on random cubes and on EXP-088's never-seen cubes.

**Architecture:** One change under `src/`: `three_move_targets` beside `two_move_targets` in `value_iteration`, selected by `target_depth=3`. A new `experiments/089_three_move_targets/` loads EXP-088's modules (`cells`, `gatec`, `train`, `evaluate`, `gater`, `aggregate`) the way EXP-088 loaded EXP-087's. Gate V replays the walk stream from the tracked update-32,000 random state before training; training is EXP-086's `train_to` with depth 3 and batch 50.

**Tech Stack:** Python 3.13 (laptop) / 3.10 (VPS), torch 2.13.0+cpu, pytest, PowerShell chain, bash watcher with a systemd timer.

**Spec:** `docs/superpowers/specs/2026-12-15-exp089-three-move-targets-design.md` (amended 2026-12-15 before any number: exactness test, Gate V timing, two verdict rows).

## Global Constraints

- Arm D3: EXP-087's arm D settings (sync_every 100, probe_every 250, draws 1, O's schedule at its 30-move ceiling, exclusion plus probe, readout `wide`, hidden 512, Adam head 1e-3 and encoder 1e-4) except `target_depth` **3** and batch **50**; START 32000, END 40000; LEGS (39751, 40000), RECORD_LEGS (40000,), SNAP_UPDATE 39751. No midpoint.
- Three-move target: 120 evaluated endpoints per non-solved state (126 distinct, the 6 equal to children dropped); per-state dedup, never across the batch; one batched judge call per draw; children and grandchildren only checked for solved. Depths 1 and 2 byte-identical.
- Judges: `D3-40k` (this run, `outputs/arm_D3/`), `D40k` (EXP-088, reused from `experiments/088_two_move_40k/outputs/arm_D/`, never re-searched except by Gate R).
- Sets: random cubes from EXP-087's `exp087_randset_s<seed>.json`; U and K from EXP-088's `exp088_sets_s<seed>.json` (must have `pass` True); budget 31.
- Search cell: J4V, mode C, k 4, goal check at 4, no-revisit, n 200. 60 cells: D3-40k on d9, d11, rand, U, K.
- Claims: one-sided exact sign-flip over 4096 flips, alpha 0.025, bar 0.03 on Claims 1 to 3; guard trips at mean <= -0.05 with drop p < 0.025; Gate T bar 0.13564.
- Pre-flight: seed 0 plus seeds 1 to 3 alongside, 100 updates each from temp copies of the start; STOP when seed 0's s/update is above **7.5**.
- `H_SEED = 89`. Device `cpu`; training 4 workers, search 12, Gate V 4; spawn; torch must equal EXP-088's `torch_version`.
- One `git_commit` across every EXP-089 record.
- No em-dashes in repo files; plain commit messages with no Co-Authored-By trailer; stage explicit paths.
- Every Bash call passes an explicit timeout (default is 120 s, ceiling 600 s); worktree runs prefix `PYTHONPATH=src`.

**Rulings carried into this plan:**
- Ruling: `test_target_depth_outside_1_2_is_refused` uses depth 3 as its invalid example; it becomes `test_target_depth_outside_1_2_3_is_refused` with depths 0 and 4. Same strength, a different invalid value. Cost if wrong: none.
- Ruling: `three_move_targets` is a separate function; `two_move_targets` is not touched or refactored into a shared n-move helper, because the order of the flat list decides each state's encoder noise and depth 2 must stay byte-identical. Cost if wrong: some duplicated loop code.
- Ruling: Gate V replays from the tracked update-32,000 random state, not from update 0 (spec amended). Gate C proves D3's start is that file and EXP-088's Gate V proved a replay from 0 reaches it. Cost if wrong: none; the anchor chain is the same.
- Ruling: Gate R (train) hard-codes depth 2, batch 222 and EXP-088's `snap_u39751` as its own constants (`R_TARGET_DEPTH`, `R_BATCH`), never EXP-089's cells values. Cost if wrong: none.
- Ruling: the merge and the laptop launch wait for Michael's OK, as for EXP-087 and EXP-088.

## Review Focus

- A dropped endpoint that is not a child, or a child that is evaluated: the Spy test checks the exact 120-set per state against a brute-force enumeration minus children. (Task 1 `test_three_move_target_evaluates_exactly_the_120_non_child_endpoints`.)
- Gate V passing for the wrong reason: a replay at batch 222 must fail the prediction, and a U state planted in the replayed stream must fail the U check. (Task 2 `test_gate_v_at_batch_222_does_not_predict_d3`, `test_gate_v_fails_a_planted_u_state`.)
- The pre-flight leaving the arm folder advanced: after it, D3's `state.json` is still at 32,000 and its four files are byte-identical. (Task 4 `test_preflight_never_touches_the_arm_folder`.)
- Gate R (train) silently using depth 3 and batch 50: captured `train_to` kwargs must be 2 and 222. (Task 4 `test_gate_r_train_replays_exp088_at_depth_2_batch_222`.)
- A significant small loss printing "DO NOT MOVE": every verdict row exact. (Task 5 `test_verdict_has_every_row_of_spec_section_8`.)

---

### Task 1: `three_move_targets` and `target_depth=3`

**Files:**
- Modify: `src/neuromorphic/training/value_iteration.py` (new function after `two_move_targets`; `train_step` dispatch; `train_judge` docstring)
- Test: `tests/training/test_value_iteration.py`

**Interfaces:**
- Produces: `three_move_targets(states, jt, n_actions, generator, draws=1, *, apply_fn=apply_move, goal_fn=is_solved, inverse_fn=inverse_action) -> torch.Tensor` (float32, on `jt`'s output device); `train_step(..., target_depth=3)` calls it; any depth outside 1 to 3 raises `ValueError`.

- [ ] **Step 1: Write the failing tests** (a `_brute3(s, values)` reference beside `_brute2`, spec section 2's formula by hand, skipping endpoints that equal a child of s):
  - `test_three_move_target_matches_brute_force_on_random_states` (20 walk states up to 10 moves, values `float(i % 7)` over the sorted endpoint set).
  - `test_three_move_target_is_exact_within_3_moves_with_garbage_v`: every state at BFS distance 0 to 3 (`ExactBFSDistance(max_depth=3)`, a test instrument), a judge returning `random.Random(3).uniform(0, 50)` per call position; `y == distance` exactly.
  - `test_three_move_target_evaluates_exactly_the_120_non_child_endpoints`: Spy judge with `draws=2`; 2 calls of `120 * 3`; per state the slice equals the brute-force endpoint set minus children, 120 distinct, and contains no child, grandchild or s.
  - `test_three_move_target_with_a_solved_child_is_1` (s one move from solved, all values 0.0, `y == 1.0`) and `test_three_move_target_with_a_solved_grandchild_is_2`.
  - `test_three_move_target_gives_duplicate_states_their_own_targets` (`[s, s]` makes one call of 240).
  - `test_train_judge_target_depth_3_trains_differently_and_deterministically` (as the depth-2 test: two depth-3 runs equal, a depth-2 run differs).
  - Rename and change `test_target_depth_outside_1_2_is_refused` to `test_target_depth_outside_1_2_3_is_refused`, parametrized over 0 and 4 (ruling above).

- [ ] **Step 2: Run to verify they fail.**
  Run: `PYTHONPATH=src timeout 600 .venv/bin/python -m pytest tests/training/test_value_iteration.py -q -m "not slow"`
  Expected: the new tests fail with `AttributeError: ... three_move_targets`; the depth-4 refusal passes already, the depth-3 one did before.

- [ ] **Step 3: Implement `three_move_targets`** with `two_move_targets`' shape: per state a dict of endpoint to flat index, built in a, b, c order (b != inverse(a), c != inverse(b)), skipping an endpoint in the state's child set (index None); then the min over a of (1 if child solved, else 1 + min over b of (1 if grandchild solved, else 1 + min over c of (1 if endpoint solved else 1 + V))), with None endpoints left out of the inner min. Add the depth-3 branch to `train_step`, the error message "must be 1, 2 or 3", and the docstring line.

- [ ] **Step 4: Run to verify they pass.** Same command, plus `PYTHONPATH=src timeout 600 .venv/bin/python -m pytest tests/training/test_device_port.py tests/experiments/test_exp086.py -q -m "not slow"` (the golden pins and the depth-2 tests: depths 1 and 2 unchanged). Expected: all pass.

- [ ] **Step 5: Commit** `src/neuromorphic/training/value_iteration.py tests/training/test_value_iteration.py`: `EXP-089: three-move value-iteration targets (120 non-child great-grandchildren per state) as target_depth=3; depths 1 and 2 unchanged`.

### Task 2: cells and Gate V

**Files:**
- Create: `experiments/089_three_move_targets/cells.py`, `experiments/089_three_move_targets/gatev.py`, `experiments/089_three_move_targets/outputs/.gitkeep`
- Test: `tests/experiments/test_exp089.py`

**Interfaces:**
- Consumes: EXP-088 `cells` (as `c88`) and through it `c87`, `c86`, `c85`, `c75`; EXP-088 `sets` (`_rstate`), `gatec.sets(seed)` (exclusion, probe, distance).
- Produces (`cells`): `c88`, `c87`, `c75`; `ARM="D3"`, `SRC_ARM`, `JUDGES=("D3-40k", "D40k")`, `START=32000`, `END=40000`, `LEGS=(39751, 40000)`, `RECORD_LEGS=(40000,)`, `SNAP_UPDATE=39751`, `TARGET_DEPTH=3`, `BATCH=50`, `D_BATCH=222` (D's, for Gate V), `R_TARGET_DEPTH=2`, `R_BATCH=222`, `SYNC_EVERY`, `PROBE_EVERY`, `DRAWS`, `SCHEDULE_LABEL`, `max_len_schedule` (from `c88`), `DEPTHS=(9, 11)`, `BUDGET_DEPTH=14`, `BUDGET=31`, `SET_KINDS=("rand", "U", "K")`, `H_SEED=89`, `DEVICE="cpu"`, `SEEDS`, `OUT`, `E88_OUT`, `E87_OUT`, `E86_OUT`, `E85_OUT`, `E82_OUT`, `E75_OUT`, `PREFLIGHT_UPDATES=100`, `PREFLIGHT_MAX_S=7.5`, `PREFLIGHT_SEEDS=(0, 1, 2, 3)`; `arm_root(out)` (`out/"arm_D3"`), `ckpt_dir(seed, out)`, `snap_dir(seed, out)`; `judge_root(judge, out)` (D3-40k own arm; D40k `c88.arm_root(E88_OUT)`), `judge_updates(judge)` (40000 both); names `gatec_name(s)` `exp089_gatec_s{s}.json`, `record_name(u, s)` `exp089_D3_u{u}_s{s}.json`, `search_name(judge, d, s)` `exp089_J4V-{judge}_d{d}_s{s}.json`, `set_cell_name(judge, kind, s)` `exp089_J4V-{judge}_{kind}_s{s}.json`, `gatev_name(s)` `exp089_gatev_s{s}.json`, `GATE_V40_NAME` `exp089_gatev40.json`, `h_search_name(kind, s)` `exp089_H_J4V-D3-40k_{kind}_s{s}.json`, `h_train_name(s)` `exp089_Hb_D3_s{s}.json`, `r_train_name(s)` `exp089_R_D_s{s}.json`, `r_search_name(kind, s)` `exp089_R_J4V-D40k_{kind}_s{s}.json`, `PREFLIGHT_NAME` `exp089_preflight.json`.
- Produces (`gatev`): `replay_leg(rstate, n_updates, batch, max_len, exclude, *, keep=None, walk=vi.random_walk_states) -> tuple[list, list, int]` (the first `keep` states drawn in order, or all when None; the end random state in state.json form; the count of distinct states); `predict(seed, *, start_state=None, u_states=None, d_end=None) -> dict` (per seed record: `seed`, `start_update` 32000, `pred_u40000`, `prefix_ok`, `d_end_ok` (D's batch-222 replay ends at EXP-088's `replay_state_u40000`), `u_hits` (count of U states in D3's stream), `n_d3_states` 400000, `n_distinct_d3`, `n_distinct_d`, `pass`, `git_commit`; inputs default to the tracked EXP-087 `state.json` at 32,000 and EXP-088's sets record); `check40(out, *, write=True) -> dict` (per seed D3's `state.json` has update 40000 and random state equal to `pred_u40000`; writes `GATE_V40_NAME`); `main()` with `--stage pre` (`--seeds`, `--workers` 4, spawn pool, writes `gatev_name(s)`, exits 1 on any failure) and `--stage post` (`check40`, exits 1 on failure).

- [ ] **Step 1: Write the failing tests** in `tests/experiments/test_exp089.py` (module loading as `test_exp088.py`, one instance chain from `aggregate.py` once it exists; until Task 5, from `gatev.py`):
  - `test_constants_are_the_spec_values`, `test_names` (every value above).
  - `test_judges_read_their_own_roots`: D3-40k under `OUT/arm_D3`, D40k under EXP-088's `arm_D`.
  - `test_replay_leg_matches_train_judge_in_a_tiny_world`: `vi.train_judge` from a saved random state for 5 updates at batch 3 with a stub `train_step` that records states; `replay_leg` with that start gives the same states in order and the same end random state as `state.json`.
  - `test_batch_50_stream_is_a_prefix_of_the_batch_222_stream`: from one random state, 8 updates of 5 against 2 updates of 22, max_len 30; the first 40 states equal.
  - `test_gate_v_at_batch_222_does_not_predict_d3`: `replay_leg` at batch 22 for 8 updates gives an end state different from batch 5's (the gate can fail).
  - `test_gate_v_fails_a_planted_u_state`: `predict` with `u_states` holding one state from D3's replayed stream gives `u_hits == 1` and `pass` False.
  - `test_gate_v_fails_when_d_does_not_end_at_exp088s_state`: `d_end` altered gives `d_end_ok` False, `pass` False.
  - `test_check40_fails_on_a_different_random_state_or_update` and `..._passes_on_equal` (parametrized).

- [ ] **Step 2: Run to verify they fail.**
  Run: `PYTHONPATH=src timeout 600 .venv/bin/python -m pytest tests/experiments/test_exp089.py -q -m "not slow"`
  Expected: collection error, `cells.py` not found.

- [ ] **Step 3: Implement `cells.py` and `gatev.py`.** `predict` runs D3's leg (8000 x 50, `max_len_schedule()` at its ceiling, full exclusion from `gatec.sets`) keeping all 400,000 states, then D's leg (8000 x 222) keeping the first 400,000 and counting distinct states, compares the two sequences, checks D's end state against EXP-088's `replay_state_u40000`, and checks U from EXP-088's sets record against D3's states.

- [ ] **Step 4: Run to verify they pass.** Same command. Expected: all pass.

- [ ] **Step 5: Real-data check (read the output, not a test):** on the VPS, `PYTHONPATH=src timeout 600 .venv/bin/python -u experiments/089_three_move_targets/gatev.py --stage pre --seeds 0 --out-dir /root/scratch/exp089_v` (the VPS has every tracked input). Expected: `prefix_ok`, `d_end_ok` True, `u_hits` 0, `pass` True. Record in the ledger.

- [ ] **Step 6: Commit** the three files and the test file: `EXP-089: cells and Gate V (D3's walk stream is a prefix of D's, no never-seen state in it), run before training`.

### Task 3: Gate C, training legs, search cells

**Files:**
- Create: `experiments/089_three_move_targets/gatec.py`, `train.py`, `evaluate.py`
- Test: `tests/experiments/test_exp089.py`

**Interfaces:**
- Consumes: Task 2 `cells`; EXP-088 `gatec` (`tracked_bad`, `CKPT_FILES`, `sets`, `measure`, `_sha`), EXP-086 `train.train_to`, `_snapshot`; EXP-088 `evaluate` (`_common`-equivalent fields, `outcomes`, `true_optimality`, `e75`), EXP-088 `sets.sets_sha`.
- Produces: `gatec.gate_c(seed, e87_out=cells.E87_OUT, out=cells.OUT, *, device, repo) -> dict` (EXP-088's Gate C retargeted to `cells`; `continued_from={"experiment": "EXP-087 arm D", "update": 32000}`), `gatec.passed`, `gatec.pending`; `train.run(seed, device, out=cells.OUT) -> list[dict]` (EXP-088's legs with depth 3 and batch 50, no midpoint; the record carries `target_depth`, `batch`, `n_updates`, `s_per_update`, `gate_l`, `encoder_drift`, `continued_from`), `train.pending(out)`; `evaluate.run_fixed(judge, depth, seed, device, out, *, name=None, root=None)`, `evaluate.run_set(judge, kind, seed, device, out, *, name=None, root=None, limit_states=None)` (`rand` from `E87_OUT`, `U`/`K` from EXP-088's sets record in `E88_OUT`, refusing one whose `pass` is not True; `set_sha256` on every set record), `evaluate.pending(out)` (60 cells: set cells first, then d11, then d9), `main()` with a spawn pool.

- [ ] **Step 1: Write the failing tests** (tiny world as `test_exp088.py`'s fixtures; patch `START`, `LEGS`, `END` small):
  - `test_gate_c_copies_exp087s_d_at_32000_exactly`, `test_gate_c_fails_when_the_copy_differs_from_the_commit`, `test_gate_c_fails_when_the_source_is_not_at_32000`, `test_gate_c_never_writes_exp087`.
  - `test_legs_record_depth_3_batch_50_and_snapshot`: record at END with `target_depth` 3, `batch` 50, `n_updates`; `snap_u39751` (patched) holds all four files; captured `train_to` kwargs `target_depth=3, batch=50`.
  - `test_run_refuses_without_gate_c`.
  - `test_fixed_cell_is_exp088s_j4v_with_this_runs_judge` (captured kwargs; `judge_updates` 40000 from `arm_D3`).
  - `test_u_and_k_cells_read_exp088s_sets_and_record_their_sha` and `test_set_cells_refuse_a_failed_sets_record`.
  - `test_search_pending_is_the_60_cells_long_first_and_skips_finished`.

- [ ] **Step 2: Run to verify they fail.** Same command as Task 2. Expected: import error for `gatec`.

- [ ] **Step 3: Implement** the three modules, reusing EXP-088's functions where the signature allows and copying their shape where it binds EXP-088's `cells`.

- [ ] **Step 4: Run to verify they pass.**

- [ ] **Step 5: Commit**: `EXP-089: Gate C copies EXP-087's D at 32,000; D3 legs to 40,000 at depth 3 and batch 50; 60 search cells`.

### Task 4: Gate R, Gate H and the timing pre-flight

**Files:**
- Create: `experiments/089_three_move_targets/gater.py`, `gateh.py`, `preflight.py`
- Test: `tests/experiments/test_exp089.py`

**Interfaces:**
- Consumes: Tasks 2 and 3; EXP-087 `gater.tensor_mismatches`, `gater.same_cell`.
- Produces: `gater.train_picks()` (`random.Random(H_SEED + 2).sample(SEEDS, 2)`), `gater.search_picks()` (`[("d11", s1), ("U", s2)]` from `random.Random(H_SEED + 3)`), `gater.run_train(device, out, *, e88_out)` (copy EXP-088's `c88.snap_dir(s, e88_out)` to a temp dir, `train_to` to 40000 with `R_TARGET_DEPTH`, `R_BATCH`, compare with EXP-088's tracked `arm_D/.../judge.pt`; record `equal`, `mismatched`), `gater.run_search(device, out, *, e88_out)` (D40k cells with root `c88.arm_root(e88_out)` into `r_search_name`; refuse when EXP-088's source record is missing), `gater.source_name(kind, s)`; `gateh.search_picks()` (`[("d11", s1), ("U", s2)]` from `random.Random(H_SEED)`), `gateh.train_picks()` (`random.Random(H_SEED + 1)`), `gateh.run_a`, `gateh.run_b` (39751 to 40000 at depth 3, batch 50); `preflight.run(device, out, *, updates=cells.PREFLIGHT_UPDATES, seeds=cells.PREFLIGHT_SEEDS, workers=4) -> dict` (each seed's start copied to a temp dir, `train_to` START + updates in a spawn pool, s/update each; record `s_per_update` (seed 0), `others`, `max_s` 7.5, `launch_ok` = seed 0's at or below 7.5; writes `PREFLIGHT_NAME`).

- [ ] **Step 1: Write the failing tests:**
  - `test_picks_are_fixed_and_distinct` (values pinned once from the functions and written into the test).
  - `test_gate_r_train_replays_exp088_at_depth_2_batch_222` (captured kwargs: depth 2, batch 222, `n_updates` 40000, path copied from EXP-088's `snap_u39751`).
  - `test_gate_r_search_runs_d40k_into_its_own_records` and `test_gate_r_search_refuses_a_missing_source`.
  - `test_gate_h_a_replays_one_d11_and_one_u_cell`, `test_gate_h_b_replays_from_39751_at_depth_3_batch_50`.
  - `test_preflight_launch_ok_follows_seed_0_against_7_5` (parametrized 7.4 and 7.6 via a stub timer).
  - `test_preflight_never_touches_the_arm_folder` (tiny world, real `train_to`: after it, the arm's four files hash equal and `state.json` is at START).

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement** the three modules.

- [ ] **Step 4: Run to verify they pass.**

- [ ] **Step 5: Commit**: `EXP-089: Gate R (D40k reuse at depth 2, batch 222), Gate H and the timing pre-flight`.

### Task 5: aggregator

**Files:**
- Create: `experiments/089_three_move_targets/aggregate.py`
- Test: `tests/experiments/test_exp089.py`

**Interfaces:**
- Consumes: everything above; EXP-088 `aggregate` (`claim_verdict`, `guard_trips`, `read_fixed`, `read_set` and `read_train` for D40k from `E88_OUT`, `_diffs`, `_rate`, `_by_distance`), EXP-087/086/085 readers for the reported block, `a80` (`one_sided_p`, `far`, `overall`, `gate_t`), EXP-085's `check_one_checkout`.
- Produces: `verdict(c_ok, r_ok, v_ok, h_ok, t_ok, c1, p1, m1, drop_p1, guard) -> str` with exactly spec section 8's rows in order (C, R, V, H, T voids; PAY COST DEPTH 9; PAY; PAY BY LESS; UNRESOLVED GAIN; LOSE; LOSE BY LESS; UNRESOLVED LOSS; COST DEPTH 9; DO NOT MOVE); `run_all(out, e88_out, e87_out, e86_out, e85_out, e82_root) -> dict` (`verdict`, `lines`, `claims`, `reported`); `main()`.
- Gate V: every `gatev_name(s)` `pass`, and `gatev.check40(out, write=False)`. Record checks: D3 training records `n_updates` 40000, `target_depth` 3, `batch` 50; set cells `budget` 31 and `set_sha256` equal to EXP-088's (U, K) or EXP-087's (rand) set; device cpu; one `git_commit` across EXP-089's records.
- Lines: one per gate, Claims 1 to 3 (D3-40k minus D40k at d11, rand, U), the guard, `VERDICT: <v>  (D3-40k on never-seen cubes <rate>)`. Reported per spec section 9, including K minus U for D3-40k beside D40k's, distinct states from the Gate V records, and margins at 7 to 11 against EXP-088's `exp088_D_u40000`.

- [ ] **Step 1: Write the failing tests** (fake records written by a helper, as `test_exp088.py` does):
  - `test_verdict_has_every_row_of_spec_section_8` (each label exact, including `THREE-MOVE TARGETS LOSE AT DEPTH 11, BY LESS THAN 0.03` and `UNRESOLVED (LOSS BELOW RESOLUTION)`).
  - `test_a_significant_small_loss_is_lose_not_do_not_move` (mean -0.02, drop p < 0.025).
  - `test_claim_1_reads_d40k_from_exp088` (reversed case: D3 worse gives LOSE).
  - `test_claims_2_and_3_never_change_the_verdict`.
  - `test_a_failed_gate_v_voids` (pre record `pass` False; separately a 40,000 mismatch), `test_a_gate_r_mismatch_voids`, `test_a_gate_h_mismatch_voids`, `test_untrained_d3_is_unresolved`, `test_a_failed_gate_c_is_void`.
  - `test_a_record_with_the_wrong_depth_batch_budget_or_sha_is_refused` (parametrized).
  - `test_every_exp089_record_must_come_from_one_checkout`.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement `aggregate.py`.**

- [ ] **Step 4: Run to verify they pass.**

- [ ] **Step 5: Commit**: `EXP-089: aggregator with section 8's verdicts, including the two loss rows`.

### Task 6: laptop chain, status, launch, watcher; test count

**Files:**
- Create: `experiments/089_three_move_targets/chain089.ps1`, `status089.ps1`, `launch089.ps1`, `watch089.sh`
- Modify: `CLAUDE.md` (test count line)
- Test: `tests/experiments/test_exp089.py`

**Interfaces:**
- Chain stages, in order: `check`, `gatec`, `gater` (train part), `gatev` (`--stage pre`, 4 workers), `preflight`, `gaters` (Gate R search), `train` (4 workers), `gatev40` (`--stage post`), `search` (12 workers), `gateha`, `gatehb`, `aggregate`. Log `C:\Users\mlgbr\chain089.log`, verdict `C:\Users\mlgbr\verdict089.txt`. Deliberate STOPs: `neuromorphic` resolved outside `src`; inputs missing (EXP-087's `arm_D/judge_X_s{s}/` four files and `exp087_randset_s{s}.json`; EXP-088's `arm_D/judge_X_s{s}/snap_u39751/state.json`, `judge.pt`, `exp088_sets_s{s}.json`, `exp088_J4V-D40k_d11_s0.json`); torch differs from EXP-088's records; tests failed; `STOP: Gate C failed`; `STOP: Gate R (train) failed`; `STOP: Gate V failed before training`; `STOP: pre-flight above 7.5 s per update, ask Michael`; `STOP: Gate V failed at 40,000`.
- Check stage runs `tests/experiments/test_exp089.py tests/training/test_value_iteration.py`.
- Watcher: EXP-088's `watch088.sh` with `WATCH089_*` variables; `status089.ps1` (training records `exp089_D3_u40000_s*`, search records `exp089_J4V-*`, gate records `exp089_[HR]_*` and `exp089_Hb_*`); `launch089.ps1`.

- [ ] **Step 1: Write the failing tests** (EXP-088's chain and watcher tests, retargeted): `test_chain_has_every_stage_in_spec_order`, `test_chain_runs_on_the_laptop_cpu_with_4_4_and_12_workers`, `test_check_requires_exp088s_torch_version_and_inputs`, `test_every_deliberate_stop_reads_as_one_to_the_watcher` (including the pre-flight STOP), `test_drivers_have_no_em_dashes_or_backticks_in_strings`, `test_watcher_relaunches_a_crashed_chain_and_stops_after_three`, `test_watcher_never_relaunches_on_an_unreachable_laptop`, `test_watcher_relaunches_after_a_reboot_without_counting_a_crash`, `test_watcher_exits_on_a_verdict`, `test_watcher_polls_the_laptop_exp089_checkout`. Watcher and bash tests carry EXP-088's skip-on-Windows marker.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement** the four scripts.

- [ ] **Step 4: Run the new file and `test_value_iteration.py`** (`timeout 600` each), then `--collect-only -q` for the count; update the CLAUDE.md count line (new entry bold, the previous moved to the history list).

- [ ] **Step 5: Commit**: `EXP-089: laptop chain with its stops, status, launch and VPS watcher; <N> tests`.

### After the build (controller, not a task)

- Whole-branch review by a fresh reviewer; one fix pass. Then ask Michael before merging and launching; on his OK, merge `--no-ff` and push.
- Launch: on the laptop, move aside only EXP-088's files now tracked (`outputs/*.json`, `arm_D/*/judge.pt`, `arm_D/*/state.json`, `arm_D36k/*`) to `C:\Users\mlgbr\exp088_pre_pull`, pull, compare (0 differing required), never touching `jt.pt`, `opt.pt` or `snap_u39751/`; then `launch089.ps1`. Install `exp089-watch.service`/`.timer` with the `notify-failure` OnFailure line. Name the watcher in chat.
- Vault: EXP-089 row in the experiment log, progress tracker, week-37 note.
