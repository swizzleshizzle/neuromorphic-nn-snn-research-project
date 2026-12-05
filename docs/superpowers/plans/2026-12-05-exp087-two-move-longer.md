# EXP-087 Implementation Plan: two-move training continued, and random cubes

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue EXP-086's arm D from 24,000 to 32,000 updates and search with it at depths 9 and 11 against D24k (reused), then measure D32k, D24k and EXP-085's O on uniformly random cubes at a fixed 31-move budget.

**Architecture:** A new `experiments/087_two_move_longer/` that loads EXP-086's modules (`train.train_to`, `evaluate`, `gater.same`/`tensor_mismatches`, `aggregate` helpers) the way EXP-086 loaded EXP-085's. A new `randset.py` draws the uniform sets once (the only stage that builds the unbounded BFS table) and writes them as records that search workers read. No change under `src/`.

**Tech Stack:** Python 3.13 (laptop) / 3.10 (VPS), torch 2.13.0+cpu, pytest, PowerShell chain, bash watcher with a systemd timer.

**Spec:** `docs/superpowers/specs/2026-12-05-exp087-two-move-longer-random-cubes-design.md`

## Global Constraints

- Arm D32k: two-move targets (`target_depth` 2), batch 222, O's walk schedule, sync_every 100, probe_every 250, draws 1; START 24000, END 32000; legs 28000 (record), 31751 (snapshot), 32000 (record).
- Random sets: 200 states per seed, uniform over all states except solved, RNG `random.Random(87_000_000 + seed)`, budget 31 moves (`2*14 + 3`).
- Random judges: D32k (EXP-087), D24k (EXP-086 arm D), O24k (EXP-085 arm O). Fixed-depth judge: D32k at depths 9 and 11.
- Search cell: J4V, mode C, k 4, goal check at 4, no-revisit, n 200.
- Gate S tolerance 0.03 per band; bands "<=9", "10", "11", "12", ">=13".
- Claims: one-sided exact sign-flip, 4096 flips; Claims 1 to 3 bar mean 0.03 and p < 0.025; guard trips at mean <= -0.05 with drop p < 0.025. Gate T bar 0.13564.
- Device `cpu` on every record; 4 training and 12 search workers; spawn; torch must equal EXP-086's `torch_version`.
- One `git_commit` across every EXP-087 record.
- No em-dashes in repo files; plain commit messages with no Co-Authored-By trailer; stage explicit paths.
- Every Bash call passes an explicit timeout (default is 120 s, ceiling 600 s); worktree runs prefix `PYTHONPATH=src`.

**Rulings carried from the spec into this plan:**
- Ruling: the spec's "step-budget option" on `evaluate_lookahead` is realised by calling it with `depth=14` (limit `2*14+3` = 31), so `src/` is untouched and every existing cell is byte-identical by construction. The returned `optimality` uses that depth and is replaced on random records by `sum(true distance) / sum(steps)` over solved states. Cost if wrong: one field mislabelled, caught by the test in Task 3.
- Ruling: Gate H (b) always runs (EXP-086's pre-flight already found D's training deterministic on this laptop); the pre-flight here checks the sampler instead. Cost if wrong: a nondeterministic replay voids rather than being reported unavailable.

## Review Focus

- A random state whose search never reaches solved within 31 moves: its `per_state_steps` entry is `None`, never 31. (Task 3 test `test_outcomes_marks_unsolved_as_none`.)
- A sampler that reads the BFS dict in insertion order: still deterministic across processes, because it sorts the states first. (Task 1 test `test_draw_is_identical_in_a_fresh_process`.)
- A random cell run for a judge that has not reached its required update (D32k before training ends): refused, not evaluated on the 24,000 checkpoint. (Task 3 test `test_random_cell_refuses_an_unfinished_judge`.)
- Gate R (search) comparing an EXP-087 record against EXP-086's: the arm label and the new `set`/`budget` fields must not make an honest match fail, and a different `solved` must. (Task 4 test `test_same_cell_ignores_labels_but_not_results`.)
- The laptop pull: the launch step moves aside only the EXP-086 files that are now tracked, never `jt.pt`, `opt.pt` or `snap_u23751/`, which EXP-087 needs. (Task 6, launch steps.)

---

### Task 1: cells and the random set (Gate S)

**Files:**
- Create: `experiments/087_two_move_longer/cells.py`, `experiments/087_two_move_longer/randset.py`, `experiments/087_two_move_longer/outputs/.gitkeep`
- Test: `tests/experiments/test_exp087.py`

**Interfaces:**
- Produces (`cells`): `START=24000`, `END=32000`, `LEGS=(28000, 31751, 32000)`, `RECORD_LEGS=(28000, 32000)`, `SNAP_UPDATE=31751`, `ARM="D"`, `JUDGES=("D32k","D24k","O24k")`, `DEPTHS=(9, 11)`, `BUDGET_DEPTH=14`, `BUDGET=31`, `N_RANDOM=200`, `RANDOM_BASE=87_000_000`, `GATE_S_TOL=0.03`, `BANDS=("<=9","10","11","12",">=13")`, `CUBE_COUNTS` (distance to count, the 15 BFS counts), `H_SEED=87`, `DEVICE="cpu"`, `SEEDS`, `OUT`, `E86_OUT`, `E85_OUT`, `E82_OUT`, `c86` (EXP-086 cells module); `TARGET_DEPTH`, `BATCH`, `SYNC_EVERY`, `PROBE_EVERY`, `DRAWS`, `SRC_ARM`, `SCHEDULE_LABEL`, `max_len_schedule()` taken from `c86`; `arm_root(out)`, `ckpt_dir(seed, out)`, `snap_dir(seed, out)`, `judge_root(judge, out)` (D32k: EXP-087 arm root; D24k: `c86.arm_root(E86_OUT)`; O24k: `c86.c85.arm_root("O", E85_OUT)`), `judge_updates(judge)` (32000 or 24000); names `gatec_name(s)` `exp087_gatec_s{s}.json`, `record_name(u, s)` `exp087_D_u{u}_s{s}.json`, `search_name(judge, depth, s)` `exp087_J4V-{judge}_d{depth}_s{s}.json`, `random_name(judge, s)` `exp087_J4V-{judge}_rand_s{s}.json`, `set_name(s)` `exp087_randset_s{s}.json`, `GATE_S_NAME` `exp087_gate_s.json`, `h_search_name(kind, s)` `exp087_H_J4V-D32k_{kind}_s{s}.json` (kind `d11` or `rand`), `h_train_name(s)` `exp087_Hb_D_s{s}.json`, `r_train_name(s)` `exp087_R_D_s{s}.json`, `r_search_name(depth, s)` `exp087_R_J4V-D24k_d{depth}_s{s}.json`, `PREFLIGHT_NAME` `exp087_preflight.json`.
- Produces (`randset`): `all_states(table) -> list[tuple]` (sorted, solved excluded); `draw(seed, states) -> list[tuple]` (`random.Random(RANDOM_BASE + seed).sample(states, N_RANDOM)`); `band(d) -> str`; `cube_shares() -> dict[str, float]` from `CUBE_COUNTS` over states except solved; `write_sets(out, seeds, table=None) -> list[dict]` (builds `ExactBFSDistance(max_depth=None)` only if `table` is None; record per seed: `seed`, `states` (lists), `distances`, `sha256` of the JSON-encoded states, `rng` formula string, `git_commit`); `gate_s(records) -> dict` with `pass`, `shares`, `cube`, `worst` (largest absolute share gap), `repeats` (seeds with a repeated state), `solved_present` (seeds holding solved); `main()` writes the sets and `GATE_S_NAME` and exits 1 when Gate S fails.

- [ ] **Step 1: Write the failing tests** in `tests/experiments/test_exp087.py`, each with a docstring naming the defect it catches:
  - `test_constants_are_the_spec_values`: every Global Constraints value above, plus `cells.BUDGET == 2 * cells.BUDGET_DEPTH + 3` and `sum(cells.CUBE_COUNTS.values()) == 3_674_160`.
  - `test_cube_counts_match_the_bfs_table` (`@pytest.mark.slow`): `Counter(ExactBFSDistance(max_depth=None)._table.values()) == cells.CUBE_COUNTS`.
  - `test_cube_shares_are_the_spec_mix`: `round(shares[b], 3)` equals `{"<=9": 0.141, "10": 0.253, "11": 0.368, "12": 0.213, ">=13": 0.025}`.
  - `test_draw_has_no_repeats_and_never_solved` and `test_draws_differ_across_seeds`, on a small fake state list (5,000 tuples) passed to `draw`.
  - `test_draw_is_identical_in_a_fresh_process`: a subprocess draws seed 3 from the same fake list built inside it and prints the sha; equal to the in-process sha.
  - `test_draw_sorts_states_so_dict_order_cannot_matter`: `all_states` of a dict and of the same dict built in reverse order give equal lists.
  - `test_gate_s_passes_a_uniform_draw`: records built by sampling distances in proportion to `CUBE_COUNTS` (12 x 200 with a fixed RNG) pass.
  - `test_gate_s_fails_an_even_distance_sampler` (the spec's mutation): records whose distances are all even fail with `worst > 0.03`.
  - `test_gate_s_fails_a_repeat_or_the_solved_state`.
  - `test_both_parity_classes_appear_in_a_real_draw`: draw seed 0 from the real depth-6-bounded table's states (`ExactBFSDistance(max_depth=6)`) and assert both odd and even distances are present (a fixed-length walk sampler would give one parity).

- [ ] **Step 2: Run them to verify they fail**
  Run: `PYTHONPATH=src timeout 300 .venv/bin/python -m pytest tests/experiments/test_exp087.py -q -m "not slow"`
  Expected: collection error, `cells.py` not found.

- [ ] **Step 3: Implement `cells.py` and `randset.py`** as the Interfaces block says. `cells` loads EXP-086's cells as `c86` with `_load` (EXP-086's pattern) and re-exports its training constants. `CUBE_COUNTS = {0: 1, 1: 6, 2: 27, 3: 120, 4: 534, 5: 2256, 6: 8969, 7: 33058, 8: 114149, 9: 360508, 10: 930588, 11: 1350852, 12: 782536, 13: 90280, 14: 276}` (measured 2026-12-05, pinned by the slow test).

- [ ] **Step 4: Run the tests to verify they pass**
  Run: `PYTHONPATH=src timeout 300 .venv/bin/python -m pytest tests/experiments/test_exp087.py -q -m "not slow"` then the slow one alone with `-m slow -k cube_counts` and `timeout 300`.
  Expected: all pass.

- [ ] **Step 5: Commit** `experiments/087_two_move_longer/{cells.py,randset.py,outputs/.gitkeep}` and the test file: `EXP-087: cells and the uniform random set with Gate S`.

### Task 2: Gate C and training legs to 32,000

**Files:**
- Create: `experiments/087_two_move_longer/gatec.py`, `experiments/087_two_move_longer/train.py`
- Test: `tests/experiments/test_exp087.py`

**Interfaces:**
- Consumes: Task 1 `cells`; EXP-086 `train.train_to(ck, seed, device, n_updates, *, target_depth, batch, exclude, probe, ...)`, `gatec.sets(seed)`, `gatec.measure`, `gatec.CKPT_FILES`.
- Produces: `gatec.gate_c(seed, e86_out=cells.E86_OUT, out=cells.OUT, *, device) -> dict` (copies EXP-086's `arm_D/judge_X_s{seed}/` four files into EXP-087's `ckpt_dir`; record fields `seed`, `pass`, `bad`, `source_sha256`, `continued_from={"experiment": "EXP-086 arm D", "update": 24000}`, `device`, `git_commit`; raises `SystemExit("GATE C FAILED ...")` on a failure; a started arm (update > 24000) is never re-copied and must already have a passing record); `gatec.passed(seed, out)`, `gatec.pending(seeds, out)`, `gatec.sets`, `gatec.measure`; `train.run(seed, device, out=cells.OUT) -> list[dict]` and `train.pending(out)`; records carry EXP-086's training field set with `n_updates`, `continued_from` from the Gate C record.

- [ ] **Step 1: Write the failing tests** (build a tiny world as `test_exp086.py`'s `world`/`tworld` fixtures do, with an EXP-086-shaped `arm_D` at update `START`; patch `cells.START`, `cells.LEGS`, `cells.END` small):
  - `test_gate_c_copies_exp086s_final_d_exactly`: all four files hash equal to the source, `state.json` update equals `cells.START`, record `pass` True.
  - `test_gate_c_fails_when_the_source_is_not_at_24000` and `test_gate_c_fails_when_a_source_file_is_missing` (parametrize over the four names).
  - `test_gate_c_never_writes_exp086` (`_tree` of the source unchanged).
  - `test_gate_c_keeps_a_started_arm`.
  - `test_legs_record_and_snapshot` (records at the two record legs, snapshot folder at `SNAP_UPDATE`, `n_updates` and `target_depth` 2 and `batch` 222 on the records).
  - `test_run_continues_from_the_checkpoint_not_from_x16k`: monkeypatch `train_to` to capture its `ck` and first leg end; the first call resumes the copied checkpoint at `START`.
  - `test_run_refuses_without_gate_c`.

- [ ] **Step 2: Run to verify they fail.** Same command as Task 1. Expected: import error for `gatec`.

- [ ] **Step 3: Implement** `gatec.py` (hash the four source files, copy with `g81._copy_atomic`, `state.json` last; re-hash the copies) and `train.py` (EXP-086's `run` loop over `cells.LEGS`, calling EXP-086's `train_to` with `cells.TARGET_DEPTH` and `cells.BATCH`; `main()` with a spawn pool of `--workers`).

- [ ] **Step 4: Run to verify they pass.** Expected: all pass.

- [ ] **Step 5: Commit** `gatec.py`, `train.py`, tests: `EXP-087: Gate C copies EXP-086's final D; training legs to 32,000`.

### Task 3: search cells, fixed depth and random

**Files:**
- Create: `experiments/087_two_move_longer/evaluate.py`
- Test: `tests/experiments/test_exp087.py`

**Interfaces:**
- Consumes: Task 1 `cells`, `randset` records; EXP-086 `evaluate` module's `e75`, `cells.c86.c75`, `g81`; `evaluate_lookahead`.
- Produces: `run_fixed(judge, depth, seed, device, out=cells.OUT, *, name=None, root=None) -> dict` (EXP-086's record field set plus `set="fixed"`, `budget=2*depth+3`; `judge` one of `JUDGES`, normally D32k); `run_random(judge, seed, device, out=cells.OUT, *, name=None, limit_states=None) -> dict`; `outcomes(states, trace) -> list[int | None]`; `pending(out) -> list[tuple]` of `("fixed", "D32k", depth, seed)` and `("rand", judge, None, seed)`, ordered: random cells and depth 11 first, depth 9 last; `main()` with a spawn pool.
- Random record: `{**res, "set": "random", "budget": 31, "depth": None, "optimality": <true-distance optimality>, "per_state_steps": [...], "distances": [...], "set_sha256": ..., "seed", "judge_seed", "arm": f"J4V-{judge}", "judge", "k": 4, "k_goal": 4, "mode": "C", "no_revisit": True, "fired4", "judge_updates", "device", "device_name", "torch_version", "limit_states", "wall_s", "git_commit"}`. Agent, head and stream seed: `e75.load_cell(9, seed)`'s agent, head and train seed (the same ones EXP-075's depth-11 cell uses). Call `evaluate_lookahead(..., depth=cells.BUDGET_DEPTH, ..., trace=trace)`; raise if `sum(x is not None for x in per_state_steps) != res["solved"]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_fixed_cell_is_exp086s_j4v`: monkeypatch `evaluate_lookahead` to capture kwargs; mode C, k 4, k_goal 4, no_revisit, depth as given; record has EXP-086's fields plus `set`, `budget`.
  - `test_random_cell_uses_the_31_move_budget_and_the_seeds_set`: captured `depth == 14`, states equal the set record's.
  - `test_outcomes_marks_unsolved_as_none`: hand-built two-state trace (one solving, one not) gives `[k, None]`.
  - `test_random_optimality_uses_true_distances`: for solved steps `[4, None, 6]` and distances `[2, 9, 3]`, optimality is `(2 + 3) / (4 + 6)`.
  - `test_random_cell_refuses_an_unfinished_judge`: D32k root at update 28000 raises (`load_judge(..., required_updates=32000)` refuses).
  - `test_random_cell_judges_read_their_own_roots`: D24k reads `E86_OUT`, O24k reads EXP-085's arm O root, each with `required_updates` 24000.
  - `test_trace_does_not_change_the_result`: on a 3-state real cell with a tiny real judge (build as `test_exp086.py` does), aggregates with and without `trace` are equal.
  - `test_search_pending_orders_long_cells_first_and_skips_finished`.
  - `test_search_workers_run_each_cell_in_a_spawned_process` (EXP-086's pattern).

- [ ] **Step 2: Run to verify they fail.** Expected: import error for `evaluate`.

- [ ] **Step 3: Implement `evaluate.py`.** `outcomes` replays each trace's actions from its state with `apply_move` and returns the step count when the replay reaches `SOLVED`, else `None`.

- [ ] **Step 4: Run to verify they pass.**

- [ ] **Step 5: Commit** `evaluate.py`, tests: `EXP-087: fixed-depth and random-cube search cells`.

### Task 4: Gate R, Gate H and the pre-flight

**Files:**
- Create: `experiments/087_two_move_longer/gater.py`, `gateh.py`, `preflight.py`
- Test: `tests/experiments/test_exp087.py`

**Interfaces:**
- Consumes: Tasks 1 to 3; EXP-086 `gater.tensor_mismatches`, `train.train_to`; EXP-086's laptop snapshot `c86.snap_dir(seed, E86_OUT)` (`snap_u23751`).
- Produces: `gater.train_picks()` (`random.Random(H_SEED + 2).sample(SEEDS, 2)`), `gater.search_picks()` (`random.Random(H_SEED + 3).sample(SEEDS, 2)` zipped with `DEPTHS`), `gater.same_cell(a, b) -> bool` (equal on every field except `wall_s`, `git_commit`, `arm`, `judge`, `set`, `budget`), `gater.run_train(device, out, *, e86_out)` (replay D from EXP-086's `snap_u23751` to 24000 at depth 2, batch 222; record `equal`, `mismatched`), `gater.run_search(device, out, *, e86_out)` (D24k fixed cells into `r_search_name`); `gateh.search_picks()` (`[("d11", s1), ("rand", s2)]` from `random.Random(H_SEED)`), `gateh.train_picks()` (`random.Random(H_SEED + 1)`), `gateh.run_a(device, out)`, `gateh.run_b(device, out)` (replay from `snap_u31751` to 32000); `preflight.run(device, out)` writes `PREFLIGHT_NAME` with `s_per_state` (20 random states, D24k, seed 0), `sampler_deterministic` (seed 0's set sha re-drawn in a fresh subprocess equals the record's) and `launch_ok = sampler_deterministic`.

- [ ] **Step 1: Write the failing tests:**
  - `test_picks_are_fixed_and_distinct` (Gate R and Gate H picks; pinned values computed once and written into the test).
  - `test_same_cell_ignores_labels_but_not_results`: differing `arm`/`judge`/`set`/`budget`/`wall_s` compare equal; a differing `solved` does not.
  - `test_gate_r_train_replays_d_with_depth_2_batch_222_from_exp086s_snapshot` (monkeypatched `train_to` captures kwargs and the copied path).
  - `test_gate_r_train_compares_tensor_by_tensor` (parametrized equal and unequal).
  - `test_gate_r_search_replays_d24k_into_its_own_records`.
  - `test_gate_h_a_replays_one_d11_and_one_random_cell`.
  - `test_gate_h_b_replays_from_31751_to_32000`.
  - `test_preflight_flags_a_nondeterministic_sampler`: monkeypatch the subprocess sha to differ; `launch_ok` False.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement** the three modules.

- [ ] **Step 4: Run to verify they pass.**

- [ ] **Step 5: Commit**: `EXP-087: Gate R (D24k reuse), Gate H and the sampler pre-flight`.

### Task 5: aggregator

**Files:**
- Create: `experiments/087_two_move_longer/aggregate.py`
- Test: `tests/experiments/test_exp087.py`

**Interfaces:**
- Consumes: everything above; EXP-086's `aggregate` (`read_search`, `read_train`), EXP-085's (`claim1_verdict`, `guard_trips`, `_read`, `_expect`, `check_one_checkout`), `a80` (`one_sided_p`, `far`, `overall`, `gate_t`).
- Produces: `verdict(c_ok, r_ok, s_ok, h_ok, t_ok, c1, p1, m1, guard) -> str` with exactly the spec section 7 rows and labels; `run_all(out, e86_out, e85_out, e82_root) -> dict` with `verdict`, `lines`, `reported`; `main()` prints the lines, the verdict, the claim 2 and 3 lines and the reported block.

- [ ] **Step 1: Write the failing tests** (fake records written by a helper, as `test_exp086.py` does):
  - `test_verdict_has_a_line_for_every_row_of_spec_section_7` (each label string exact, including `VOID (REFERENCE NOT REPRODUCED)` and `VOID (RANDOM SET NOT UNIFORM)`).
  - `test_claim_1_is_d32k_minus_d24k_at_depth_11` and its reversed case.
  - `test_a_gain_of_003_that_does_not_resolve_is_unresolved`.
  - `test_the_guard_alone_gives_its_own_row`.
  - `test_claims_2_and_3_print_but_never_change_the_verdict`: a confirmed Claim 2 with an unconfirmed Claim 1 still gives `TWO-MOVE GAIN SATURATES BY 24,000`.
  - `test_claim_3_is_d24k_minus_o24k_on_random_cubes`.
  - `test_a_failed_gate_s_voids_the_whole_run`, `test_a_gate_r_mismatch_voids`, `test_a_gate_h_mismatch_voids`, `test_untrained_d32k_is_unresolved`, `test_a_failed_gate_c_is_void`.
  - `test_a_random_record_with_the_wrong_budget_or_set_is_refused`.
  - `test_every_exp087_record_must_come_from_one_checkout`.
  - `test_reported_block_has_random_rates_by_distance_band`.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement `aggregate.py`.** Gate S is recomputed from the set records with `randset.gate_s`, not read from `GATE_S_NAME` alone.

- [ ] **Step 4: Run to verify they pass.**

- [ ] **Step 5: Commit**: `EXP-087: aggregator with section 7's rows and the random-cube claims`.

### Task 6: laptop chain, status, launch, watcher; test count

**Files:**
- Create: `experiments/087_two_move_longer/chain087.ps1`, `status087.ps1`, `launch087.ps1`, `watch087.sh`
- Modify: `CLAUDE.md` (test count line)
- Test: `tests/experiments/test_exp087.py`

**Interfaces:**
- Chain stages, in order: `check`, `gatec`, `gater`, `randset`, `preflight`, `train`, `search`, `gateha` (Gate H (a) then `gaters`, Gate R search), `gatehb`, `aggregate`. Log `C:\Users\mlgbr\chain087.log`, verdict `C:\Users\mlgbr\verdict087.txt`. Deliberate STOPs: torch differs from EXP-086's (`check`), EXP-086 inputs missing (`check`: for every seed `arm_D/judge_X_s{s}/` with all four files and `snap_u23751/state.json`, and EXP-085 arm O `judge.pt`), `STOP: Gate C failed`, `STOP: Gate R (train) failed`, `STOP: Gate S failed`, `STOP: sampler not deterministic`. Search 12 workers, training 4.
- Watcher: EXP-086's `watch086.sh` with `WATCH087_*` variables, `status087.ps1`, `launch087.ps1`.

- [ ] **Step 1: Write the failing tests** (EXP-086's chain and watcher tests, retargeted): `test_chain_has_every_stage_in_spec_order`, `test_chain_runs_on_the_laptop_cpu_with_4_and_12_workers`, `test_check_requires_exp086s_torch_version`, `test_every_deliberate_stop_reads_as_one_to_the_watcher` (each STOP string above), `test_drivers_have_no_em_dashes_or_backticks_in_strings`, `test_watcher_relaunches_a_crashed_chain_and_stops_after_three`, `test_watcher_never_relaunches_on_an_unreachable_laptop`, `test_watcher_relaunches_after_a_reboot_without_counting_a_crash`, `test_watcher_exits_on_a_verdict`, `test_watcher_polls_the_laptop_exp087_checkout`.

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement** the four scripts.

- [ ] **Step 4: Run the whole new file and EXP-086's** (`timeout 600`), then `--collect-only -q` for the count; update the CLAUDE.md count line (new entry bold, previous moved to the history list).

- [ ] **Step 5: Commit**: `EXP-087: laptop chain with its stops, status, launch and VPS watcher; <N> tests`.

### After the build (controller, not a task)

- Whole-branch review by a fresh reviewer; one fix pass; merge `--no-ff`.
- Launch: on the laptop, move aside only the EXP-086 files now tracked (`outputs/*.json`, `arm_D/*/judge.pt`, `arm_D/*/state.json`) to `C:\Users\mlgbr\exp086_pre_pull`, pull, compare (0 differing required), then `launch087.ps1`. Install `exp087-watch.service`/`.timer` with the `notify-failure` OnFailure line.
