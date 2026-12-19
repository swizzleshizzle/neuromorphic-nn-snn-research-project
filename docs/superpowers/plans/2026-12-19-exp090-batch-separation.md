# EXP-090 Implementation Plan: batch separation (two-move targets on EXP-089's batches)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue EXP-087's arm D from its update-32,000 checkpoint to 40,000 with two-move targets at batch 50 (arm D2s, the same batches as EXP-089's D3), and split EXP-089's depth-9 gap into a batch piece (D40k minus D2s-40k) and a target piece (D2s-40k minus D3-40k).

**Architecture:** No change under `src/`. A new `experiments/090_batch_separation/` copies EXP-089's driver shapes (cells, gatev, gatec, train, evaluate, gater, gateh, preflight, aggregate, chain) with the arm, references, cells and verdict changed; it loads EXP-089's and EXP-088's `cells` for their names and roots. Both references (D3-40k, D40k) are reused under Gate R.

**Tech Stack:** Python 3.13 (laptop) / 3.10 (VPS), torch 2.13.0+cpu, pytest, PowerShell chain, bash watcher with a systemd timer.

**Spec:** `docs/superpowers/specs/2026-12-19-exp090-batch-separation-design.md` (approved 2026-12-19).

## Global Constraints

- Arm D2s: EXP-087's arm D settings (sync_every 100, probe_every 250, draws 1, O's schedule at its 30-move ceiling, exclusion plus probe, readout `wide`, hidden 512) except batch **50**; `target_depth` **2**; START 32000, END 40000; LEGS (39751, 40000), SNAP_UPDATE 39751.
- Judges: `D2s-40k` (this run, `outputs/arm_D2s/`), `D3-40k` (EXP-089 `outputs/arm_D3/`), `D40k` (EXP-088 `outputs/arm_D/`). References are never re-searched except by Gate R.
- Search cell: J4V, mode C, k 4, goal check at 4, no-revisit, n 200. 36 cells: D2s-40k on d9, d11 and rand (EXP-087's random sets, budget 31). No U or K.
- Claims on depth 9, exact sign-flip over 4096 flips: S = D40k minus D2s-40k (one-sided p < 0.0125), T = D2s-40k minus D3-40k and T reversed (each one-sided p < 0.00625); a piece CARRIES when also mean >= 0.015. Gate T bar 0.13564.
- Verdict rows in this order: VOID labels (C, R, V as `VOID (NOT D3'S BATCHES)`, H as `VOID (NOT REPRODUCIBLE)`), `UNRESOLVED (ARM UNTRAINED)`, `THREE-MOVE TARGETS HELP AT MATCHED STATES`, `THE SMALLER BATCH, NOT THE TARGET`, `THE THREE-MOVE TARGET, NOT THE SMALLER BATCH`, `BOTH THE TARGET AND THE SMALLER BATCH`, `UNRESOLVED (THE GAP SPLITS BELOW RESOLUTION)`.
- Pre-flight: seed 0 plus seeds 1 to 3, 100 updates each from temp copies; STOP above **2.5** s/update.
- `H_SEED = 90`. Device `cpu`; training 4 workers, search 12, Gate V 4; spawn. One `git_commit` across every EXP-090 record.
- No em-dashes in repo files; plain commit messages, no Co-Authored-By trailer; stage explicit paths; explicit Bash timeouts.

**Rulings carried into this plan:**
- Ruling: Gate V's reference is D3's tracked `state.json` random state at 40,000 (EXP-089, `d850eeb`), not a re-replay of D's leg: EXP-089's Gate V already tied D3's stream to D's, and equality with D3's end state is exactly "D3's batches". Cost if wrong: none; the replay itself is re-run.
- Ruling: Gate R (search) uses depth-9 cells (one D3-40k, one D40k), since depth 9 decides; EXP-089 re-ran d11 and U. Cost if wrong: one cell type less re-checked.
- Ruling: modules are copied from EXP-089 rather than imported, because EXP-089's modules bind their own `cells` at import. Cost if wrong: duplicated code.

## Review Focus

- Gate V passing for the wrong reason: a replay at batch 222 must not equal D3's end. (Task 1 `test_gate_v_fails_at_batch_222`.)
- Gate R train silently replaying at depth 2: captured kwargs must be depth 3, batch 50 from EXP-089's snapshot. (Task 3.)
- D2s training at the wrong depth or batch: captured `train_to` kwargs 2 and 50. (Task 2.)
- Verdict precedence: T reversed outranks S; each row exact. (Task 4.)
- A reference read from the wrong experiment: D3-40k from EXP-089, D40k from EXP-088. (Task 1 roots test, Task 4 record checks.)

---

### Task 1: cells and Gate V

**Files:** Create `experiments/090_batch_separation/{cells,gatev}.py`, `outputs/.gitkeep`; Test `tests/experiments/test_exp090.py`.

**Produces:** `cells` constants above plus `c89`, `c88`, `E89_OUT`, `judge_root(judge, out)`, names `exp090_*` as EXP-089's with `D2s`; `gatev.replay_leg` (EXP-089's), `gatev.predict(seed, *, start_state=None, d3_end=None, exclude=None) -> dict` (`pred_u40000`, `d3_end_ok`, `n_d2s_states` 400000, `n_distinct`, `pass`), `gatev.check40(out, *, write=True)`.

- [ ] Tests: constants, names, roots, replay matches train_judge (kept from EXP-089), predict passes in a consistent world, fails with a wrong `d3_end`, fails at batch 222, check40 pass and fail cases.
- [ ] Run, see them fail; implement; run, see them pass. Real-data check on the VPS: `gatev.py --stage pre --seeds 0` passes.
- [ ] Commit.

### Task 2: Gate C, training, search cells

**Files:** `gatec.py`, `train.py`, `evaluate.py`. Tests: Gate C copies EXP-087's D at 32,000 and refuses drift; legs record depth 2, batch 50 and snapshot; run refuses without Gate C; fixed cell is J4V with D2s's judge; rand cell uses EXP-087's set and budget 31; pending is 36 cells, rand first; spawn workers.

- [ ] Fail, implement, pass, commit.

### Task 3: Gate R, Gate H, pre-flight

**Files:** `gater.py` (train: 2 D3 seeds from EXP-089's `snap_u39751`, depth 3, batch 50, tensor-equal to EXP-089's tracked `judge.pt`; search: `[("D3-40k", s1), ("D40k", s2)]` depth-9 cells), `gateh.py` (a: one D2s-40k d9 cell; b: 2 seeds at depth 2, batch 50), `preflight.py` (2.5 s). Tests as EXP-089's, retargeted, picks pinned.

- [ ] Fail, implement, pass, commit.

### Task 4: aggregator

**Files:** `aggregate.py`. `verdict(c_ok, r_ok, v_ok, h_ok, t_ok, s_carries, t_carries, trev_carries) -> str`; `carries(diffs, alpha) -> tuple[bool, float, float]` (mean >= 0.015 and one-sided p < alpha). Lines per gate, S, T, T reversed, `VERDICT: <v>`; reported: S and T on rand and d11, D2s-40k minus D32k, margins 7 to 11 for D2s, D3 and D40k, far band, distinct states, training stats, wall.

- [ ] Tests: every verdict row exact and in order; T reversed outranks S; a clean "batch" world reads THE SMALLER BATCH; voids for C, R, V, H; untrained; wrong depth, batch, budget or sha refused; one checkout.
- [ ] Fail, implement, pass, commit.

### Task 5: chain, status, launch, watcher; test count

**Files:** `chain090.ps1`, `status090.ps1`, `launch090.ps1`, `watch090.sh`, `CLAUDE.md`. Chain stages: check, gatec, gater, gatev, preflight, gaters, gaterchk, train, gatev40, search, gateha, gatehb, aggregate; check stage also requires EXP-089's `arm_D3/judge_X_s{s}/snap_u39751/state.json`, `judge.pt`, `state.json` and its d9 records.

- [ ] EXP-089's chain and watcher tests retargeted; fail, implement, pass; update the test count; commit.

### After the build (controller)

Whole-branch review by a fresh reviewer, one fix pass; merge `--no-ff` (Michael said "build it and run it"); laptop pull with EXP-089's now-tracked files moved aside; launch; `exp090-watch.timer`; name the watcher; vault.
