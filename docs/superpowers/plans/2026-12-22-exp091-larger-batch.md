# EXP-091 Implementation Plan: two-move targets at batch 444

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue EXP-087's arm D from its update-32,000 checkpoint to 40,000 with two-move targets at batch 444 (arm D444), and test D444-40k minus EXP-088's D40k on random cubes (primary), depth 11 and depth 9.

**Architecture:** No change under `src/`. A new `experiments/091_larger_batch/` copies EXP-090's drivers (cells, gatec, train, evaluate, gater, gateh, preflight, aggregate, chain, status, launch, watcher) with the arm, batch, references, gates and verdict changed. EXP-090's Gate V is replaced by a reported `count.py` (distinct states, from a walk replay). A pause path is added: a stop file the chain checks before each stage and training checks at each checkpoint.

**Tech Stack:** Python 3.13 (laptop) / 3.10 (VPS), torch 2.13.0+cpu, pytest, PowerShell chain, bash watcher with a systemd timer.

**Spec:** `docs/superpowers/specs/2026-12-22-exp091-larger-batch-design.md` (approved 2026-12-22).

## Global Constraints

- Arm D444: EXP-087's arm D settings except batch **444**; `target_depth` 2; START 32000, END 40000; LEGS (39751, 40000), SNAP_UPDATE 39751.
- Judges: `D444-40k` (this run, `outputs/arm_D444/`), `D40k` (EXP-088 `outputs/arm_D/`). D40k is re-searched only by Gate R.
- Search cell: J4V, mode C, k 4, goal check at 4, no-revisit, n 200. 36 cells: D444-40k on rand (EXP-087's sets, budget 31), d11, d9, in that order.
- Claims: B = D444-40k minus D40k, exact sign-flip over 4096 flips, one-sided; holds at mean >= 0.02 (bar included) and p < 0.025. Claim 1 random (decides), 2 depth 11, 3 depth 9. Gate T bar 0.13564.
- Verdict rows in order: `VOID` (C), `VOID (REFERENCE NOT REPRODUCED)` (R), `VOID (NOT REPRODUCIBLE)` (H), `UNRESOLVED (ARM UNTRAINED)`, `A LARGER BATCH KEEPS PAYING`, `A LARGER BATCH PAYS, BY LESS THAN 0.02`, `A LARGER BATCH HURTS`, `A LARGER BATCH HURTS, BY LESS THAN 0.02`, `NO RESOLVED GAIN FROM A LARGER BATCH`.
- Pre-flight: seed 0 plus seeds 1 to 3, 100 updates each from temp copies; STOP above **13** s/update; override file `exp091_preflight_approved.txt`.
- Pause: stop file `C:\Users\mlgbr\pause091.txt` (env `EXP091_PAUSE_FILE` overrides it). Chain checks before each stage and logs `PAUSED before stage X`; training raises at a checkpoint (not the leg's last update) and the chain logs `PAUSED during stage train`. The watcher neither relaunches nor counts a crash while the file exists. `resume091.ps1` removes it and launches.
- `H_SEED = 91`. Device `cpu`; training 4 workers, search 12, count 4; spawn. One `git_commit` across every EXP-091 record.
- No em-dashes in repo files; plain commit messages, no Co-Authored-By trailer; stage explicit paths; explicit Bash timeouts.

**Rulings carried into this plan:**
- Ruling: Gate R search uses one D40k depth-9 cell and one D40k random cell (spec section 5). Cost if wrong: none.
- Ruling: the distinct-state count also records whether the replay's end random state equals D444's `state.json` at 40,000, reported only (spec section 5 says no Gate V). Cost if wrong: one reported line.
- Ruling: the pause is honoured at training checkpoints only when the checkpoint is not the leg's last update, so a resumed leg never returns from `train_to` without training (its record would lack `loss_last`). Cost if wrong: one more checkpoint interval before a pause takes effect.

## Review Focus

- A pause that the watcher mistakes for a crash and relaunches (watcher test with the pause flag in the status line).
- Training resuming after a pause at a different state than an uninterrupted run (test: pause then resume equals straight run, tensor-equal, tiny world).
- Gate R train replaying D at batch 444 instead of 222 (captured kwargs).
- D444 training at batch 222 (captured `train_to` kwargs).
- Verdict precedence and the 0.02 bar edge (mean exactly 0.02 holds).

---

### Task 1: cells, count, gatec, train (with pause), evaluate
Copy EXP-090's modules, retarget; remove gatev; add `count.py`; add the pause hook in `train.py`. Tests retargeted from test_exp090 plus pause tests. Fail, implement, pass, commit.

### Task 2: gater, gateh, preflight, aggregate
Gate R train replays EXP-088 D seeds from `snap_u39751` at depth 2, batch 222; search picks `[("D40k", "d9", s1), ("D40k", "rand", s2)]`. Gate H (a) one D444-40k rand cell. Aggregator with the section 7 rows. Fail, implement, pass, commit.

### Task 3: chain, status, launch, resume, pause, watcher; test count
Stages: check, gatec, gater, preflight, gaters, gaterchk, train, count, search, gateha, gatehb, aggregate. Fail, implement, pass; update CLAUDE.md test count; commit.

### After the build (controller)
Whole-branch review by a fresh reviewer, one fix pass; merge `--no-ff`; laptop pull with EXP-090's now-tracked files moved aside; launch; `exp091-watch.timer`; name the watcher; vault.
