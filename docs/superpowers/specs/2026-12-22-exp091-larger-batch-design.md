# EXP-091 design: does a larger batch keep paying for the two-move judge?

Status: approved 2026-12-22 ("approved, build it and run it"). Michael chose option 2 on #32 in chat on 2026-12-22
("go with option 2, write the spec"): two-move targets at a larger batch. Every design choice below
that is not a quote from Michael is marked as my call.

## 1. The question

EXP-090 found that EXP-089's loss was the batch, not the target. Over the same 8000 updates from
EXP-087's 32,000-update judge, two-move targets at **batch 222** (D40k) beat **batch 50** (D2s-40k)
by **+0.0425 at depth 9** (12 of 12, p 0.0002) and **+0.0546 on random cubes** (11 of 12). At batch
50 neither target moved the judge from its 32,000 start. Batch was the strong lever.

**This experiment asks whether the lever still works above 222.** A new arm trains the same
two-move target from the same start at **batch 444**. Against D40k it differs only in the batch.

## 2. Design: one new arm, one reused reference

**Arm D444** continues EXP-087's arm D from its update-32,000 state (all four checkpoint files, the
start D40k shares) to **40,000** with:

| | D40k (EXP-088) | **D444-40k (new)** |
|---|---|---|
| target, updates 32,000 to 40,000 | two moves (27 per state) | **two moves (27 per state)** |
| batch | 222 | **444** |
| judge evaluations per update | 5994 | **11,988** |
| distinct states trained on (expected) | 951,912 | **about 1.9 million** |

- **One contrast:** **B** = D444-40k minus D40k, paired by seed and state. Same start, same
  target, same 8000 Adam updates, same learning rates; only the batch doubles.
- **Compute is not matched (my call, and the point).** D444 spends twice D's judge evaluations
  per update. The question is whether more states per update keep paying, not whether they pay per
  unit of compute. As in EXP-090, a larger batch is both more distinct states and a less noisy
  gradient step, and this run cannot separate the two; the verdict says "a larger batch", not
  "more states".
- **444 = 2 x 222 (my call).** It is the smallest step that would be visible. Scaling EXP-090's
  effect by log(batch) predicts about **+0.026 on random cubes and +0.020 at depth 9**. That is an
  extrapolation, not a claim.
- **The reference is reused, not retrained (my call)**, EXP-086 to EXP-090's pattern: D40k's
  tracked records and judges (`25e6052`). Gate R checks it.
- Every other setting is D's: walks of length 1 to 30 (fixed at 30 from 32,000), sync_every 100,
  probe_every 250, draws 1, readout `wide`, hidden 512, Adam head 1e-3 and encoder 1e-4, the same
  exclusion set plus the seed's probe set. A full checkpoint snapshot at **39,751** for Gate H (b).
- **No change under `src/` (expected).** `value_iteration` already takes a batch size. If the build
  finds otherwise, that is a plan ruling, and existing batches must stay byte-identical.
- **No learning-rate change (my call).** Doubling the batch at a fixed rate is the plain question.
  Scaling the rate with the batch would be a second change.

## 3. Inputs

- EXP-087's arm D at 32,000 on the laptop (all four files), copied into EXP-091's folder, as
  EXP-089 and EXP-090 did. Earlier experiments' folders are never written.
- EXP-088's D snapshots `arm_D/judge_X_s<seed>/snap_u39751/` on the laptop (Gate R train part;
  EXP-089's Gate R replayed from them). The launch step confirms they exist.
- Tracked records: EXP-088's D40k d9, d11 and rand; EXP-087's D32k d9, d11 and rand (reported
  contrast); EXP-075's held-out sets and EXP-087's random sets.
- Code: `experiments/091_larger_batch/`, copying EXP-090's drivers with the arm, batch, gates and
  verdict changed.
- The laptop holds EXP-090's records untracked, now tracked; the launch step moves them aside,
  pulls and compares (0 differing required), never touching `jt.pt`, `opt.pt` or the snapshots.

## 4. Machine, and pausing for travel

The laptop CPU, as EXP-090: 4 training workers, 12 search workers, torch checked against the
reference records by the chain, the timer-driven VPS watcher with its reboot relaunch.

**Michael is traveling later this week and the laptop cannot run on battery in the car.** The run
must survive being stopped and restarted:

- **Preferred: hibernate.** Workers resume exactly where they stopped; nothing is lost.
- **Shutdown or a killed chain:** training resumes from its last checkpoint (every 250 updates,
  with the walk stream, torch generator and optimizer state), and EXP-090's Gate H (b) showed a
  resume from a checkpoint is tensor-equal to an uninterrupted run. The cost is up to 250 updates
  per seed (about 40 minutes at batch 444) and any search cell in progress.
- The watcher treats an unreachable laptop as offline, not as a crash: one push after three
  missed polls, then it waits. It relaunches the chain on its return if no chain is running.
- **New (my call):** the launch script gains a documented "pause" path: a stop file the chain
  checks between stages and training checks at each checkpoint, so Michael can stop the run
  cleanly at the next checkpoint without killing anything. The relaunch is the existing chain
  (every stage resumes). Hibernate remains the first choice; the stop file is for a planned
  shutdown.

## 5. Gates

- **Gate C** (continuity, voiding): D444's start equals EXP-087's arm D at 32,000, per seed.
  EXP-090's Gate C, retargeted.
- **Gate R** (reuse, voiding), before training. Train part: 2 seeds of D replayed from 39,751 to
  40,000 with EXP-091's code (depth 2, batch 222), tensor-equal to EXP-088's tracked judges.
  Search part: one D40k depth-9 cell and one D40k random cell re-run must equal their records
  exactly. Label **VOID (REFERENCE NOT REPRODUCED)**.
- **Gate T** (trained): D444-40k's mean overall margin above **0.13564**.
- **Gate H** (reproducibility, voiding): (a) one D444-40k random cell re-run equal; (b) 2 seeds of
  D444 replayed from 39,751 to 40,000, tensor-equal. Label **VOID (NOT REPRODUCIBLE)**.
- **Record checks:** `n_updates` 40,000, target depth 2 and batch 444 on every D444 training
  record, budget 31 on every random record, `set_sha256` matching the reference sets, device `cpu`,
  one `git_commit` across EXP-091.
- **No Gate V (my call).** EXP-090's Gate V proved two arms saw identical batches. Here the batches
  differ by design. The distinct-state count is reported (section 8), from a walk-stream replay.

## 6. Claims

Search cell unchanged from EXP-090 (J4V, mode C, k 4, goal check at 4, no-revisit; depth cells on
EXP-075's held-out sets at `2*depth + 3`; random at 31 moves; 200 states per cell). Exact sign-flip
over all 4096 flips, paired by seed and state, one-sided.

| claim | contrast | HOLDS when |
|---|---|---|
| **1** (primary) | D444-40k minus D40k, **random cubes** | mean >= **0.02** and p < 0.025 |
| 2 | D444-40k minus D40k, depth 11 | mean >= 0.02 and p < 0.025 |
| 3 | D444-40k minus D40k, depth 9 | mean >= 0.02 and p < 0.025 |

- **Random cubes are primary (my call):** they are the goal measure, and the one where batch paid
  most in EXP-090. EXP-090 used depth 9 because that is where EXP-089's gap was; there is no gap to
  split here.
- **Power, from EXP-090's batch contrast:** its random-cube paired sd was 0.0354, so se is about
  0.0102 at n = 12 and the 0.02 bar sits at about 2 se. A true gain of 0.03 clears it about 84% of
  the time, the extrapolated +0.026 about 70%, and a true 0.02 about half the time. That is why
  "pays, below the bar" has its own verdict row.
- Claims 2 and 3 are confirmed or refuted on their own, and do not move the verdict. Depth 9 is
  near its ceiling (0.8250) and depth 11 has flattened since 32,000, so both can miss while random
  cubes move.

## 7. Verdicts (in the aggregator)

Claim 1's numbers decide. Rows apply top to bottom; the first that matches is the verdict.

| condition | VERDICT |
|---|---|
| Gate C, R or H failed | VOID (with its label) |
| Gate T failed | UNRESOLVED (ARM UNTRAINED) |
| mean >= 0.02 and p < 0.025 | A LARGER BATCH KEEPS PAYING |
| p < 0.025 and mean < 0.02 | A LARGER BATCH PAYS, BY LESS THAN 0.02 |
| mean <= -0.02 and drop p < 0.025 | A LARGER BATCH HURTS |
| drop p < 0.025 and mean > -0.02 | A LARGER BATCH HURTS, BY LESS THAN 0.02 |
| otherwise | NO RESOLVED GAIN FROM A LARGER BATCH |

What each one sends next, stated now so the numbers cannot choose it: **KEEPS PAYING** makes a
still larger batch (or more updates at 444) the natural next run. Every other row leaves it to
Michael, with three-move targets at batch 222 (#32 option 1) still open.

## 8. Reported, never confirmations

- D444-40k against D32k at depth 9, depth 11 and random (did a batch of 444 move the judge
  further than 222 did over the same span?).
- Random cubes by true distance; margins at distances 7 to 11 for D444 and D40k; the far band.
- Distinct states trained on from 32,000 to 40,000 (a walk-stream replay, mean of 12), against
  D's 951,912.
- Training loss, encoder drift, s/update, search wall per cell, optimality and mean steps.

## 9. Not searched (my call)

Never-seen (U) and seen (K) cells are skipped, as in EXP-090. They add 24 cells (about 7 h) and
do not bear on whether batch pays.

## 10. Pre-flight

One D444 seed for 100 updates with 3 others alongside, s/update recorded once. Expected about
**9.5 s**, from a linear fit to D2s's 1.27 s at batch 50 and D's 4.86 s at 222. **Above 13 s the
chain stops and asks Michael** (my call; 13 s is about 3.6 days of training), with EXP-090's
override file pattern.

## 11. Cost

- Gate R: about 3.5 h (a random cell takes about that long; the depth-9 cell and the train replay run alongside it).
- Training: 12 seeds x 8000 updates at 4 workers, three waves of about 21 h, **about 2.6 days**
  at 9.5 s.
- Search: 36 cells (depth 9, depth 11, random) at 12 workers, **about 8.5 h** (EXP-090's wall).
- Gate H: about 1.5 h.
- **Total about 3.3 days of laptop time**, plus whatever the travel pauses add. A shutdown costs
  at most about 40 minutes of training per seed, or the search cells in progress.

## 12. What this does not answer

- Whether the gain is more states or a less noisy gradient step (both double together).
- Whether a batch of 444 pays per unit of compute; it spends twice D's.
- Anything about three-move targets at batch 222 (#32 option 1), or the seen/never-seen gap.
