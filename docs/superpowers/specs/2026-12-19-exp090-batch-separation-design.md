# EXP-090 design: was EXP-089's loss the three-move target or the smaller batch?

Status: approved by Michael in chat 2026-12-19 ("approved, build it and run it"). Michael chose the batch-separation arm in chat on
2026-12-19 ("let's do the batch separation arm"), and of the two forms offered chose **A**, a
two-move judge trained on EXP-089's batches ("yea go with A"). Every design choice below that is
not a quote from Michael is marked as my call. Amended 2026-12-19, after approval and before any
number exists, in two places marked "Amended": a verdict label (section 7) and the distinct-states
line (section 8).

## 1. The question

EXP-089 continued EXP-087's two-move judge D from 32,000 to 40,000 updates with a three-move
target at **batch 50** (arm D3), compute-matched to D's two-move target at **batch 222**. Against
EXP-088's D40k it lost at depth 9 (**-0.0304**, drop p 0.0015) and on random cubes (**-0.0296**,
drop p 0.0242), and was level at depth 11 (-0.0129, p 0.87). Against its own 32,000 start it moved
nothing. But D3 changed two things at once: the target (three moves instead of two) and the
batch (50 instead of 222, so it trained on **276,636 distinct states against D's 951,912**).

**This experiment splits that gap.** A new arm trains the two-move target on exactly D3's
batches. Against D3 it differs only in the target; against D40k only in the batch.

## 2. Design: one new arm, two reused references

**Arm D2s** ("two moves, small batch") continues EXP-087's arm D from its update-32,000 state (all
four checkpoint files, the start D3 and D40k share) to **40,000** with:

| | D40k (EXP-088) | **D2s-40k (new)** | D3-40k (EXP-089) |
|---|---|---|---|
| target, updates 32,000 to 40,000 | two moves (27 per state) | **two moves (27 per state)** | three moves (120 per state) |
| batch | 222 | **50** | 50 |
| judge evaluations per update | 5994 | **1350** | 6000 |
| training batches | D's stream | **D3's, identical** | D3's |

- **Identical batches to D3, not just the same states.** (The torch generator, which draws the
  spike encodings, does diverge: D2s encodes 1350 states per update against D3's 6000. That comes
  with the target and is not a defect, but "identical" is about the batches.)
- **Why the batches match.** The walk stream is a `random.Random`
  that nothing else draws from and the walk length is fixed at 30 from 32,000 on, so at batch 50
  D2s draws the same 50 states per update in the same order as D3. Gate V checks this.
- **Two contrasts, and they add up.** Paired by seed and state:
  - **S (batch)** = D40k minus D2s-40k: same target, batch 222 against 50. That is 3.4x more
    distinct states **and** larger, less noisy gradient steps over the same 8000 Adam updates; S
    cannot separate those two, and the verdict wording says "the smaller batch", not "fewer
    states".
  - **T (target)** = D2s-40k minus D3-40k: same batches, two-move against three-move target.
  - S + T = D40k minus D3-40k, which EXP-089 already measured. So this run does not test whether
    a gap exists; it decides **which piece carries it**.
- **Compute is NOT matched in T (my call, and the point).** D3 spent 4.4x the judge evaluations of
  D2s per update. If D2s still matches or beats D3, three-move targets lost even with 4.4x the
  compute on the same states, which is the strongest form of "the target is worse".
- **Both references are reused, not retrained (my call)**, EXP-086 to EXP-089's pattern: D40k's
  records and judges (tracked, `25e6052`) and D3-40k's (tracked, `d850eeb`). Gate R checks both.
- Every other setting is D's and D3's: walks of length 1 to 30, sync_every 100, probe_every 250,
  draws 1, readout `wide`, hidden 512, Adam head 1e-3 and encoder 1e-4, the same exclusion set
  plus the seed's probe set. A full checkpoint snapshot at **39,751** for Gate H (b).
- **No change under `src/` (expected).** `value_iteration` already takes `target_depth=2` and a
  batch size. If the build finds otherwise, that is a plan ruling, and depths 1 to 3 must stay
  byte-identical.

## 3. Inputs

- EXP-087's arm D at 32,000 on the laptop (all four files), copied into EXP-090's folder, as
  EXP-089 did. EXP-087, 088 and 089's folders are never written.
- EXP-089's D3 snapshots `arm_D3/judge_X_s<seed>/snap_u39751/` on the laptop (Gate R train part),
  and D3's tracked `state.json` files (Gate V). The snapshots are untracked and expected there
  (EXP-089's Gate H (b) replayed from them); the launch step confirms they exist before the chain
  starts.
- Tracked records: EXP-088's D40k d9, d11 and rand; EXP-089's D3-40k d9, d11 and rand; EXP-075's
  held-out sets and EXP-087's random sets.
- Code: `experiments/090_batch_separation/`, reusing EXP-089's drivers with the arm, the legs and
  the cell list changed.
- The laptop holds EXP-089's records untracked and they are now tracked, so the launch step moves
  them aside, pulls and compares (0 differing required), never touching `jt.pt`, `opt.pt` or the
  snapshots.

## 4. Machine

The laptop CPU, as EXP-089: 4 training workers, 12 search workers, torch checked against the
reference records by the chain, the timer-driven VPS watcher with its reboot relaunch.

## 5. Gates

- **Gate C** (continuity, voiding): D2s's start equals EXP-087's arm D at 32,000 (tracked
  `judge.pt` and `state.json`, the laptop's `jt.pt` and `opt.pt`), per seed. EXP-089's Gate C,
  retargeted.
- **Gate R** (reuse, voiding), before training. Train part: 2 seeds of D3 replayed from 39,751 to
  40,000 with EXP-090's code (depth 3, batch 50), tensor-equal to EXP-089's tracked judges. Search
  part: one D3-40k depth-9 cell and one D40k depth-9 cell re-run must equal their records exactly.
  Label **VOID (REFERENCE NOT REPRODUCED)**.
- **Gate V** (same batches as D3, voiding). Before training: replaying the walk stream from the
  32,000 random state for 8000 updates of 50 ends at D3's tracked `state.json` random state at
  40,000 on every seed. After training: D2s's own `state.json` random state equals D3's. A test
  shows a replay at batch 222 does NOT match (the gate can fail). Label **VOID (NOT D3'S BATCHES)**.
- **Gate T** (trained): D2s-40k's mean overall margin above **0.13564**.
- **Gate H** (reproducibility, voiding): (a) one D2s-40k depth-9 cell re-run equal; (b) 2 seeds of
  D2s replayed from 39,751 to 40,000, tensor-equal. Label **VOID (NOT REPRODUCIBLE)**.
- **Record checks:** `n_updates` 40,000, target depth 2 and batch 50 on every D2s training record,
  budget 31 on every random record, `set_sha256` matching the reference sets, device `cpu`, one
  `git_commit` across EXP-090.

## 6. Claims

Search cell unchanged from EXP-089 (J4V, mode C, k 4, goal check at 4, no-revisit; depth cells on
EXP-075's held-out sets at `2*depth + 3`; random at 31 moves; 200 states per cell). Exact sign-flip
over all 4096 flips, paired by seed and state.

**Depth 9 decides (my call).** It is where EXP-089's gap is clearest (-0.0304, paired sd 0.0241, se
0.0070). Depth 11 had no significant gap to split; random cubes had one (-0.0296) but with se
0.0126 it cannot be split reliably.

| claim | contrast, depth 9 | CARRIES THE GAP when |
|---|---|---|
| **S** (primary) | D40k minus D2s-40k | mean >= **0.015** (half the gap) and one-sided p < 0.0125 |
| **T** (primary) | D2s-40k minus D3-40k | mean >= 0.015 and one-sided p < 0.00625 |
| **T reversed** | D3-40k minus D2s-40k | mean >= 0.015 and one-sided p < 0.00625 |

Family alpha **0.025** (my call, amended in the draft after review): 0.0125 for S, one-sided, and
0.0125 for T, two-sided, so 0.00625 per tail. T is tested in both directions because either answer
is informative. **Power, from EXP-089's measured sd:** if one piece carries the whole 0.030
(4.3 se), it clears its bar nearly always; if the gap splits evenly (0.015 each, 2.1 se), each
piece clears about 45% of the time, which is why "split" has its own verdict row.

## 7. Verdicts (in the aggregator)

| condition | VERDICT |
|---|---|
| Gate C, R, V or H failed | VOID (with its label) |
| Gate T failed | UNRESOLVED (ARM UNTRAINED) |
| T reversed carries | THREE-MOVE TARGETS HELP AT MATCHED STATES |
| S carries, T does not | THE SMALLER BATCH, NOT THE TARGET |
| T carries, S does not | THE THREE-MOVE TARGET, NOT THE SMALLER BATCH |
| S and T both carry | BOTH THE TARGET AND THE SMALLER BATCH |
| neither carries | UNRESOLVED (THE GAP SPLITS BELOW RESOLUTION) |

**Amended:** the draft's T-only row still said "NOT FEWER STATES", against section 2's rule
that S reads as "the smaller batch"; the row now matches it.

Rows apply top to bottom; the first that matches is the verdict (so T reversed outranks S).

What each one sends next, stated now so the numbers cannot choose it: **THE SMALLER BATCH** or
**HELP AT MATCHED STATES** make arm B (three moves at batch 222, about 7 days) the natural next
run; **THE THREE-MOVE TARGET** closes three-move targets; the rest leave it to Michael as usual.

## 8. Reported, never confirmations

- S and T on **random cubes** and at **depth 11**, with p (the goal measure and the hardest
  scrambles; underpowered, said so beside them).
- D2s-40k against D32k (did small-batch two-move training move at all, as D3 did not?).
- Margins at distances 7 to 11 for D2s against D3 and D, and the far band.
- Training loss, encoder drift, s/update, search wall per cell, distinct states (the Gate V replay's mean; **Amended:** the draft said it
  "must equal D3's 276,636", but that is a mean over seeds and Gate V's end-state equality
  already implies equality per seed).

## 9. Not searched (my call)

Never-seen (U) and seen (K) cells are skipped: D2s trains on D3's batches, so EXP-089's U/K
reasoning carries over unchanged, and they add 24 cells (about 5 h) that do not bear on the
split.

## 10. Pre-flight

One D2s seed for 100 updates with 3 others alongside, s/update recorded once. Expected about
**1.3 s** (a quarter of D3's evaluations plus fixed overhead). **Above 2.5 s the chain stops and
asks Michael** (my call), via the override file pattern from EXP-089.

## 11. Cost

- Gate R: about 1.5 h (two depth-9 cells and the train replay).
- Training: 12 seeds x 8000 updates at 4 workers, three waves, **about 9 h** at 1.3 s.
- Search: 36 cells (depth 9, depth 11, random) at 12 workers, **about 6 h**.
- Gate H: about 1 h.
- **Total about 18 h**, under a day. A reboot costs at most one checkpoint interval per seed, or
  the search wave in progress.

## 12. What this does not answer

- Whether three-move targets would pay with D's full batch (arm B): only that it is worth running
  or not (section 7).
- Anything about the seen/never-seen gap, or targets from earlier starts than 32,000.
