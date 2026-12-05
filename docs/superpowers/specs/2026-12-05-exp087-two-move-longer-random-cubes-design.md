# EXP-087 design: does two-move training keep paying, and how many random cubes does it solve?

Status: draft, 2026-12-05. Michael chose "option 1 with the random scramble eval" in chat on
2026-12-05, from the options listed after EXP-086: continue arm D's training, and measure the
solver on uniformly random cubes. The batch-separation arm (one-move targets at batch 222) is on
hold by his call. Every design choice below that is not a quote from Michael is marked as my call.

## 1. The question

EXP-086 confirmed that two-move value-iteration targets pay at depth 11: J4V-D 0.2988 against
J4V-O 0.2587 (+0.040, 11 of 12, p 0.0020), with depth 9 at 0.7533. Both arms stopped at 24,000
updates. EXP-082 found that the one-move judge **saturates**: 4x its budget moved depth 11 by only
+0.013. This experiment asks two things:

1. **Does two-move training keep paying?** Continue D from 24,000 to **32,000** updates (D32k) and
   compare its depth-11 search against D at 24,000 (D24k), paired by seed. If two-move targets
   spread ordering two distances per sync, more updates should keep moving depth 11. If they do
   not, the recipe has a ceiling near where it stands.
2. **How many random cubes does the solver solve?** Every search number so far is at a fixed true
   depth with a budget of `2*depth + 3` moves, which depends on knowing the depth. A random 2x2
   has no announced depth. Measure D32k, D24k and EXP-085's O on **uniformly random cubes** with
   one fixed budget for every state. This is the first direct measurement of the real goal.

Distance-to-solved stays an instrument only: it draws the fixed-depth sets, checks the random set
is uniform, and labels results by distance afterwards. It never enters training or the search.

## 2. Design

**Arm D32k** continues EXP-086's arm D from its update-24,000 state (judge, target network,
optimizer, walk RNG and encoding generator, all four checkpoint files) to **32,000** with every
setting unchanged: two-move targets, batch 222, O's walk schedule (it has been at its 30-move
ceiling since update 20,000), sync_every 100, probe_every 250, draws 1, readout `wide`, hidden 512,
the same exclusion and probe sets. **8000 more updates** (my call): the same increment EXP-086
gave D, so the two increments are comparable, and the run fits about two days on the laptop.

**The reference is D24k, reused, not retrained** (my call, EXP-086's pattern). Its search records
`exp086_J4V-D_d{9,11}_s<seed>.json` and final judges are tracked (`6d50934`). Gate R checks that
EXP-087's code reproduces both D's training and D's search.

Legs: a record at **28,000**, a full checkpoint snapshot at **31,751** (Gate H (b) replays from
it), a record at **32,000**.

**The random-cube set** (my calls):

- Per seed, **200 states drawn uniformly** from all 3,674,160 states of the 6-move 2x2 except the
  solved one, with a fixed RNG (`87_000_000 + seed`), using the unbounded BFS table only as a list
  of states. The same 200 states and the same evaluation streams serve every judge within a seed,
  so arms are paired by state as well as by seed.
- **One budget for every state: 31 moves**, which is `2*14 + 3`, the fixed-depth rule applied at
  God's number (14). The solver gets the budget a depth-14 cube would get, whatever the cube's
  real depth. Shallower cubes get more slack than they would in a depth cell. That is honest: a
  real solver does not know the depth either.
- Search cell otherwise EXP-086's: J4V, mode C, k 4, goal check at 4, no-revisit.
- **Expected distance mix** (from the BFS counts, measured 2026-12-05): 14.1% at distance 9 or
  less, 25.3% at 10, 36.8% at 11, 21.3% at 12, 2.5% at 13, 0.01% at 14. From EXP-086's per-depth rates, D24k should solve
  very roughly a third. That is far from both the floor and the ceiling, so the contrasts have
  room to move in either direction (the EXP-064 check).
- **Trained-on states are not excluded** (my call). Training walks touched a large part of the
  cube, and excluding them would need EXP-083's exact replay of every batch, for both D and O.
  The random-cube rate is therefore the **deployment number**: what this trained solver does on a
  cube someone hands it. Section 12 says what it does not answer.

**Judges on the random set:** D32k and D24k (Claim 2), and **EXP-085's O at 24,000** (Claim 3,
EXP-086's comparison moved onto random cubes). 3 judges x 12 seeds = 36 random cells.

## 3. Inputs

- EXP-086's arm D on the laptop: `experiments/086_two_step_targets/outputs/arm_D/judge_X_s<seed>/`
  (all four files at update 24,000) and `snap_u23751/`, seeds 0 to 11. EXP-087 copies them into
  its own output folder; EXP-086's folders are never written.
- EXP-086's tracked records: `exp086_D_u24000_s<seed>.json`, `exp086_J4V-D_d{9,11}_s<seed>.json`,
  and final `judge.pt` and `state.json`.
- EXP-085 arm O's tracked final `judge.pt` and `state.json` (`8ce5a4a`), for Claim 3.
- Code: `experiments/087_two_move_longer/`, reusing EXP-086's drivers.
  `lookahead.evaluate_lookahead` gains an explicit step-budget option. **With it unset, every
  existing cell must stay byte-identical**, checked against EXP-084's golden pins and EXP-086's
  tests.

## 4. Machine

The laptop CPU (SwizzlesDuo), as EXP-086. `cells.DEVICE = "cpu"` is checked on every record. 4
training workers and 12 search workers, single-threaded, started by spawn. The timer-driven VPS
watcher uses EXP-086's crash and reboot rules. The torch version must equal EXP-086's
(2.13.0+cpu), checked by the chain. The desktop is parked on its memory fault (#30).

**Before launch:** the laptop holds EXP-086's records untracked, and they are now tracked
(`6d50934`), so a pull would collide. The chain's launch step moves them aside, pulls, and
compares (EXP-085's procedure, 0 differing required).

## 5. Gates

- **Gate C** (continuity, voiding). Per seed, before training: D32k's start `judge.pt` and
  `state.json` hash equal to EXP-086's tracked files, `jt.pt` and `opt.pt` equal to the laptop's
  EXP-086 files, and `state.json` says update 24,000.
- **Gate R** (reuse, voiding). D24k is only an honest reference if EXP-087's code is the code that
  made it.
  - **Train part:** for 2 seeds picked by a fixed seed, replay D from EXP-086's update-23,751
    snapshot to 24,000 with EXP-087's code, and require a judge **tensor-equal** to the tracked
    final `judge.pt`. This runs before training.
  - **Search part:** re-run one D24k cell per depth with EXP-087's code (the step budget unset),
    which must equal the tracked `exp086_J4V-D_*` record exactly. This runs beside Gate H.
- **Gate S** (random set, voiding; new). Pooled over the 2400 random states, the share in each of
  the bands 9 or less, 10, 11, 12 and 13 or more is within **0.03** of the cube's share (section
  2). The standard error of a share near 0.37 at n = 2400 is about 0.01, so the bar is about 3 se
  and a correct sampler fails it about 1 time in 100 per distance. A sampler bug (a parity half, a
  depth-biased walk) misses by far more. No state may repeat within a seed, and none may be the
  solved state. The check runs before any random cell. Label **VOID (RANDOM SET NOT UNIFORM)**.
- **Gate T** (trained). EXP-080's gate, as before: D32k's mean overall margin is above **0.13564**.
- **Gate H** (reproducibility, voiding). (a) 2 search cells re-run must match exactly: one D32k
  depth-11 cell and one D32k random cell. (b) 2 seeds of D32k replay from the update-31,751
  snapshot to 32,000 and must be tensor-equal. Label **VOID (NOT REPRODUCIBLE)**.
- **Record checks:** `n_updates` 32,000, target depth 2 and batch 222 on every D32k record; budget
  31 on every random record; device `cpu`; one `git_commit` across every EXP-087 record.

## 6. Claims

One-sided exact sign-flip over all 4096 flips, paired by seed.

| claim | contrast | CONFIRMED when |
|---|---|---|
| **1** (primary) | J4V-D32k minus J4V-D24k, **depth-11** success | p < 0.025 and mean >= 0.03; p < 0.025 with a smaller mean is CONFIRMED (SMALL) |
| 2 | D32k minus D24k, **random-cube** success | p < 0.025 and mean >= 0.03; smaller mean is CONFIRMED (SMALL) |
| 3 | D24k minus O24k, **random-cube** success | p < 0.025 and mean >= 0.03; smaller mean is CONFIRMED (SMALL) |
| guard | J4V-D32k minus J4V-D24k, depth-9 success | **trips** when the mean is at or below -0.05 and a one-sided test for a drop gives p < 0.025 |

**Power.** EXP-086's paired depth-11 sd was **0.033** (D against O, shared start); EXP-085's was
0.0746, mostly one collapsed seed. A continuation against its own start shares even more, so I
take 0.033 as the working figure and 0.0746 as the bad case. At 0.033 the se at n = 12 is 0.0095:
a true gain of 0.03 resolves nearly always, and gains above about 0.02 usually do. At 0.0746 the
bar needs about +0.045, the same position EXP-086's spec was written from. The random-cube claims
average over five distances, which should lower the sd. Claim 3 sits on EXP-086's +0.04 at depth
11 and +0.06 at depth 9, so it should resolve if the gain carries over to random cubes.

## 7. Verdict (in the aggregator, one line)

| condition | VERDICT |
|---|---|
| Gate C failed on any seed | VOID |
| Gate R failed | VOID (REFERENCE NOT REPRODUCED) |
| Gate S failed | VOID (RANDOM SET NOT UNIFORM) |
| Gate H failed | VOID (NOT REPRODUCIBLE) |
| Gate T failed | UNRESOLVED (ARM UNTRAINED) |
| Claim 1 CONFIRMED and the guard tripped | TWO-MOVE TRAINING KEEPS PAYING AT DEPTH 11, COSTS DEPTH 9 |
| Claim 1 CONFIRMED | TWO-MOVE TRAINING KEEPS PAYING |
| Claim 1 mean >= +0.03 with p >= 0.025 | UNRESOLVED (GAIN BELOW RESOLUTION) |
| otherwise, the guard tripped | MORE TWO-MOVE TRAINING COSTS DEPTH 9 |
| otherwise | TWO-MOVE GAIN SATURATES BY 24,000 |

CONFIRMED (SMALL) falls through to the next row, as in EXP-085 and EXP-086. Claims 2 and 3 print
their own result lines under the verdict and do not change it (my call): depth 11 is the series'
primary and keeps the verdicts comparable across EXP-082 to EXP-087. The random-cube rates are the
headline numbers either way. **Gate S voids the whole run, not only the random claims** (my
call): a sampler that is wrong means the code is not the code the spec describes.

## 8. Reported, never confirmations

- Random-cube success for each judge, pooled and **by true distance** (distance used only to label
  results), with the mean steps of solved states.
- J4V-D32k against EXP-086's J4V-O and EXP-082's J4V-X16k at depths 9 and 11.
- Margins at distances 7 to 11 for D at 24,000, 28,000 and 32,000.
- Training loss, encoder drift, s/update, search wall time per cell; search optimality, mean steps
  and goal-fired fraction.
- Whether D32k's far-band margin moves at all (EXP-086's Claim 2 found none at 24,000).

## 9. Pre-flight

No cost guard: D's loaded cost (5.1 s/update with 4 workers) is measured. The pre-flight times
**20 random states** for D24k on seed 0 at the 31-move budget, to price the random cells before
launch, and checks that the chain's sampler draws the same 200 states twice from a fresh process.
If the two draws differ, the chain stops before training.

## 10. Cost and schedule

- Training: 12 seeds x 8000 updates at EXP-086's measured pace, **about 33.5 h** (three batches of
  4 seeds).
- Search: 24 D32k fixed-depth cells (EXP-086: 4.8 h for the same 24), plus 36 random cells. A
  random cell runs up to 31 moves per unsolved state against 25 at depth 11, so about 1.1x a
  depth-11 cell, about **3.5 h** per wave of 12, three waves. **About 15 h of search** in all.
- Gates R, H and S: about 3 h.
- **Total about 2 to 2.5 days.** The pre-flight gives the real search figure before launch.
- **Crash plan:** EXP-086's. A crash costs at most 250 updates or 10 search states (search cells
  are resumable), every stage resumes from its records and checkpoints, and a reboot is relaunched
  without counting as a crash. After a third crash the watcher stops and pushes.

## 11. What this does not answer

- **Whether one-move training would also keep paying from 24,000.** EXP-082 says one-move
  saturated between 4,000 and 16,000 updates from a different start; this run does not continue O.
- **Whether the gain is the target or the batch size.** Still open from EXP-086; on hold.
- **How the solver does on cubes it never trained on.** The random set includes states the
  training walks visited. A never-trained-on random rate needs EXP-083's batch replay.
- **Whether a longer budget would help.** 31 moves is fixed; failures are not split into "lost"
  and "ran out of budget" beyond the steps record.

## 12. Build notes for the plan

- The step-budget option: unset reproduces `max_steps_for(depth)` exactly. Test that a cell with
  the option unset is byte-identical to EXP-086's code on a short cell, and that setting it to 31
  changes only the limit (and the record's ident), not the stream.
- The sampler: a loose uniformity check alone is not enough. Test the properties that catch
  real bugs: both parity classes appear (the 6-move 2x2 alternates parity
  with each quarter turn, so a fixed-length random walk would reach only half the cube); no
  repeats; never solved; same draw from the same seed in a fresh process; different draws across
  seeds. Mutation-test it: a sampler restricted to even distances must fail Gate S.
- Gate S's bar must be checked against the real BFS shares in a test (the shares in section 2 are
  written from the BFS counts and must be recomputed, not copied).
- D32k's legs reuse EXP-086's `train_to`; the only new constants are the legs and the end update.
- Every new record keeps EXP-086's field set, plus `budget` and `set` ("fixed" or "random") on
  search records.

## 13. Amendment 2026-12-05 (final review, before any number exists)

- **Gate R (search) runs before training**, as its own chain stage after the pre-flight, instead
  of beside Gate H. D24k never changes, so nothing is lost by running it first, and a reference
  that does not reproduce now voids the run in about an hour instead of after two days. Its bar
  and its record are unchanged.
- **Search cells are not resumable.** Section 10's crash plan said a crash costs at most 10
  search states. That was wrong: a random cell records the per-state trace, which
  `evaluate_lookahead` cannot combine with its checkpoint, and the fixed cells (EXP-086's) never
  used one. A restart during the search loses every cell in progress, up to about one wave of 12
  cells (about 3 h each under load). Results are unaffected; only the schedule is. Training still
  loses at most 250 updates per seed.
