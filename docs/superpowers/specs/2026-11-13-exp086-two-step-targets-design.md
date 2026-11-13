# EXP-086 design: two-move targets for the judge (#29 option 1)

Status: draft, 2026-11-13. Michael asked for this spec on 2026-11-11 ("start the spec for option 1")
and then "just write it with your defaults" (2026-11-13). Every design choice below that is not a
quote from Michael is marked as my call.

## 1. The question

X's judge is trained by approximate value iteration: a state's target is **one move plus the best
child's value** under a frozen copy of the judge (`value_iteration.bellman_targets`). The value at
distance d is therefore built from the judge's own guess at distance d-1, so correct ordering
spreads outward about one distance at a time. EXP-082 measured how slowly: 4x the budget (4000 to
16,000 updates) moved the depth-9 search from 0.40 to 0.62 and depth 11 by only +0.013.

EXP-085 tried the other lever on #29, more training mass far out, and did not move depth 11
(+0.035, p 0.066). Its outward arm O did hold the near band, which the control lost, and reached
0.6958 at depth 9.

#29 option 1 is "a longer-reaching target". **This experiment asks whether a target that looks two
moves ahead, instead of one, moves depth 11, at the same compute per update.**

With a two-move target, a state at distance d learns from the judge's values at distance d-2,
which are learned better than d-1, and correct ordering can spread two distances per target sync
instead of one. Distance-to-solved stays an instrument only: the target is built from the
simulator and the frozen judge, never from the BFS table.

## 2. The target

For a state s that is not solved, with children c_a = apply(s, a) and grandchildren
c_ab = apply(c_a, b):

```
y2(s) = min over a of  1                                        if c_a is solved
                       1 + min over b of  1                      if c_ab is solved
                                          1 + V'(c_ab)           otherwise
y2(solved) = 0
```

V' is the frozen target network, as now. The b that undoes a (back to s) is left out. On the 2x2
with 6 moves that leaves **27 distinct grandchildren per state**, none of them equal to a child
(measured 2026-11-13 on a 20-move scramble), so a target costs 27 judge evaluations instead of 6.
Duplicate grandchildren (U then U equals U' then U') are evaluated once.

**The judge is evaluated only on grandchildren, never on children.** That is the point: it removes
the d-1 guess from the target. Children are checked only for being solved.

**My call: two moves, not the 4-move search or n-step rollouts.**
- A target backed up through the full 4-move search (the J4V cell) needs about 1296 leaves per
  state, over 200x the current cost. That is weeks on the laptop.
- n-step greedy rollouts (follow the judge for n moves, then n + V') cost n x 6 evaluations and
  compound the judge's own errors along the path.
- Two moves is the smallest change that removes the d-1 guess, and it fits the laptop.
- A target that uses the scramble's own walk length as an upper bound was considered and left
  out. It is a label from how states are generated, close to the true distance for short walks,
  and adopting it is Michael's call, not a default.

## 3. Design: one new arm, against EXP-085's arm O

**Arm D** (two-move target) continues X16k from its update-16,000 checkpoint to **24,000**, exactly
as EXP-085's arms did, with every setting of EXP-085 arm O unchanged (O's walk schedule 14 rising
to 30 by update 20,000, sync_every 100, probe_every 250, draws 1, readout `wide`, hidden 512, Adam
head 1e-3 and encoder 1e-4, EXP-075's exclusion set plus the seed's probe set, the same rebased
start) except two things:

| | arm O (EXP-085, the control) | **arm D** |
|---|---|---|
| target | one move, `bellman_targets` | two moves, section 2 |
| batch | 1000 states | **222 states** |

**Compute matched (my call).** O evaluates 1000 x 6 = 6000 children per update; D evaluates
222 x 27 = 5994 grandchildren. The no-grad forward pass over those states is 78% of an update
(profiled 2026-10-30) and D shrinks the remaining gradient pass from 1000 states to 222, so D
should cost about the same or up to 20% less per update; both arms get 8000 updates. "Equal
compute" means equal target evaluations, not equal wall clock. The comparison is "two-move targets against one-move targets **at equal compute**", which
is the question that matters for a solver. Keeping batch 1000 would cost about 4.5x per update,
about 3.7x per update, about 9 days of training on the laptop.

**The control is EXP-085's arm O, reused, not retrained (my call).** O ran on this laptop, on the
CPU, from the same rebased start, and its records, final judges and update-23,751 snapshots exist
(the records and judges are tracked in `8ce5a4a`; the snapshots are on the laptop). EXP-085 showed
training reproduces exactly across processes on this machine (pre-flight and Gate H (b)), so a
retrain would give O's numbers again. Reusing it halves the run. Gate R (section 6) checks the
reuse is honest. O and not C is the control because O is the working reference: C lost the near
band (depth 9 0.5229 against X16k's 0.6200), and EXP-064's lesson is that a control must be
competent, not only matched.

**Pairing.** D starts from the same copied checkpoint O started from: same judge, target network,
optimizer state, walk RNG state and encoding stream. They differ in target and batch only.

## 4. Inputs

- The X16k starts in `experiments/085_outward_walks/outputs/start/judge_X_s<seed>/` on the
  laptop (all four checkpoint files), seeds 0 to 11. EXP-085's arms did not train from these as-is:
  EXP-085's `rebase.py` copied `judge.pt`, `jt.pt` and `opt.pt` unchanged and rewrote `state.json`,
  keeping the walk RNG, update count and probes and restarting the encoding generator from
  `rebase_seed(seed)`. **D is rebased the same way, with EXP-085's `rebase.write_rebased` and
  `rebase_seed`, so its start equals O's exactly.** EXP-085's directories are never written; the
  chain builds each start in EXP-086's own output folder.
- Arm O's records `exp085_O_u20000_s<seed>.json`, `exp085_O_u24000_s<seed>.json`, search records
  `exp085_J4V-O_d9_s<seed>.json` and `exp085_J4V-O_d11_s<seed>.json`, and final judges, all tracked.
- Arm O's snapshots `arm_O/judge_X_s<seed>/snap_u23751/`, on the laptop only, for Gate R.
- Code: `experiments/086_two_step_targets/`, reusing EXP-085's drivers. `value_iteration` gains a
  target-depth option (default 1). **With the default, every existing run must stay
  byte-identical**: EXP-084's golden pins and EXP-085's tests must keep passing unchanged.

## 5. Machine

The laptop CPU (SwizzlesDuo), as EXP-085: `cells.DEVICE = "cpu"` checked on every record, 4
training workers and 12 search workers, single-threaded, started by spawn, the timer-driven VPS
watcher with EXP-085's crash and reboot rules. The desktop is still waiting on its memory test
(#30) and is not used.

## 6. Gates

- **Gate C** (continuity, voiding). Per seed, before training: D's `judge.pt`, `jt.pt` and
  `opt.pt` hash equal to EXP-085's `start/judge_X_s<seed>/` files and to the `source_sha256` in the
  tracked `exp085_rebase_O_s<seed>.json`; D's `state.json` says update 16,000, its walk RNG state
  and probes equal `start/`'s, and its encoding generator state equals the `rebase_seed(seed)`
  formula's. That is O's start rebuilt. EXP-085's Gate C already tied it to X16k, 12 of 12.
- **Gate R** (reuse, voiding; new). The control is only honest if the new code, with the target
  depth at 1 and batch 1000, is the code that trained O. For 2 seeds picked by a fixed seed before
  the run, replay O from its update-23,751 snapshot to 24,000 with EXP-086's training code and
  require the judge to be **tensor-equal** to O's tracked final `judge.pt`. About 15 minutes per
  seed. It also re-runs **one O search cell per depth** (picked by the same fixed seed) from O's
  tracked final `judge.pt` with EXP-086's search code, which must match the tracked
  `exp085_J4V-O_*` record exactly, because the primary contrast reads O's search records, not only
  its training. The two search cells run in the Gate H stage, beside D's replays, about 4 h. A
  mismatch in either part voids, because then O is not D's control.
- **Gate T** (trained). EXP-080's gate unchanged, as EXP-085 reused it (`a80.gate_t`): D's mean
  overall margin is above **0.13564**, and the per-seed margin is above 0 by a one-sided sign-flip
  with p < 0.05. X16k starts at 0.3689.
- **Gate H** (reproducibility, voiding), as EXP-085: (a) 2 search cells per depth re-run must match
  exactly; (b) 2 seeds of D replay from D's own update-23,751 snapshot to 24,000 and must be
  tensor-equal. Label **VOID (NOT REPRODUCIBLE)**.
- **Record checks:** `n_updates` 24,000, target depth 2 and batch 222 on every D record, device
  `cpu`, one `git_commit` across every EXP-086 record.

## 7. Claims

One-sided exact sign-flip over all 4096 flips, paired by seed. The search cell is EXP-085's,
unchanged except for the judge: J4V, mode C, k 4, goal check at 4, no-revisit, EXP-075's held-out
sets and streams, 200 scrambles per seed.

| claim | contrast | CONFIRMED when |
|---|---|---|
| **1** (primary) | J4V-D minus J4V-O, **depth-11** success | p < 0.025 and mean >= 0.03; p < 0.025 with a smaller mean is CONFIRMED (SMALL) |
| 2 (mechanism) | D minus O, far band (probe distances 9 to 11) | p < 0.025 and mean >= 0.05; smaller mean is CONFIRMED (SMALL) |
| guard | J4V-D minus J4V-O, depth-9 success | **trips** when the mean is at or below -0.05 and a one-sided test for a drop gives p < 0.025 |

**Power, stated from EXP-085's measurement, not EXP-082's.** EXP-085's spec assumed a paired
depth-11 sd of 0.043 and measured **0.0746**. I take the measured value: se at n = 12 is about
0.0215, so p < 0.025 needs a mean of roughly **+0.045** or more. A true gain of about 0.05 (10 more
solves per seed) confirms more often than not; a true gain of 0.03 to 0.04 usually does not
resolve, and the verdict will then read "do not move" for a gain that may be real. Much of
EXP-085's spread came from one seed where the control collapsed, so the sd here may be lower, but
the spec does not count on it.

## 8. Verdict (in the aggregator, one line)

| condition | VERDICT |
|---|---|
| Gate C failed on any seed | VOID |
| Gate R failed | VOID (CONTROL NOT REPRODUCED) |
| Gate H failed | VOID (NOT REPRODUCIBLE) |
| Gate T failed | UNRESOLVED (ARM UNTRAINED) |
| Claim 1 CONFIRMED and the guard tripped | TWO-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9 |
| Claim 1 CONFIRMED | TWO-MOVE TARGETS PAY AT DEPTH 11 |
| Claim 1 mean >= +0.03 with p >= 0.025 | UNRESOLVED (GAIN BELOW RESOLUTION) |
| otherwise, the guard tripped | TWO-MOVE TARGETS COST DEPTH 9 |
| otherwise, Claim 2 CONFIRMED | ORDERING IMPROVES FAR OUT, SEARCH DOES NOT PAY |
| otherwise | TWO-MOVE TARGETS DO NOT MOVE DEPTH 11 |

CONFIRMED (SMALL) falls through to the next row. **The UNRESOLVED row encodes section 7's band**
(my call, per the gate-calibration rule's EXP-068 lesson): a depth-11 gain of 0.03 or more that
the run cannot resolve must not print "DO NOT MOVE". At the measured sd the SMALL tier of Claim 1
can almost never bind, since p < 0.025 already needs about +0.045; it is kept for symmetry with
EXP-085. The Gate R and H reruns of the guard and claims do not change these rows. The guard gets its own row (my call, new against
EXP-085) because O's depth 9 is the best the repo has, and losing it is a finding in its own right.
The search runs on every seed whatever the probe says.

## 9. Reported, never confirmations

- J4V-D against EXP-085's J4V-C and EXP-082's J4V-X16k at depths 9 and 11.
- Margins at distances 7 to 11 for D at 16,000, 20,000 and 24,000, beside O's.
- Training loss, encoder drift, s/update, search wall time per cell; search optimality, mean steps
  and goal-fired fraction.
- Whether D shows the near-band loss arm C showed (margins at distances 7 and 8 against X16k's).

## 10. Pre-flight

Before the chain, on the laptop, from seed 0's start: train D for 100 updates twice and record
s/update and whether the two runs end tensor-equal (it decides Gate H (b)). Also record O's
s/update over the same 100 updates with the new code at depth 1, batch 1000.

**Cost guard:** if D's s/update is more than **1.5x** O's, the chain does not launch and the cost
goes back to Michael by `pm ask`, since the section 11 budget would no longer hold.

## 11. Cost and schedule

- Training: 12 seeds x 8000 updates, possibly a little faster per update than O (section 3). At EXP-085's measured 7.9 s/update per worker with 4 workers,
  that is three batches of about 18 to 21 h, **about 2.5 days**.
- Search: 24 cells on 12 workers, depth 11 first (EXP-085: 3.6 to 4.2 h per depth-11 cell when 12
  run at once), **about 7 h**. Gate H about 4 h. Gate R about 30 min, before training.
- **Total about 3 to 3.5 days.** I will treat that as the earliest, since EXP-085's estimates ran
  short; the pre-flight's s/update gives the real figure before launch.
- **Crash plan:** EXP-085's. A crash costs at most 250 updates, the chain resumes every stage from
  its records and checkpoints, and a reboot is relaunched without counting as a crash. After a
  third crash the watcher stops and pushes.

## 12. What this does not answer

- Whether the gain, or the lack of one, comes from the target or from the smaller batch. At equal
  compute they cannot be separated with one arm; a third arm (one-move targets at batch 222) would
  separate them at about 2.5 more days. A positive result is still usable as a recipe.
- Whether three or more moves would do better. Three moves cost about 6x two.
- Whether a two-move target from the start of training (not from X16k) would differ.
- Why EXP-085's control lost the near band. D's margins at distances 7 and 8 are reported, which
  says whether D has the same problem, but not why C did.

## 13. Build notes for the plan

- Test the two-move target against a brute-force reference on hand-built states, including a
  state one move from solved (target 1), two moves from solved (target 2), and a state whose best
  grandchild is not reached through its best child.
- Mutation-test the backtrack exclusion and the "children are checked only for solved" rule: a
  target that also takes 1 + V'(child) must fail a test.
- Test that the default target depth reproduces EXP-084's golden pins byte for byte.
