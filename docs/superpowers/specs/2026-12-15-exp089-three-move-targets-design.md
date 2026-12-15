# EXP-089 design: do three-move targets move depth 11 where two-move targets stopped?

Status: approved by Michael in chat 2026-12-15 ("yea approved, build it"). Michael chose
three-move targets in chat on 2026-12-15 ("let's do three-move targets"), from the options listed
after EXP-088, and then "just write the spec". Every design choice below that is not a quote from
Michael is marked as my call. Amended 2026-12-15, after approval and before any number exists, in
three places marked "Amended": the exactness test (section 2), Gate V's timing (section 6) and two
verdict rows (section 8).

## 1. The question

EXP-086 replaced the one-move value-iteration target with a two-move one (the judge is evaluated
only on grandchildren, so a state at distance d learns from the judge's values at d-2, not d-1).
It paid: depth 11 0.2587 (one move, O24k) to 0.2988 (D24k), then 0.3529 at 32,000 (EXP-087). EXP-088
then found the depth-11 gain flattened: D40k 0.3658 against D32k 0.3529 (+0.013, 5 of 12, p 0.12),
while random cubes still rose (0.4838 to 0.5112) and the far-band margin did not move.

The same pattern appeared once before: one-move training flattened at depth 11 (EXP-082, 4x budget
for +0.013) and a longer target unstuck it. **This experiment asks whether a target that looks
three moves ahead moves depth 11 again, from the same starting point and at the same compute as
two-move training.**

Distance-to-solved stays an instrument only: the target is built from the simulator and the frozen
judge, never from the BFS table.

## 2. The target

For a state s that is not solved, with children c_a, grandchildren c_ab and great-grandchildren
c_abc (no move ever undoes the move before it):

```
y3(s) = min over a of  1                                                  if c_a is solved
                       1 + min over b of  1                               if c_ab is solved
                                          1 + min over c of  1            if c_abc is solved
                                                             1 + V'(c_abc) otherwise
y3(solved) = 0
```

- **Measured 2026-12-15 on a 20-move scramble:** the non-backtracking three-move sequences reach
  **126 distinct states**, of which **6 are children of s** (three quarter turns of one face equal
  one turn the other way). **Those 6 are left out (my call):** evaluating V' on a child is exactly
  the d-1 guess the longer target exists to remove, and EXP-086's two-move target never evaluates
  a child either. The judge is evaluated on **120 great-grandchildren per state**, deduplicated
  within the state, never across the batch, as EXP-086.
- Children and grandchildren are checked only for being solved, never evaluated by the judge.
- In `value_iteration` this is `target_depth=3` beside the existing 1 and 2. **With 1 or 2, every
  existing run stays byte-identical** (EXP-084's golden pins, EXP-086 to EXP-088's tests).
- **Exactness near solved, as a test (my call):** for any state within 3 moves of solved, y3 equals
  the true distance whatever non-negative value V' returns (a solved node is reached before V' is
  read). The test uses the BFS table as a test instrument only, with a V' that returns large
  non-negative garbage. **Amended:** the draft said "whatever V' returns", which is false for a
  negative V': the min also takes 3 + V' at other endpoints, and a negative value undercuts the
  solved path.

## 3. Design: one new arm against EXP-088's D40k

**Arm D3** continues EXP-087's arm D from its update-32,000 state (all four checkpoint files, the
same start EXP-088's D40k used) to **40,000** with every setting unchanged except two:

| | D40k (EXP-088, the control) | **D3-40k** |
|---|---|---|
| target, updates 32,000 to 40,000 | two moves (27 evaluations per state) | **three moves (120 per state)** |
| batch | 222 states | **50 states** |

- **Compute matched (my call), as EXP-086 matched D to O.** D evaluates 222 x 27 = 5994 states per
  update; D3 evaluates 50 x 120 = 6000. Equal target evaluations, not equal wall clock. Keeping
  batch 222 would cost about 4.5x per update, about a week of training, and EXP-086's reason holds:
  for a solver, the question is which target is better at equal compute.
- **The cost of that choice, stated now:** D3 differs from D in target **and** batch size, and with
  a smaller batch it also draws fewer training states (50 x 8000 = 400,000 walk states against
  D's 1.78 million over the same leg). A null or a win is "three-move targets at batch 50 against
  two-move at batch 222". This is EXP-086's target/batch confound again, now larger (222 to 50).
  The batch-separation arm that would split it stays on hold.
- **The control is D40k, reused, not retrained (my call)**, EXP-086 to EXP-088's pattern. Its
  records `exp088_J4V-D40k_{d9,d11,rand,U,K}_s<seed>.json` and final judges are tracked (`25e6052`).
- **Pairing:** D3 and D40k start from the same copied checkpoint (judge, target network, optimizer
  state, walk RNG state, encoding stream) and are searched on the same states with the same streams.
- Every other setting is D's: walks of length 1 to 30 (D's schedule reached 30 at 20,000),
  sync_every 100, probe_every 250, draws 1, readout `wide`, hidden 512, Adam head 1e-3 and encoder
  1e-4, the same exclusion set plus the seed's probe set.
- **Legs (my call):** a record at **40,000** and a full checkpoint snapshot at **39,751** (Gate H (b)
  replays the last 249 updates, as EXP-088). **No
  midpoint judge:** EXP-088's 36,000 midpoint was inside the noise (+0.0008, sd 0.050) and cost
  24 cells.

### Never-seen cubes carry over exactly

EXP-088's U sets hold states in no D training batch from update 0 to 40,000. D3's walks come from
the same `random.Random` stream, which nothing else draws from, and from 32,000 on the walk length
is constant (30), so the batch size only changes where update boundaries fall: **D3's 400,000 walk
states are exactly the first 400,000 of D's 1.78 million** over the leg. So every U state is also
never seen by D3, and every K state (seen by 32,000) is seen by D3. Gate V checks this rather than
assuming it.

## 4. Inputs

- EXP-087's arm D on the laptop: `experiments/087_two_move_longer/outputs/arm_D/judge_X_s<seed>/`
  (all four files at 32,000). Copied into EXP-089's folder; EXP-087's and EXP-088's folders are
  never written.
- EXP-088's D snapshots `arm_D/judge_X_s<seed>/snap_u39751/` on the laptop (Gate R).
- EXP-088's tracked records and judges (`25e6052`): D40k search records for d9, d11, rand, U and
  K, `exp088_sets_s<seed>.json` (U and K, their sha256 and EXP-088's replayed random state at
  40,000), and EXP-087's random sets.
- Code: `experiments/089_three_move_targets/`, reusing EXP-088's drivers (cells, sets replay, Gate
  V, search) the way EXP-088 reused EXP-087's. One change under `src/`: `target_depth=3` in
  `value_iteration`.
- The laptop holds EXP-088's records untracked and they are now tracked, so the launch step moves
  them aside, pulls and compares (0 differing required), as before, never touching `jt.pt`,
  `opt.pt` or `snap_u39751/`.

## 5. Machine

The laptop CPU, as EXP-088: 4 training workers, 12 search workers, spawn, torch 2.13.0+cpu checked
by the chain, the timer-driven VPS watcher with its reboot relaunch. The desktop is still waiting
on its memory test (#30) and is not used.

## 6. Gates

- **Gate C** (continuity, voiding). Per seed: D3's start `judge.pt` and `state.json` equal
  EXP-087's tracked files at 32,000, and `jt.pt` and `opt.pt` equal the laptop's EXP-087 files
  (EXP-088's Gate C, retargeted).
- **Gate R** (reuse, voiding). Train part: 2 seeds of D replayed from EXP-088's update-39,751
  snapshot to 40,000 with EXP-089's code at target depth 2 and batch 222, **tensor-equal** to
  EXP-088's tracked final `judge.pt`. Search part: one D40k depth-11 cell and one D40k U cell re-run
  with EXP-089's code must equal EXP-088's records exactly. Both before training. Label
  **VOID (REFERENCE NOT REPRODUCED)**.
- **Gate V** (the never-seen sets still hold, voiding). Per seed: replaying D's walk
  stream from the update-32,000 random state for 8000 updates of 50 gives exactly D3's
  `state.json` random state at 40,000, and the replayed 400,000 states are a prefix of D's leg
  (as a sequence; D's own replay of the leg must end at EXP-088's `replay_state_u40000`). No U
  state appears in D3's replayed batches. Label **VOID (REPLAY NOT THE TRAINING STREAM)**.
  **Amended:** the walks do not depend on the model, so the replay, the prefix check and the U
  check run as a chain stage **before training**, starting from the update-32,000 random state in
  the tracked `state.json` (Gate C proves the start is that file; EXP-088's Gate V proved a replay
  from update 0 reaches it), and store the predicted random state at 40,000. After training only
  the `state.json` comparison remains. A broken prefix argument then stops the chain before 35 h
  of training, not after.
- **Gate T** (trained): D3-40k's mean overall margin above **0.13564**.
- **Gate H** (reproducibility, voiding). (a) One D3-40k depth-11 cell and one D3-40k U cell re-run
  must match exactly. (b) 2 seeds of D3 replayed from 39,751 to 40,000, tensor-equal. Label
  **VOID (NOT REPRODUCIBLE)**.
- **Record checks:** `n_updates` 40,000, target depth 3 and batch 50 on every D3 training record,
  budget 31 on every random, U and K record, `set_sha256` matching EXP-088's sets, device `cpu`,
  one `git_commit` across EXP-089.

## 7. Claims

One-sided exact sign-flip over all 4096 flips, paired by seed and by state. Search cell as EXP-088,
unchanged except for the judge: J4V, mode C, k 4, goal check at 4, no-revisit; depth cells on
EXP-075's held-out sets at `2*depth + 3`; random, U and K at 31 moves; 200 states per cell.

| claim | contrast | CONFIRMED when |
|---|---|---|
| **1** (primary) | J4V-D3-40k minus J4V-D40k, **depth-11** success | p < 0.025 and mean >= 0.03; smaller mean with p < 0.025 is CONFIRMED (SMALL) |
| 2 | D3-40k minus D40k, **random cubes** | same bar |
| 3 | D3-40k minus D40k, **never-seen cubes (U)** | same bar |
| guard | J4V-D3-40k minus J4V-D40k, depth 9 | trips when the mean is at or below -0.05 with a drop p < 0.025 |

**Power, from EXP-088's measurement, not the spec before it.** EXP-088's paired depth-11 sd was
**0.0353** (D40k against D32k), so the se at n = 12 is about 0.010. A true gain of 0.03 reaches
p < 0.025 about 84% of the time and clears the 0.03 mean bar about half the time; a true gain of
0.054 (EXP-087's) resolves nearly always. 200 states per cell is kept (my call): more states would
need the control re-searched too, and EXP-088's D40k records are the reference.

## 8. Verdicts (in the aggregator)

| condition | VERDICT |
|---|---|
| Gate C failed on any seed | VOID |
| Gate R failed | VOID (REFERENCE NOT REPRODUCED) |
| Gate V failed | VOID (REPLAY NOT THE TRAINING STREAM) |
| Gate H failed | VOID (NOT REPRODUCIBLE) |
| Gate T failed | UNRESOLVED (ARM UNTRAINED) |
| Claim 1 CONFIRMED or CONFIRMED (SMALL), and the guard tripped | THREE-MOVE TARGETS PAY AT DEPTH 11, COST DEPTH 9 |
| Claim 1 CONFIRMED | THREE-MOVE TARGETS PAY AT DEPTH 11 |
| Claim 1 CONFIRMED (SMALL) | THREE-MOVE TARGETS PAY, BY LESS THAN 0.03 |
| Claim 1 mean >= +0.03 with p >= 0.025 | UNRESOLVED (GAIN BELOW RESOLUTION) |
| Claim 1 mean <= -0.03 with a drop p < 0.025 | THREE-MOVE TARGETS LOSE AT DEPTH 11 |
| Claim 1 drop p < 0.025 (mean above -0.03) | THREE-MOVE TARGETS LOSE AT DEPTH 11, BY LESS THAN 0.03 |
| Claim 1 mean <= -0.03 with a drop p >= 0.025 | UNRESOLVED (LOSS BELOW RESOLUTION) |
| otherwise, the guard tripped | THREE-MOVE TARGETS COST DEPTH 9 |
| otherwise | THREE-MOVE TARGETS DO NOT MOVE DEPTH 11 |

The LOSE row is new (my call): this is a head-to-head against a working arm, so a significant loss
is a result of its own and must not print as "do not move". **Amended:** the draft's table still
printed "DO NOT MOVE" for a significant loss smaller than 0.03 (likely at se 0.010) and for a mean
at or below -0.03 without significance, whose positive mirror is UNRESOLVED. The two rows above
close both holes, mirroring the gain side. Claims 2 and 3 print their own lines
and change no verdict. Every verdict line prints D3-40k's U rate beside it.

## 9. Reported, never confirmations

- D3-40k on K (seen) and K minus U, by distance, beside EXP-088's D40k gap (0.048).
- Random cubes, U and K by true distance; mean steps and optimality of solved states.
- Depth 9 and 11 for D3-40k against D40k, D32k, D24k, O24k and X16k.
- Margins at distances 7 to 11 at 40,000 for D3 against D's; far band D3 minus D, with p.
- Distinct states D3 trained on from 32,000 to 40,000, against D's.
- Training loss, encoder drift, s/update, search wall time per cell.

## 10. Pre-flight

The target is new, so its cost is unmeasured. The pre-flight runs **one seed of D3 for 100 updates
from the 32,000 start, with 3 other D3 seeds alongside** (4 processes, the training load) and
records s/update. Expected about 4.8 s (equal evaluations; the gradient pass shrinks). **If it is
above 7.5 s per update (training over about 2 days), the chain stops and asks Michael** before
training (my call). The pre-flight's updates are thrown away; training starts from the copied
checkpoint.

## 11. Cost and schedule

- Gate R: train part about 20 min, search part about 3.5 h (one depth-11 and one U cell).
- Pre-flight: about 15 min.
- Training: 12 seeds x 8000 updates at 4 workers, three waves, **about 35 h** if the pre-flight
  matches D's 4.8 s.
- Gate V: minutes (replay only; the BFS table is not needed).
- Search: 12 cells each of D3-40k depth 9, depth 11, random, U and K = **60 cells**, 5 waves of 12,
  **about 13 h** (EXP-088: depth 9 about 1.1 h, the others about 3 h).
- Gate H: about 1.5 h.
- **Total about 2.3 days.** A reboot mid-training loses at most one checkpoint interval per seed;
  mid-search it loses the wave in progress (EXP-088 lost about 14 h to two reboots).

## 12. What this does not answer

- **Target against batch size:** D3 differs from D in both (section 3). On hold.
- **Whether three-move targets would beat two-move from the start** (from X16k, say): this only
  asks whether they restart progress where two-move flattened.
- **Whether four or more moves would help further:** a four-move target is about 500 evaluations
  per state, batch about 12 at equal compute.
- **Memory against difficulty** in the seen/never-seen gap: unchanged from EXP-088.

## 13. Build notes for the plan

- `three_move_targets` beside `two_move_targets`, same shape: per-state dedup, the 6 child-equal
  endpoints dropped, one batched judge call per draw. Tests to write first: exactness within 3
  moves with a garbage V'; the 6 child endpoints are never evaluated (a V' that records its
  inputs); 120 evaluations per non-solved state on a fixed scramble; a state with a solved child
  gets 1; target depths 1 and 2 byte-identical to before.
- Gate V's replay starts from the update-32,000 random state in the tracked `state.json`
  (EXP-088's `sets.replay` has no start-state argument and always begins at update 0); only the
  batch changes. A test: a replay at batch 222 must NOT match D3's end state (the gate can fail).
- Everything else is EXP-088's chain with the arm, the legs and the cell list changed.
