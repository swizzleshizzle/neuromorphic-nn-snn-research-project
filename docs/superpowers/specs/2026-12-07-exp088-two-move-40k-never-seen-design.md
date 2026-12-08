# EXP-088 design: does two-move training still pay to 40,000, and does it solve cubes it never trained on?

Status: draft, 2026-12-07. Michael chose "option 1 with the never-seen cubes" in chat on
2026-12-07, from the options listed after EXP-087: continue arm D from 32,000 to 40,000 updates,
scored at 36,000 and 40,000 on depth 11 and random cubes, and add random cubes the judge never
trained on. Every design choice below that is not a quote from Michael is marked as my call.

## 1. The question

EXP-087 confirmed that two-move training keeps paying: depth 11 rose from 0.2988 at 24,000 updates
to **0.3529** at 32,000 (+0.054, 12 of 12, p 0.0002), and the 32,000-update judge (D32k) solves
**0.4838** of uniformly random cubes at a 31-move budget. The second 8000 updates bought more than
the first. Two questions follow:

1. **Where does it stop paying?** Continue D from 32,000 to **40,000** (D40k) and score it, and the
   36,000 midpoint (D36k), on depth 11 and random cubes against D32k, paired by seed. Three points
   (32k, 36k, 40k) give the shape of the curve, not only its slope.
2. **Is the random-cube rate generalisation or memory?** EXP-087's random cubes included states
   the training walks visited. Here the judge is also scored on **cubes no training batch ever
   contained**, and on **cubes it did train on**, drawn at the same distances, so the two rates
   can be compared directly.

Distance-to-solved stays an instrument only: it draws and labels the sets and is never a model
input.

## 2. Design

**Arm D40k** continues EXP-087's arm D from its update-32,000 state (all four checkpoint files) to
**40,000** with every setting unchanged: two-move targets, batch 222, walks of length 1 to 30,
sync_every 100, probe_every 250, draws 1, readout `wide`, hidden 512, the same exclusion set (EXP-075's
exclusion set plus the seed's probe states, as EXP-085 to EXP-087 train with). Legs (my call): a
record **and a judge snapshot at 36,000** (D36k is searched), a full checkpoint snapshot at
**39,751** (Gate H (b)), a record at **40,000**.

**The reference is D32k, reused, not retrained** (EXP-086's and EXP-087's pattern). Its records
`exp087_J4V-D32k_{d9,d11,rand}_s<seed>.json` and final judges are tracked (`33c7570`).

**Random cubes:** EXP-087's sets, unchanged (`exp087_randset_s<seed>.json`, 200 per seed, the
31-move budget). D36k and D40k run on them; D32k's records are reused, so every random contrast is
paired by seed and by state.

### Never-seen and seen sets (new)

The training walks come from one `random.Random(seed)` that nothing else draws from, and the walks
do not depend on the model. So every state any training batch will ever contain, **including the
8000 updates of this run**, can be computed before training by replaying the walk stream (EXP-083's
method). Checked 2026-12-07 on seed 0: replaying the walks alone, with the probe states excluded,
from EXP-086's update-24,000 random state reproduces EXP-087's update-32,000 random state exactly.

Measured on seed 0 (replay from update 0, 2026-12-07): by 40,000 updates the batches contain about
**2.2 million distinct states**, leaving about **1.48 million never seen**. Almost all of those are
far from solved: about 29,000 at distance 9, 255,000 at 10, 693,000 at 11, 436,000 at 12, 62,000 at
13, and essentially none at 8 or less (45 states). Training has covered the near cube completely.

Per seed, two sets of **200 states**, fixed before training (my calls):

- **U (never seen):** states that appear in **no training batch from update 0 to 40,000**, are not
  in the exclusion set or the probe, and are not solved. Never seen by D32k, D36k or D40k.
- **K (seen):** states that appear in **at least one training batch by update 32,000** (so seen by
  all three judges), are not in the exclusion set or the probe.
- **Both use the same distance quotas:** distances 9 to 13 in proportion to the cube's counts
  (largest remainder): **20 at 9, 53 at 10, 77 at 11, 45 at 12, 5 at 13**. Within a distance, states
  are drawn uniformly by a fixed RNG (`88_000_000 + 1000 * distance + seed` for U,
  `88_500_000 + 1000 * distance + seed` for K), from the sorted candidates (EXP-083's `pick`).
  Distance 8 or less is left out because no unseen states exist there; distance 14 is left out
  because it has 204 states in the whole cube.
- "Trained on" means **appeared as a batch state**, the states that get a gradient. The two-move
  target also evaluates each batch state's 27 grandchildren through the frozen target network;
  those are not counted as seen (they never get a gradient).
- Budget 31 moves, as the random cubes. Search cell otherwise EXP-087's: J4V, mode C, k 4, goal
  check at 4, no-revisit.

Judges on U and K: **D40k only** (Claim 3). D32k's split is reported for free from EXP-087's random
cubes, labelled after the fact as seen or never seen by update 32,000 (section 8).

**What a U-versus-K gap means** (stated now, before any number): the sets are matched on distance,
not on everything else. A state that no random walk of up to 30 moves reached in 2.2 million
draws may be harder for reasons other than memory (fewer short paths lead to it). So a gap is
"cubes it trained on are easier for this judge", which mixes memory and difficulty. **The U rate
itself is the headline:** what the solver does on a cube it has never seen.

## 3. Inputs

- EXP-087's arm D on the laptop: `experiments/087_two_move_longer/outputs/arm_D/judge_X_s<seed>/`
  (all four files at 32,000) and `snap_u31751/`. Copied into EXP-088's folder; EXP-087's folders are
  never written.
- EXP-087's tracked records: `exp087_D_u32000_s<seed>.json`, `exp087_J4V-D32k_{d9,d11,rand}`,
  `exp087_randset_s<seed>.json`, final `judge.pt` and `state.json`.
- EXP-086's tracked `state.json` at 24,000 and EXP-082's and EXP-075's tracked `state.json` (Gate V).
- Code: `experiments/088_two_move_40k/`, reusing EXP-087's drivers and EXP-083's replay and pick.
  No change to `src/` is expected.

## 4. Machine

The laptop CPU, as EXP-087: 4 training workers, 12 search workers, spawn, torch 2.13.0+cpu checked
by the chain, the timer-driven VPS watcher. The sets stage holds the full BFS table and a replayed
seen set per seed (about 1.5 GB per process measured on the VPS), so it runs at **4 workers** (my
call). The laptop holds EXP-087's records untracked and they are now tracked (`33c7570`), so the
launch step moves them aside, pulls and compares (0 differing required), as before.

## 5. Gates

- **Gate C** (continuity, voiding). Per seed: D40k's start `judge.pt` and `state.json` equal
  EXP-087's tracked files, `jt.pt` and `opt.pt` equal the laptop's EXP-087 files, update 32,000.
- **Gate V** (replay, voiding; EXP-083's gate). Per seed, the replayed walk stream's random state
  equals the tracked `state.json` at **4000** (EXP-075), **16,000** (EXP-082), **24,000** (EXP-086)
  and **32,000** (EXP-087) before training, and D40k's own `state.json` at **40,000** after training.
  The sets are built from the replay, so a replay that is not the training stream voids the
  never-seen claim. Label **VOID (REPLAY NOT THE TRAINING STREAM)**. (EXP-075 to EXP-082 trained
  without the probe excluded; the replay uses each stage's own exclusion set.)
- **Gate R** (reuse, voiding). Train part: 2 seeds of D replayed from EXP-087's update-31,751
  snapshot to 32,000 with EXP-088's code, **tensor-equal** to the tracked final `judge.pt`. Search
  part: one D32k depth-11 cell and one D32k random cell re-run must equal EXP-087's records
  exactly. Both run before training. Label **VOID (REFERENCE NOT REPRODUCED)**.
- **Gate S** (sets, voiding). Every U and K set has exactly the quotas above (true distance per
  state), no repeats, no U-K overlap, no solved state, no state in the exclusion set or probe;
  every U state absent from the replayed seen set at 40,000 and every K state present in it at
  32,000. Each set's sha256 is recorded and every search record must match its set. A second
  build of seed 0 in a fresh process must give the same sha256 (the pre-flight). Label
  **VOID (SETS WRONG)**.
- **Gate T** (trained): D40k's mean overall margin above **0.13564**.
- **Gate H** (reproducibility, voiding). (a) One D40k depth-11 cell and one D40k U cell re-run
  must match exactly. (b) 2 seeds of D40k replayed from 39,751 to 40,000, tensor-equal. Label
  **VOID (NOT REPRODUCIBLE)**.
- **Record checks:** `n_updates` 40,000 (or 36,000 on D36k records), target depth 2, batch 222,
  budget 31 on every random, U and K record, device `cpu`, one `git_commit` across EXP-088.

## 6. Claims

One-sided exact sign-flip over all 4096 flips, paired by seed (and by state wherever the judges
share a set).

| claim | contrast | CONFIRMED when |
|---|---|---|
| **1** (primary) | J4V-D40k minus J4V-D32k, **depth-11** success | p < 0.025 and mean >= 0.03; smaller mean with p < 0.025 is CONFIRMED (SMALL) |
| 2 | D40k minus D32k, **random-cube** success | same bar |
| 3 | D40k on **K (seen)** minus D40k on **U (never seen)** | p < 0.025 and mean >= **0.05**; smaller mean with p < 0.025 is CONFIRMED (SMALL) |
| guard | J4V-D40k minus J4V-D32k, depth 9 | trips when the mean is at or below -0.05 with a drop p < 0.025 |

D36k against D32k at depth 11 and on random cubes is **reported** with its p-values, never a claim
(my call): it shapes the curve, and a third claim on the same arm would only spend alpha.

**Power.** EXP-087's paired depth-11 sd was **0.024** (D32k against D24k) and the random-cube sd
0.035. At those, a true gain of 0.03 resolves nearly always on Claim 1 and usually on Claim 2.
Claim 3 compares two different sets of 200 states, so it does not get the per-state pairing: the
binomial sd of a 200-state rate near 0.4 is 0.035, so the difference of two independent sets has
an sd near 0.049 per seed before seed effects cancel, about **0.014** at n = 12. The bar of 0.05 is
about 3.5 se and resolves nearly always if true; a true gap of 0.03 resolves about half the time,
which is why the bar is 0.05 and not 0.03 (my call).

## 7. Verdicts (in the aggregator)

The main verdict, one line, as EXP-087's:

| condition | VERDICT |
|---|---|
| Gate C failed on any seed | VOID |
| Gate V failed | VOID (REPLAY NOT THE TRAINING STREAM) |
| Gate R failed | VOID (REFERENCE NOT REPRODUCED) |
| Gate S failed | VOID (SETS WRONG) |
| Gate H failed | VOID (NOT REPRODUCIBLE) |
| Gate T failed | UNRESOLVED (ARM UNTRAINED) |
| Claim 1 CONFIRMED and the guard tripped | TWO-MOVE TRAINING STILL PAYS AT DEPTH 11, COSTS DEPTH 9 |
| Claim 1 CONFIRMED | TWO-MOVE TRAINING STILL PAYS AT 40,000 |
| Claim 1 CONFIRMED (SMALL) | TWO-MOVE TRAINING STILL PAYS, BY LESS THAN 0.03 |
| Claim 1 mean >= +0.03 with p >= 0.025 | UNRESOLVED (GAIN BELOW RESOLUTION) |
| otherwise, the guard tripped | MORE TWO-MOVE TRAINING COSTS DEPTH 9 |
| otherwise | TWO-MOVE GAIN SATURATES BY 32,000 |

A second line, **GENERALISATION**, from Claim 3 (in the aggregator, so the band is a verdict, per
the gate-calibration rule), printed only when no gate voided:

| condition | GENERALISATION |
|---|---|
| Claim 3 CONFIRMED | SEEN CUBES EASIER BY 0.05 OR MORE |
| Claim 3 CONFIRMED (SMALL) | SEEN CUBES EASIER, BY LESS THAN 0.05 |
| Claim 3 mean >= 0.05 with p >= 0.025 | UNRESOLVED (GAP BELOW RESOLUTION) |
| otherwise | NO SEEN/UNSEEN GAP OF 0.05 |

Unlike EXP-087, **CONFIRMED (SMALL) gets its own row** instead of falling through (my call, from the builder check): this run asks where the gain stops, and a significant gain under 0.03 printed as "saturates" would answer the wrong way. If the guard trips with Claim 1 CONFIRMED (SMALL), the verdict is **TWO-MOVE TRAINING STILL PAYS AT DEPTH 11, COSTS DEPTH 9** (amended 2026-12-08, before any number exists: two rows carry "COSTS DEPTH 9"; a gain that resolves at depth 11, however small, is a gain, so the row that names it applies). GENERALISATION is not printed when Gate T fails. Both lines print the D40k U rate beside them. Claim 2 prints its own line and changes neither.

## 8. Reported, never confirmations

- D40k and D36k on random cubes, pooled and by true distance; D40k on U and K, pooled and by
  distance; mean steps and optimality of solved states.
- **D32k and D40k on EXP-087's random cubes split by seen or never seen** (by 32,000 and by 40,000
  respectively), by distance. Free: the records already hold per-state outcomes.
- D36k against D32k, depth 11 and random cubes, with p.
- Depth 9 and 11 for D40k against D32k, D24k, O24k and X16k.
- Margins at distances 7 to 11 at 32,000, 36,000 and 40,000; far band D40k minus D32k.
- Coverage per seed: distinct states seen by 32,000 and by 40,000, and unseen counts by distance.
- Training loss, encoder drift, s/update, search wall time per cell.

## 9. Pre-flight

No timing pre-flight: EXP-087 measured every cell type under load (random cell about 3 h, depth-11
about 3.4 h, depth-9 about 1.4 h). The pre-flight rebuilds seed 0's U and K in a fresh process and
checks the sha256 (Gate S's determinism part). If it differs, the chain stops before training.

## 10. Cost and schedule

- Sets and Gate V: 12 seeds at 4 workers, about **1 h** (one seed took 14 min on the VPS).
- Gate R: train part 20 min, search part about 3.5 h (one depth-11 and one random cell in
  parallel).
- Training: 12 seeds x 8000 updates, about **35 h** (EXP-087's 34.7 h).
- Search: 12 cells each of D36k depth 11, D36k random, D40k depth 9, depth 11, random, U and K =
  **84 cells**, 7 waves of 12 at about 3 h, **about 21 h**.
- Gate H: about 1.5 h.
- **Total about 2.6 days.** Laptop time only; a restart during the search loses the wave in
  progress (search cells are not resumable, EXP-087 section 13).
- Crash plan: EXP-087's.

## 11. What this does not answer

- **Why** unseen cubes are harder, if they are: memory and state difficulty are not separated
  (section 2). A difference-in-differences design (states first seen between 32,000 and 40,000,
  scored by D32k and D40k) would separate them; not run here (my call, it adds 24 cells).
- **Whether one-move training would also keep paying**, and **target versus batch size**: still
  open, on hold.
- **Cubes 8 or fewer moves from solved that were never seen**: none exist after 40,000 updates.
- **Whether a longer budget or a deeper search would help**: 31 moves and the 4-move tree are fixed.

## 12. Build notes for the plan

- Reuse EXP-083's `replay` and `pick`, generalised to a per-update batch and walk-length schedule
  and per-stage exclusion sets: updates 0 to 16,000 at batch 1000, walk length 14, EXP-075's
  exclusion set; 16,000 to 40,000 at batch 222 for D (EXP-086's schedule: 14 rising to 30 by
  20,000), exclusion plus probe. Gate V checks the random state at every stage boundary.
- The replayed seen sets are large; hold them as Python sets of state tuples inside one process
  per seed and never write them to disk. Record only counts and the chosen sets.
- Test the set builder against the properties that catch real bugs: a U state planted into the
  replay's seen set must fail Gate S; a K state outside it must fail; quotas off by one must fail;
  the same seed in a fresh process gives the same sha; a replay with the probe exclusion dropped
  must fail Gate V at 24,000 (the mistake made while checking this design).
- The sets stage also records, for each of EXP-087's 200 random states per seed, whether it was seen by 32,000 and by 40,000 (the seen sets are never written to disk, so the split in section 8 needs these flags), plus the coverage counts.
- D36k needs a judge snapshot at 36,000 that the search can load; the legs reuse EXP-087's
  `train_to` and `_snapshot`.
- Every new search record keeps EXP-087's field set, with `set` taking "fixed", "random", "U" or
  "K".
