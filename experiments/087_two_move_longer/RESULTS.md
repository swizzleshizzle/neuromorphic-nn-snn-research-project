# EXP-087 results: does two-move training keep paying, and how many random cubes does it solve?

**Verdict: TWO-MOVE TRAINING KEEPS PAYING.** All five gates passed and all three claims are
CONFIRMED. Claim 1 (the primary): at depth 11 the search with arm D's judge at 32,000 updates
(D32k) solves **0.3529 against 0.2988** for the same arm at 24,000 (D24k), +0.0542, ahead on
**12 of 12** seeds, **p 0.0002**. The guard did not trip; depth 9 went up (+0.0392, to 0.7925).
Re-running the aggregator on the VPS from the pulled records reproduces the laptop's verdict file
line for line.

**On uniformly random cubes with one 31-move budget, D32k solves 0.4838** (1161 of 2400). That is
the first direct measurement of the project's goal: a cube with no announced depth. D24k solves
0.4292 and EXP-085's O solves 0.3796 on the same cubes, so both random-cube contrasts confirm too
(Claims 2 and 3). By the spec, they print their own lines and never change the verdict.

| judge | depth 9 (J4V) | depth 11 (J4V) | random cubes, 31 moves | margin d7 | margin d8 | margin d9 | margin d10 | margin d11 |
|---|---|---|---|---|---|---|---|---|
| X16k (EXP-082, one move, 16,000) | 0.6200 | 0.2083 | | 0.8364 | 0.5663 | 0.1790 | 0.1495 | 0.1134 |
| O24k (EXP-085, one move, 24,000) | 0.6958 | 0.2587 | 0.3796 | 0.8281 | 0.6397 | 0.2557 | 0.1562 | 0.1050 |
| D24k (EXP-086, two moves, 24,000) | 0.7533 | 0.2988 | 0.4292 | 0.8548 | 0.6563 | 0.2390 | 0.1812 | 0.0934 |
| D at 28,000 | | | | 0.8498 | 0.6847 | 0.2907 | 0.1862 | 0.1350 |
| **D32k (two moves, 32,000)** | **0.7925** | **0.3529** | **0.4838** | 0.8481 | 0.7080 | 0.3257 | 0.1895 | 0.1350 |

The depth columns use EXP-075's held-out sets at the `2*depth + 3` budget. Margin columns are the
Gate L probe means (hit minus chance) at distances 7 to 11. X16k and O24k rows other than the
random cells are their experiments' tracked records, **reported, not claims**. The EXP-081 oracle
ceiling at depth 11 (a judge trained on true distances) is 0.4088.

Spec: `docs/superpowers/specs/2026-12-05-exp087-two-move-longer-random-cubes-design.md` (amended
section 13 before any number). Plan: `docs/superpowers/plans/2026-12-05-exp087-two-move-longer.md`.

## Gates

| gate | result |
|---|---|
| C (continuity: the copy equals EXP-086's arm D at update 24,000) | PASS on 12 of 12 seeds |
| R (reuse of EXP-086 arm D) | (train) PASS: seeds 1 and 9 replayed from update 23,751 to 24,000 with EXP-087's code are tensor-equal; (search) PASS: D24k's depth-9 seed-3 and depth-11 seed-1 cells re-run equal EXP-086's records. Ran before training (section 13) |
| S (random set uniform) | PASS: 2400 states, worst distance-band gap **0.0152** against a 0.03 bar, no repeats, no solved state, every record matches its set's sha256 and distances |
| H (cross-process determinism) | (a) search replay PASS (one depth-11 and one random D32k cell); (b) training replay PASS (seeds 6 and 3, 31,751 to 32,000) |
| T (arm trained) | D32k PASS, mean overall 0.4413; bar 0.13564 |

Gate S's bands, sampled against the full cube:

| distance | <=9 | 10 | 11 | 12 | >=13 |
|---|---|---|---|---|---|
| sampled (2400) | 0.1371 | 0.2592 | 0.3525 | 0.2242 | 0.0271 |
| cube (3,674,159) | 0.1414 | 0.2533 | 0.3677 | 0.2130 | 0.0246 |

## Claims

One-sided exact sign-flip over all 4096 flips, paired by seed (and, for the random cells, by
state: every judge in a seed sees the same 200 cubes and the same streams). Bar: mean at least
0.03 with p < 0.025.

| claim | contrast | mean | ahead | p | result |
|---|---|---|---|---|---|
| **1** (primary) | J4V-D32k minus J4V-D24k, depth 11 | **+0.0542** | 12 of 12 | **0.0002** | **CONFIRMED** |
| 2 | D32k minus D24k, random cubes | +0.0546 | 11 of 12 | 0.0007 | CONFIRMED |
| 3 | D24k minus O24k, random cubes | +0.0496 | 11 of 12 | 0.0022 | CONFIRMED |
| guard | J4V-D32k minus J4V-D24k, depth 9 (trips on a drop of 0.05) | +0.0392 | | drop p 0.9954 | not tripped |

### Per seed (solved of 200)

| seed | d9 D24k | d9 D32k | d11 D24k | d11 D32k | random O24k | random D24k | random D32k |
|---|---|---|---|---|---|---|---|
| 0 | 152 | 151 | 53 | 60 | 73 | 76 | 90 |
| 1 | 163 | 160 | 59 | 76 | 76 | 81 | 93 |
| 2 | 133 | 148 | 53 | 62 | 67 | 75 | 88 |
| 3 | 148 | 156 | 66 | 86 | 76 | 93 | 103 |
| 4 | 157 | 171 | 69 | 80 | 72 | 93 | 116 |
| 5 | 150 | 169 | 56 | 72 | 77 | 94 | 97 |
| 6 | 133 | 150 | 59 | 67 | 72 | 77 | 91 |
| 7 | 160 | 161 | 65 | 71 | 80 | 88 | **83** |
| 8 | 149 | 159 | 56 | 70 | 76 | 95 | 103 |
| 9 | 152 | 151 | 57 | 63 | **85** | **77** | 94 |
| 10 | 162 | 164 | 62 | 70 | 77 | 90 | 101 |
| 11 | 149 | 162 | 62 | 70 | 80 | 91 | 102 |

### Random cubes by true distance (reported; distance labels results only)

| judge | <=9 (n 329) | 10 (n 622) | 11 (n 846) | 12 (n 538) | >=13 (n 65) | pooled | mean steps solved | optimality |
|---|---|---|---|---|---|---|---|---|
| O24k | 0.7994 | 0.4164 | 0.2931 | 0.2286 | 0.2769 | 0.3796 | 13.37 | 0.7615 |
| D24k | 0.8359 | 0.4518 | 0.3463 | 0.3067 | 0.2462 | 0.4292 | 13.23 | 0.7755 |
| D32k | 0.8815 | 0.5354 | 0.4043 | 0.3290 | 0.2923 | 0.4838 | 13.45 | 0.7649 |

## What the run says

1. **Two-move training did not saturate by 24,000.** 8000 more updates bought +0.054 at depth 11,
   more than the +0.040 the first 8000 two-move updates bought over O in EXP-086, and every seed
   moved (smallest gain +0.03, seed 0). The paired depth-11 sd is **0.024**, so +0.054 sits at
   about 8 se. This is the opposite of EXP-082, where 4x the one-move budget moved depth 11 by
   +0.013. Depth 11 is now 0.3529 against the oracle ceiling's 0.4088: about 86% of the way there
   from experience alone.
2. **The far band moved this time.** EXP-086 found D's far-band margin no better than O's at
   24,000 (Claim 2 there refuted, -0.0011). Between 24,000 and 32,000 it rose: D32k minus D24k
   **+0.0456, p 0.0015** (reported, not a claim here). The distance-9 margin went 0.2390, 0.2907,
   0.3257 over the three legs, distance 11 0.0934 to 0.1350. Distance 10 barely moved
   (0.1812 to 0.1895) and distance 7 drifted down slightly (0.8548 to 0.8481) while depth 9
   solved more. So the spec's mechanism, ordering spreading outward with training, is visible
   now, a leg later than EXP-086 looked for it.
3. **The random-cube number is higher than the spec expected, and the budget is why.** Spec
   section 2 guessed D24k would solve "very roughly a third"; it solved 0.4292. Every random
   cube gets the depth-14 budget of 31 moves, so a distance-11 cube gets 6 more moves than in a
   depth-11 cell. D24k solves distance-11 random cubes at 0.3463 against 0.2988 in its depth-11
   cell. The states differ too (held-out set against a random draw), so this is a plausible
   reading, not a measured split. Shallow cubes are nearly always solved (0.88 at distance 9 or
   less) and the far tail is the hard part: 0.33 at distance 12, which is 21% of the cube.
4. **Solutions are long.** Solved random cubes take 13.45 moves on average and optimality is
   0.76, so a solved cube uses about a third more moves than the shortest path. The 31-move
   budget is generous enough that length does not decide success; ordering does.
5. **Two-move targets beat one-move on random cubes too (Claim 3).** D24k against O24k is +0.0496
   on random cubes, close to EXP-086's +0.040 at depth 11, so EXP-086's gain was not an artefact
   of the held-out depth sets. The target/batch confound from EXP-086 section 12 still stands:
   D differs from O in both target and batch size, and the batch-separation arm is on hold.
6. **What the random-cube rate does not answer.** Trained-on states were not excluded (spec
   section 2, my call at design time), so 0.4838 is the **deployment number**, what this trained
   solver does on a cube someone hands it, not a generalisation number. Training walks reach far
   into the cube, and separating seen from unseen states would need EXP-083's exact batch replay.
7. **Seed 7 on random cubes is the one D32k loss against D24k** (83 against 88), and seed 9 is the
   one O24k win against D24k (85 against 77). Neither seed is weak at depth 11.

## Other measurements (reported)

| | D24k (EXP-086) | D32k |
|---|---|---|
| s/update per process, 4 workers | 5.122 | 4.970 |
| loss_last (mean) | 0.7565 | 0.6761 |
| encoder drift | 27.267 | 29.679 |
| depth 11 optimality / mean steps / goal fired | 0.8112 / 13.58 / 0.0569 | 0.7812 / 14.11 / 0.0684 |
| depth 9 optimality / mean steps / goal fired | 0.9574 / 9.40 / 0.2475 | 0.9609 / 9.37 / 0.2707 |
| search wall per depth-11 cell (mean) | 11,138 s | 12,283 s |
| search wall per random cell (mean) | 12,759 s | 11,133 s |

D32k's depth-11 solves are slightly longer and less optimal than D24k's. It solves more of the
harder states, which pull the mean up; that is a reading, not a measured split.

## Rulings made during the run

- **The first launch stopped at the laptop's own test check** (2026-12-05 00:03): 6 failed, 103
  passed. All six were the VPS watcher tests, which need a Linux bash; Windows has a Git bash that
  cannot run their stubs. EXP-085's and EXP-086's ports of the same tests skip on Windows, and the
  EXP-087 port had dropped that condition. Fixed test-only in `38e71e7` (no experiment code
  changed, no record existed), relaunched 00:05. Every record carries `git_commit` 38e71e7.
- **The laptop dropped off the tailnet between 04:14 and 04:25 on Dec 7**, around when the chain
  wrote its verdict (04:24:10; the chain runs locally and finished). It was unreachable for about 9 hours and came back without a reboot
  (last boot Dec 4). Nothing was lost; the records were pulled after it returned.

## Cost

Spec section 11 estimated about 2 to 2.5 days. Actual: **launched 2026-12-05 00:05, verdict
2026-12-07 04:24 (laptop time), 2 days 4 h**. Training 34.7 h (three waves of 4 seeds at about
5 s/update), search 15.1 h (60 cells, 12 workers; a random cell took about 3 h under load against
the pre-flight's unloaded 8.9 s per state, which predicted about 30 min), Gate R (train) 20 min,
Gate R (search) 38 min, pre-flight 4 min, Gate S 50 s, Gate H (a) 64 min, Gate H (b) 26 min.

## Provenance

- Machine: SwizzlesDuo laptop (Intel Ultra 9 185H, 31.4 GB), CPU, torch 2.13.0+cpu (checked by
  the chain), 4 training and 12 search workers, spawn start method.
- Every record carries `git_commit` 38e71e7 and `device` cpu.
- Seeds 0 to 11; 200 states per search cell. Fixed-depth cells use EXP-075's held-out sets and
  streams. Random sets: `random.Random(87_000_000 + seed).sample` over the sorted 3,674,160
  states without the solved one; each set's sha256 is in `exp087_randset_s<seed>.json`.
- The reference D24k is EXP-086's tracked records (`6d50934`); O24k is EXP-085 arm O's tracked
  final judge (`8ce5a4a`).
- Tracked: every JSON record in `outputs/` and each seed's final `arm_D/judge_X_s*/judge.pt` and
  `state.json`. Snapshots, optimizer state and the target network (`jt.pt`, `opt.pt`,
  `snap_u31751`) stay on the laptop.
- Regenerate the verdict from the tracked records (needs EXP-086's, EXP-085's and EXP-082's
  tracked records):
  `PYTHONPATH=src .venv/bin/python experiments/087_two_move_longer/aggregate.py`
- Re-run the chain (laptop, repo root):
  `powershell -ExecutionPolicy Bypass -File experiments/087_two_move_longer/chain087.ps1`
