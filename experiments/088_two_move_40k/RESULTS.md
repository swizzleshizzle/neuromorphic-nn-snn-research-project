# EXP-088 results: does two-move training still pay to 40,000, and does it solve cubes it never trained on?

The aggregator's two lines, verbatim:

```
VERDICT: TWO-MOVE GAIN SATURATES BY 32,000  (D40k on never-seen cubes 0.4408)
GENERALISATION: SEEN CUBES EASIER, BY LESS THAN 0.05  (D40k on never-seen cubes 0.4408)
```

All gates passed (C, V, R, S, H, T). **"Saturates" is the depth-11 verdict, and it is an
unresolved gain, not a measured zero.** Claim 1 (the primary): at depth 11 the judge at 40,000
updates (D40k) solves **0.3658 against 0.3529** for D32k, +0.0129, ahead on 5 of 12 seeds,
p 0.1213, REFUTED by the 0.03 bar. On the other two measures training kept paying a little:
**random cubes rose from 0.4838 to 0.5112** (+0.0275, 10 of 12, p 0.0117, Claim 2 CONFIRMED
(SMALL), which by the spec prints its own line and does not change the verdict), and **depth 9
rose +0.0325** to 0.8250 (the guard, reported, not a claim). The 36,000 midpoint sits at
0.3538 on depth 11, level with D32k.

**On cubes no training batch ever contained, D40k solves 0.4408** (1058 of 2400), against
**0.4888 on cubes it did train on**, drawn at the same distances (Claim 3, +0.0479, 11 of 12,
p 0.0027). That gap misses the 0.05 bar by 0.0021, about 5 solves in 2400, so it is CONFIRMED
(SMALL). The sets are matched on distance only, so the gap mixes memory with whatever else makes
a state hard for a random walk to reach (spec section 2).

Re-running the aggregator on the VPS from the pulled records reproduces the laptop's verdict file
line for line, and the 24 tracked judges hash equal to the laptop's.

| judge | depth 9 (J4V) | depth 11 (J4V) | random cubes, 31 moves | U (never seen) | K (seen) | margin d7 | margin d8 | margin d9 | margin d10 | margin d11 |
|---|---|---|---|---|---|---|---|---|---|---|
| X16k (EXP-082, one move) | 0.6200 | 0.2083 | | | | | | | | |
| O24k (EXP-085, one move) | 0.6958 | 0.2587 | 0.3796 | | | | | | | |
| D24k (EXP-086, two moves) | 0.7533 | 0.2988 | 0.4292 | | | | | | | |
| D32k (EXP-087) | 0.7925 | 0.3529 | 0.4838 | | | 0.8481 | 0.7080 | 0.3257 | 0.1895 | 0.1350 |
| D36k | | 0.3538 | 0.5021 | | | 0.8498 | 0.7113 | 0.3024 | 0.1995 | 0.1250 |
| **D40k** | **0.8250** | **0.3658** | **0.5112** | **0.4408** | **0.4888** | 0.8464 | 0.7247 | 0.3340 | 0.1929 | 0.1234 |

Depth columns use EXP-075's held-out sets at the `2*depth + 3` budget; random, U and K cells use
31 moves. Margin columns are the Gate L probe means (hit minus chance). Rows above D36k are their
experiments' tracked records, **reported, not claims**. U and K cover distances 9 to 13 only (no
never-seen state exists at 8 or less), so **U is comparable to K, not to the random-cube rate**,
which includes the easy near band.

Spec: `docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md` (amended
2026-12-08, before any number). Plan: `docs/superpowers/plans/2026-12-08-exp088-two-move-40k.md`.

## Gates

| gate | result |
|---|---|
| C (continuity: the start equals EXP-087's arm D at 32,000 and the tracked files) | PASS on 12 of 12 seeds |
| V (the replayed walk stream is the training stream) | before training PASS at 4000, 16,000, 24,000 and 32,000 on every seed; at 40,000 PASS on 12 of 12 (D40k's own `state.json`) |
| R (reuse of EXP-087 arm D) | (train) PASS: seeds 1 and 3 replayed 31,751 to 32,000 with EXP-088's code are tensor-equal to the tracked judges; (search) PASS: D32k's depth-11 seed-1 cell (76 solved) and random seed-9 cell (94) equal EXP-087's records |
| S (sets) | PASS on 12 of 12: exact quotas (20/53/77/45/5 at distances 9 to 13), no repeats, no U-K overlap, no solved, excluded or probe state, every U state unseen by 40,000 and every K state seen by 32,000; the pre-flight rebuilt seed 0 in a fresh process with the same sha256; every search record matches its set's sha256 |
| H (reproducibility) | (a) PASS: D40k's depth-11 seed-6 and U seed-3 cells re-run equal; (b) PASS: seeds 1 and 9 replayed 39,751 to 40,000 are tensor-equal |
| T (trained) | D40k PASS, mean overall margin 0.4443; bar 0.13564 |

## Claims

One-sided exact sign-flip over all 4096 flips, paired by seed (and by state where the judges share
a set). Claims 1 and 2: mean at least 0.03 with p < 0.025; Claim 3: mean at least 0.05.

| claim | contrast | mean | paired sd | ahead | p | result |
|---|---|---|---|---|---|---|
| **1** (primary) | J4V-D40k minus J4V-D32k, depth 11 | **+0.0129** | 0.0353 | 5 of 12 | **0.1213** | **REFUTED** |
| 2 | D40k minus D32k, random cubes | +0.0275 | 0.0341 | 10 of 12 | 0.0117 | CONFIRMED (SMALL) |
| 3 | D40k on K minus D40k on U | +0.0479 | 0.0440 | 11 of 12 | 0.0027 | CONFIRMED (SMALL) |
| guard | J4V-D40k minus J4V-D32k, depth 9 (trips on a drop of 0.05) | +0.0325 | | | drop p 0.9919 | not tripped |
| reported | D36k minus D32k, depth 11 | +0.0008 | 0.0496 | | 0.4895 | |
| reported | D36k minus D32k, random cubes | +0.0183 | | | 0.0903 | |

**Realised power was lower than the spec assumed.** Section 6 took EXP-087's paired depth-11 sd
of 0.024; this run's is **0.0353**, so the se at n = 12 is 0.0102 and a true gain of 0.03 sits at
about 2.9 se, reaching p < 0.025 about 84% of the time rather than "nearly always" (and
clearing the 0.03 mean bar only about half the time). Claim 1's +0.0129 is
1.3 se. So the run rules out a gain of the size EXP-087 saw (+0.054, which would be 5.3 se here)
but cannot tell a gain of about 0.01 to 0.02 from none. The D36k contrast is noisier still
(sd 0.0496), so the three points (32k, 36k, 40k) say the depth-11 curve flattened, not its shape.

### Per seed (solved of 200)

| seed | d9 D32k | d9 D40k | d11 D32k | d11 D36k | d11 D40k | rand D32k | rand D36k | rand D40k | U D40k | K D40k |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 151 | 166 | 60 | 63 | 59 | 90 | 98 | 100 | 88 | 100 |
| 1 | 160 | 171 | 76 | 64 | 73 | 93 | 95 | 103 | 92 | 97 |
| 2 | 148 | 159 | 62 | 67 | 61 | 88 | 93 | 90 | 80 | 97 |
| 3 | 156 | 161 | 86 | 74 | 79 | 103 | 104 | 114 | 85 | 108 |
| 4 | 171 | 164 | 80 | 72 | 79 | 116 | 120 | 117 | 103 | 123 |
| 5 | 169 | 168 | 72 | 60 | 69 | 97 | 92 | 100 | 78 | 80 |
| 6 | 150 | 167 | 67 | 71 | 76 | 91 | 96 | 105 | 81 | 99 |
| 7 | 161 | 166 | 71 | 80 | 80 | 83 | 106 | 95 | 97 | 102 |
| 8 | 159 | 161 | 70 | 67 | 66 | 103 | 92 | 96 | 72 | 80 |
| 9 | 151 | 167 | 63 | 81 | 74 | 94 | 97 | 104 | 87 | 93 |
| 10 | 164 | 171 | 70 | 81 | 78 | 101 | 113 | 106 | 103 | 110 |
| 11 | 162 | 159 | 70 | 69 | 84 | 102 | 99 | 97 | 92 | 84 |

### By true distance (reported; distance labels results only)

| set, judge | 9 | 10 | 11 | 12 | 13 | pooled | mean steps solved | optimality |
|---|---|---|---|---|---|---|---|---|
| U (never seen), D40k (n 240/636/924/540/60) | 0.7708 | 0.4796 | 0.3994 | 0.3389 | 0.2667 | 0.4408 | 14.41 | 0.7325 |
| K (seen), D40k (same n) | 0.8292 | 0.5881 | 0.4405 | 0.3241 | 0.3000 | 0.4888 | 14.01 | 0.7532 |

| random cubes, judge | <=9 (n 329) | 10 (n 622) | 11 (n 846) | 12 (n 538) | >=13 (n 65) | pooled | mean steps solved | optimality |
|---|---|---|---|---|---|---|---|---|
| D32k (EXP-087) | 0.8815 | 0.5354 | 0.4043 | 0.3290 | 0.2923 | 0.4838 | 13.45 | 0.7649 |
| D36k | 0.8784 | 0.5579 | 0.4433 | 0.3216 | 0.3231 | 0.5021 | 13.79 | 0.7471 |
| D40k | 0.9088 | 0.5611 | 0.4350 | 0.3569 | 0.2923 | 0.5112 | 13.24 | 0.7808 |

## What the run says

1. **Depth 11 stopped moving at the resolution this run has.** 8000 more two-move updates bought
   +0.013 at depth 11, against +0.054 for the previous 8000 (EXP-087), and only 5 of 12 seeds
   moved up. D36k is level with D32k (+0.0008). The far-band margin is flat too (D40k minus
   D32k +0.0000, p 0.52), and the distance-11 margin drifted down (0.1350, 0.1250, 0.1234). In
   EXP-087 the far band was what moved; here it did not, which fits the depth-11 result.
2. **The near cube kept improving.** Depth 9 rose to 0.8250 (+0.0325) and random cubes to 0.5112
   (+0.0275, confirmed small). On random cubes the gain is spread evenly, +0.026 to +0.031 in
   every band from 9 or less to 12, with 13 or more unchanged; at distance 11 D36k was higher
   than D40k. These are reported per-band reads, not claims. Random cubes at distance 11 gained
   +0.031 while depth-11 cells gained +0.013; the states and budgets differ (31 moves against
   25), so that is not a contradiction the run can resolve.
3. **The never-seen number is the headline: 0.4408.** On cubes 9 to 13 moves from solved that no
   training batch ever contained, the solver solves 44%. Cubes it trained on at the same
   distances: 49%. The gap is concentrated at distances 9 and 10 (+0.058 and +0.109); at 11 it
   is +0.041 and at 12 it reverses (-0.015). Whatever separates seen from unseen states matters
   most where the judge is already good, and very little where it is weakest.
4. **The random-cube seen/never-seen split is not the generalisation gap.** EXP-087's random cubes
   labelled after the fact give D40k 0.5636 on seen (n 1540) against 0.4174 on never seen
   (n 860), a 0.146 gap, three times the matched K-minus-U gap. The unseen random cubes are all
   far from solved, so most of that gap is distance. Only the distance-matched U and K sets
   answer the question, and they say 0.048. (D32k's split by 32,000: 0.5571 against 0.3925.)
5. **What the U-K gap means is unchanged from the spec.** It is "cubes it trained on are easier
   for this judge", mixing memory with state difficulty: a state no random walk of up to 30
   moves reached in about 2.3 million draws may simply have fewer short paths leading to it.
   Section 11's difference-in-differences design would separate them; it was not run.
6. **Coverage is higher than the spec's estimate.** By 40,000 updates the batches contain a mean
   of 2,316,506 distinct states per seed (2,317,898 on seed 0), leaving about 1.36 million never
   seen, not the 1.48 million the spec quoted. Never-seen states by distance on seed 0: 38 at 8,
   24,727 at 9, 228,804 at 10, 638,630 at 11, 404,333 at 12, 58,657 at 13, 201 at 14. By
   32,000: 1,991,790 seen (mean).
7. **Solutions got slightly more efficient.** Random-cube optimality rose from 0.7649 to 0.7808
   and mean steps fell from 13.45 to 13.24; depth 11 optimality 0.7812 to 0.7875.

## Other measurements (reported)

| | D32k (EXP-087) | D40k |
|---|---|---|
| s/update per process, 4 workers | 4.970 | 4.829 |
| loss_last (mean) | 0.6761 | 0.8155 (0.6813 at 36,000) |
| encoder drift | 29.679 | 31.878 |
| depth 11 optimality / mean steps | 0.7812 / 14.11 | 0.7875 / 13.98 |
| depth 9 optimality / mean steps / goal fired | 0.9609 / 9.37 / 0.2707 | 0.9592 / 9.38 / 0.2902 |
| search wall per cell (mean) | | d9 3,950 s; d11 9,854 s (D36k 10,437); random 11,858 s (D36k 10,436); U 10,980 s; K 10,451 s |

`loss_last` is the last batch's loss, one batch per seed, so it is noisy; the rise is reported,
not read.

## Rulings and events during the run

- **The laptop rebooted twice.** Both were reboots, not crashes, and both times the chain was
  relaunched and every finished stage skipped itself.
  - **First, 2026-12-09 09:35 laptop time, during training.** The laptop was unreachable from
    about 09:30 until Michael brought it back; the chain was relaunched at 20:19. Seeds 0 to 3
    (the first training wave) resumed from their update-35,001 checkpoints; seeds 4 to 11 had not
    started. About 11 h lost.
  - **Second, 2026-12-11 09:17, during the search** with 24 of 84 cells done. The VPS watcher
    relaunched at 09:26 and the search resumed at 09:42 with 60 cells. The 12 cells in progress
    were lost (search cells are not resumable, EXP-087 section 13), about 3 h.
- **What the gates cover about the resume.** Gate V at 40,000 shows every seed's walk stream ended
  exactly where the replay says, so the resumed seeds trained on the same batches as an
  uninterrupted run, and the U and K sets are valid for them. Gate H (b) shows checkpoint resume
  is tensor-equal over 39,751 to 40,000, and Gate R (train) the same over 31,751 to 32,000. No
  gate replays the 35,001 resume itself; it uses the same checkpoint path those two gates test.
- After each relaunch the chain re-ran its test check (126 passed, 6 skipped), Gate R (train)
  (equal True) and the pre-flight (launch_ok True); records already written were not redone.

## Cost

Spec section 10 estimated about 2.6 days. Actual: **launched 2026-12-09 01:47, verdict 2026-12-12
00:01 (laptop time), 2 days 22 h**, of which about 14 h went to the two reboots. Gate R (train)
30 min, sets and Gate V 35 min, pre-flight 9 min, Gate R (search) 1.6 h, training 44.4 h wall
(including about 11 h offline), search 21.5 h wall (84 cells, 12 workers, including the lost
wave), Gate H (a) 67 min, Gate H (b) 22 min.

## Provenance

- Machine: SwizzlesDuo laptop (Intel Ultra 9 185H, 31.4 GB), CPU, torch 2.13.0+cpu, 4 training
  and 12 search workers, spawn start method.
- Every EXP-088 record (142) carries `git_commit` 335f59f and `device` cpu.
- Seeds 0 to 11; 200 states per search cell. Fixed-depth cells use EXP-075's held-out sets and
  streams; random cells use EXP-087's sets (`exp087_randset_s<seed>.json`). U and K are drawn
  from the replayed walk stream with `random.Random(88_000_000 + 1000 * distance + seed)` (U) and
  `88_500_000 + ...` (K); each set's sha256 is in `exp088_sets_s<seed>.json`.
- The reference D32k is EXP-087's tracked records and final judges (`33c7570`).
- Tracked: every JSON record in `outputs/`, each seed's final `arm_D/judge_X_s*/judge.pt` and
  `state.json`, and the D36k judges `arm_D36k/judge_X_s*/judge.pt` and `state.json` (searched
  here, so tracked for re-evaluation). Snapshots, optimizer state and the target network
  (`jt.pt`, `opt.pt`, `snap_u39751`) stay on the laptop.
- Regenerate the verdict from the tracked records (needs EXP-087's, EXP-086's, EXP-085's and
  EXP-082's tracked records):
  `PYTHONPATH=src .venv/bin/python experiments/088_two_move_40k/aggregate.py`
- Re-run the chain (laptop, repo root):
  `powershell -ExecutionPolicy Bypass -File experiments/088_two_move_40k/chain088.ps1`
