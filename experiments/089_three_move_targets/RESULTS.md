# EXP-089 results: do three-move targets move depth 11 where two-move targets stopped?

The aggregator's verdict line, verbatim:

```
VERDICT: THREE-MOVE TARGETS DO NOT MOVE DEPTH 11  (D3-40k on never-seen cubes 0.4400)
```

All gates passed (C, R, V, H, T). **Claim 1 (the primary) is refuted:** at depth 11 the
three-move judge at 40,000 updates (D3-40k) solves **0.3529 against 0.3658** for EXP-088's
two-move D40k, -0.0129, ahead on 3 of 12 seeds (3 ties), p 0.8672, drop p 0.1523. Neither the
gain nor the loss row is reached. Claims 2 and 3 are refuted too: random cubes **0.4817 against
0.5112** (-0.0296, ahead on 3 of 12, drop p 0.0242, reported) and never-seen cubes **0.4400
against 0.4408** (-0.0008, 5 of 12). The depth-9 guard read -0.0304 (ahead on 1 of 12, drop
p 0.0015), below the guard's -0.05 trip line, so it did not trip.

**The sharper reading: 8000 three-move updates left the judge where it started.** Against
EXP-087's D32k, the shared 32,000-update starting point, D3-40k is **+0.0000 at depth 11**
(0.3529 both, 5 of 12, p 0.52), **+0.0021 at depth 9** and **-0.0021 on random cubes**. Two-move
training over the same span and the same judge evaluations bought +0.0129, +0.0325 and +0.0275.
These D32k contrasts are reported, not claims.

Re-running the aggregator on the VPS from the pulled records reproduces the laptop's verdict file
line for line (apart from PowerShell's trailing blank line), and the 12 tracked judges hash equal
to the laptop's.

| judge | depth 9 (J4V) | depth 11 (J4V) | random cubes, 31 moves | U (never seen) | K (seen) | margin d7 | margin d8 | margin d9 | margin d10 | margin d11 |
|---|---|---|---|---|---|---|---|---|---|---|
| X16k (EXP-082, one move) | 0.6200 | 0.2083 | | | | | | | | |
| O24k (EXP-085, one move) | 0.6958 | 0.2587 | 0.3796 | | | | | | | |
| D24k (EXP-086, two moves) | 0.7533 | 0.2988 | 0.4292 | | | | | | | |
| D32k (EXP-087, two moves) | 0.7925 | 0.3529 | 0.4838 | | | 0.8481 | 0.7080 | 0.3257 | 0.1895 | 0.1350 |
| D40k (EXP-088, two moves) | 0.8250 | 0.3658 | 0.5112 | 0.4408 | 0.4888 | 0.8464 | 0.7247 | 0.3340 | 0.1929 | 0.1234 |
| **D3-40k (three moves from 32,000)** | **0.7946** | **0.3529** | **0.4817** | **0.4400** | **0.4729** | 0.8531 | 0.6980 | 0.3324 | 0.2095 | 0.1484 |

Depth columns use EXP-075's held-out sets at the `2*depth + 3` budget; random, U and K cells use
31 moves and EXP-088's sets. Margin columns are the Gate L probe means (hit minus chance). Rows
other than D3-40k are their experiments' tracked records, **reported, not claims**; D40k's
depth-11 and U cells were re-run here by Gate R and Gate H and matched.

Spec: `docs/superpowers/specs/2026-12-15-exp089-three-move-targets-design.md` (amended
2026-12-15, before any number). Plan: `docs/superpowers/plans/2026-12-15-exp089-three-move-targets.md`.

## Gates

| gate | result |
|---|---|
| C (continuity: the start equals EXP-087's arm D at 32,000 and the tracked files) | PASS on 12 of 12 seeds |
| R (reuse of EXP-088's D40k) | (train) PASS: seeds 1 and 9 replayed 39,751 to 40,000 at depth 2, batch 222, with EXP-089's code are tensor-equal to EXP-088's judges; (search) PASS: D40k's depth-11 seed-6 cell (76 solved) and U seed-8 cell equal EXP-088's records |
| V (D3's walk stream is a prefix of D's and holds no never-seen cube) | before training PASS on 12 of 12 (prefix and D's end both match, 0 U hits); at 40,000 PASS (D3's own `state.json`) |
| H (reproducibility) | (a) PASS: D3-40k's depth-11 seed-1 cell (85 solved) and U seed-9 cell re-run equal; (b) PASS: seeds 1 and 3 replayed 39,751 to 40,000 at depth 3, batch 50, are tensor-equal |
| T (trained) | D3-40k PASS, mean overall margin 0.4483; bar 0.13564 |

## Claims

One-sided exact sign-flip over all 4096 flips, paired by seed (and by state, since both judges
search the same sets). Each claim: mean at least 0.03 with p < 0.025.

| claim | contrast | mean | paired sd | ahead | p (gain) | drop p | result |
|---|---|---|---|---|---|---|---|
| **1** (primary) | J4V-D3-40k minus J4V-D40k, depth 11 | **-0.0129** | 0.0393 | 3 of 12 (3 ties) | 0.8672 | 0.1523 | **REFUTED** |
| 2 | D3-40k minus D40k, random cubes | -0.0296 | 0.0438 | 3 of 12 | 0.9800 | 0.0242 | REFUTED |
| 3 | D3-40k minus D40k, never-seen cubes (U) | -0.0008 | 0.0425 | 5 of 12 | 0.5420 | | REFUTED |
| guard | J4V-D3-40k minus J4V-D40k, depth 9 (trips at -0.05 or below with drop p < 0.025) | -0.0304 | 0.0241 | 1 of 12 | | 0.0015 | not tripped |
| reported | D3-40k minus D40k, K (seen) | -0.0158 | 0.0585 | 4 of 12 | | 0.1887 | |
| reported | D3-40k minus D32k, depth 11 | +0.0000 | 0.0353 | 5 of 12 | 0.5181 | 0.5181 | |
| reported | D3-40k minus D32k, depth 9 | +0.0021 | 0.0402 | 7 of 12 | 0.4441 | 0.5837 | |
| reported | D3-40k minus D32k, random cubes | -0.0021 | 0.0671 | 6 of 12 | 0.5518 | 0.4658 | |

**Power was close to the spec's assumption.** Section 7 took EXP-088's paired depth-11 sd of
0.0353; this run's is 0.0393, se 0.0113 at n = 12. Claim 1's -0.0129 is -1.1 se. A three-move
gain of EXP-087's size (+0.054, 4.8 se) is ruled out; a gain of 0.03 would sit 3.8 se above the
measured mean. Claim 2's drop (p 0.0242) and the depth-9 drop (p 0.0015) are significant losses
below the 0.03 and 0.05 bars respectively; neither is a verdict row, by the spec.

### Per seed (solved of 200)

| seed | d9 D40k | d9 D3 | d11 D40k | d11 D3 | rand D40k | rand D3 | U D40k | U D3 | K D40k | K D3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 166 | 159 | 59 | 59 | 100 | 103 | 88 | 84 | 100 | 109 |
| 1 | 171 | 168 | 73 | 85 | 103 | 110 | 92 | 94 | 97 | 99 |
| 2 | 159 | 152 | 61 | 65 | 90 | 82 | 80 | 76 | 97 | 85 |
| 3 | 161 | 159 | 79 | 72 | 114 | 106 | 85 | 89 | 108 | 98 |
| 4 | 164 | 155 | 79 | 75 | 117 | 109 | 103 | 88 | 123 | 110 |
| 5 | 168 | 161 | 69 | 69 | 100 | 81 | 78 | 72 | 80 | 78 |
| 6 | 167 | 153 | 76 | 69 | 105 | 96 | 81 | 76 | 99 | 78 |
| 7 | 166 | 160 | 80 | 79 | 95 | 93 | 97 | 104 | 102 | 97 |
| 8 | 161 | 150 | 66 | 68 | 96 | 90 | 72 | 70 | 80 | 83 |
| 9 | 167 | 163 | 74 | 74 | 104 | 113 | 87 | 107 | 93 | 116 |
| 10 | 171 | 163 | 78 | 67 | 106 | 92 | 103 | 102 | 110 | 99 |
| 11 | 159 | 164 | 84 | 65 | 97 | 81 | 92 | 94 | 84 | 83 |

### By true distance (reported; distance labels results only)

| set, judge | 9 | 10 | 11 | 12 | 13 | pooled | mean steps solved | optimality |
|---|---|---|---|---|---|---|---|---|
| U (never seen), D40k (n 240/636/924/540/60) | 0.7708 | 0.4796 | 0.3994 | 0.3389 | 0.2667 | 0.4408 | | |
| U (never seen), D3-40k | 0.7208 | 0.4717 | 0.4340 | 0.3019 | 0.3167 | 0.4400 | 14.18 | 0.7480 |
| K (seen), D40k | 0.8292 | 0.5881 | 0.4405 | 0.3241 | 0.3000 | 0.4888 | | |
| K (seen), D3-40k | 0.8000 | 0.5236 | 0.4459 | 0.3407 | 0.2333 | 0.4729 | 13.70 | 0.7750 |

| random cubes, judge | 8 (n 82) | 9 (n 219) | 10 (n 622) | 11 (n 846) | 12 (n 538) | 13 (n 65) | pooled | mean steps solved | optimality |
|---|---|---|---|---|---|---|---|---|---|
| D40k | 0.9634 | 0.8767 | 0.5611 | 0.4350 | 0.3569 | 0.2923 | 0.5112 | | |
| D3-40k | 0.9512 | 0.8128 | 0.5402 | 0.4031 | 0.3327 | 0.2462 | 0.4817 | 13.06 | 0.7907 |

Distances 5 to 7 (n 28) are solved by both judges every time.

## What the run says

1. **Three-move targets did not restart depth 11, and did not hold two-move's pace either.**
   At equal judge evaluations (D3: 120 endpoints x batch 50 = 6000 per update; D: 27 x 222 =
   5994), two-move training from 32,000 to 40,000 bought +0.013 at depth 11, +0.033 at depth 9
   and +0.028 on random cubes. Three-move training over the same span bought 0.000, +0.002 and
   -0.002. Against D40k it lost on every measure, significantly at depth 9 (1 of 12 seeds ahead)
   and on random cubes; at depth 11 and on never-seen cubes it is level within noise.
2. **The likely reason is states, not targets, and the run cannot separate them.** Gate V's
   replay counts the distinct states each arm trained on from 32,000 to 40,000: **276,636 for D3
   against 951,912 for D** (mean of 12), 3.4 times fewer, because batch 50 replaced batch 222.
   Spec section 12 named this confound before the run ("target against batch size ... on
   hold"). The near band, where two-move training was still improving, is where D3 fell behind
   most (distance 9 on random cubes 0.8128 against 0.8767), which fits fewer states better than
   it fits a worse target, but no arm here varies one without the other.
3. **The far band moved slightly in the judge, not in the search.** The distance-11 margin rose
   to 0.1484 against D40k's 0.1234 and D32k's 0.1350, and the distance-10 margin to 0.2095; the
   far-band difference D3 minus D is +0.0133, p 0.1528. That is the direction a longer target
   should push, but it is unresolved and it did not convert into solves at depth 11 (0.3529).
   Reported, not a claim.
4. **Never seen against seen, for D3-40k: +0.0329, p 0.0295**, against D40k's +0.0479, p 0.0027.
   The gap narrowed because K fell (0.4888 to 0.4729), not because U rose (0.4408 to 0.4400). By
   distance, D3-40k's U is higher than D40k's at 11 (0.4340 against 0.3994) and 13 and lower at
   9, 10 and 12. Reported per-band reads, not claims.
5. **Solutions are slightly more efficient.** Random-cube optimality 0.7907 against D40k's
   0.7808, depth-11 optimality 0.7939 against 0.7875, depth-11 mean steps 13.87 against 13.98.
   Small, and paired with fewer solves, so read as solving the easier part of the same set.

## Other measurements (reported)

| | D40k (EXP-088) | D3-40k |
|---|---|---|
| s/update per process, 4 workers (mean over the run) | 4.860 | 5.230 (pre-flight 4.022) |
| loss_last (mean) | 0.8155 | 0.9669 |
| encoder drift | 31.878 | 30.883 |
| depth 11 optimality / mean steps | 0.7875 / 13.98 | 0.7939 / 13.87 |
| depth 9 optimality / mean steps | 0.9592 / 9.38 | 0.9572 / 9.41 |
| search wall per cell (mean) | | d9 2,970 s; d11 7,678 s; random 9,235 s; U 8,770 s; K 7,980 s |

`loss_last` is the last batch's loss, one batch per seed, and the three-move target is a
different quantity from the two-move one, so the two are not comparable; reported, not read.
Training speed swung between about 4.2 and 9 s per update during the run (the first wave's 32,000
to 37,751 leg averaged 6.0 s); the pre-flight's 7.5 s stop is a launch check only and was not
re-applied mid-run.

## Rulings and events during the run

- **No reboot.** The laptop's last boot stayed at 2026-12-11 09:17 throughout; one 3-minute
  network drop on 2026-12-15 (laptop unreachable, then back with the same boot time and the same
  workers) did not touch the run.
- The guard's trip line is -0.05 (spec section 7), so the -0.0304 depth-9 drop with p 0.0015
  prints "not tripped" and the verdict falls to "DO NOT MOVE DEPTH 11" by section 8's last row.
  Checked against the spec after the verdict printed; the aggregator was not edited.

## Cost

Spec section 11 estimated about 2.3 days. Actual: **launched 2026-12-14 23:45, verdict
2026-12-17 04:39 (laptop time), 2 days 5 h**, with no time lost to reboots. Test check 1 min,
Gate C 5 s, Gate R (train) 21 min, Gate V 9 min, pre-flight 8 min, Gate R (search) 73 min,
training 38.6 h wall (three waves of 4), Gate V at 40,000 36 s, search 10.4 h wall (60 cells, 12
workers), Gate H (a) 92 min, Gate H (b) 32 min.

## Provenance

- Machine: SwizzlesDuo laptop (Intel Ultra 9 185H, 31.4 GB), CPU, torch 2.13.0+cpu, 4 training
  and 12 search workers, spawn start method.
- Every EXP-089 record (106) carries `git_commit` 1849d43.
- Seeds 0 to 11; 200 states per search cell. Fixed-depth cells use EXP-075's held-out sets and
  streams; random cells use EXP-087's sets; U and K use EXP-088's sets (`exp088_sets_s<seed>.json`).
- The reference D40k is EXP-088's tracked records and final judges (`25e6052`); D3 starts from
  EXP-087's tracked arm-D judges at 32,000 (`33c7570`).
- Tracked: every JSON record in `outputs/` and each seed's final `arm_D3/judge_X_s*/judge.pt`
  and `state.json`. Snapshots, optimizer state and the target network (`jt.pt`, `opt.pt`,
  `snap_u39751`) stay on the laptop.
- Regenerate the verdict from the tracked records (needs EXP-088's, EXP-087's, EXP-086's,
  EXP-085's and EXP-082's tracked records):
  `PYTHONPATH=src .venv/bin/python experiments/089_three_move_targets/aggregate.py`
- Re-run the chain (laptop, repo root):
  `powershell -ExecutionPolicy Bypass -File experiments/089_three_move_targets/chain089.ps1`
