# EXP-091 results: does a larger batch keep paying for the two-move judge?

The aggregator's verdict line, verbatim:

```
VERDICT: NO RESOLVED GAIN FROM A LARGER BATCH
```

All gates passed (C, R, H, T). On random cubes, the primary measure, batch 444 solves **0.5142**
against batch 222's **0.5112**: **+0.0029**, ahead on 6 of 12 seeds, behind on 4, tied on 2,
p 0.4082. The bar was +0.02 at p < 0.025. This is an unresolved result, not proof of no effect: a
true gain of exactly 0.02 would sit 1.6 standard errors above what was measured.

**One secondary claim held.** Depth 11 rose to **0.3950** from 0.3658 (+0.0292, 9 of 12, p 0.0190),
which clears its pre-registered bar. It does not move the verdict, and two things argue for caution:
p 0.0190 would not survive a correction for three claims (0.0083), and random cubes at true distance
11 show no matching rise (0.4243 against 0.4350, 846 cubes).

Re-running the aggregator on the VPS from the pulled records reproduces the laptop's verdict file
line for line (27 of 27), and the 12 tracked D444 judges hash equal to the laptop's.

| judge | target, batch | depth 9 (J4V) | depth 11 (J4V) | random cubes, 31 moves | margin d7 | margin d8 | margin d9 | margin d10 | margin d11 |
|---|---|---|---|---|---|---|---|---|---|
| D32k (EXP-087) | two moves, 222 | 0.7925 | 0.3529 | 0.4838 | 0.8481 | 0.7080 | 0.3257 | 0.1895 | 0.1350 |
| D2s-40k (EXP-090) | two moves, 50 | 0.7825 | 0.3387 | 0.4567 | 0.8431 | 0.7063 | 0.3190 | 0.2079 | 0.1400 |
| D40k (EXP-088) | two moves, 222 | 0.8250 | 0.3658 | 0.5112 | 0.8464 | 0.7247 | 0.3340 | 0.1929 | 0.1234 |
| **D444-40k (this run)** | **two moves, 444** | **0.8292** | **0.3950** | **0.5142** | 0.8414 | 0.7413 | 0.3307 | 0.1945 | 0.1484 |

All 40k judges continue EXP-087's arm D from its tracked 32,000-update judges. Depth columns use
EXP-075's held-out sets at the `2*depth + 3` budget; random cells use 31 moves and EXP-087's sets.
Margin columns are the Gate L probe means (hit minus chance). Other rows are their experiments'
tracked records.

Spec: `docs/superpowers/specs/2026-12-22-exp091-larger-batch-design.md`. Plan:
`docs/superpowers/plans/2026-12-22-exp091-larger-batch.md`.

## Gates

| gate | result |
|---|---|
| C (continuity: the start equals EXP-087's arm D at 32,000) | PASS on 12 of 12 seeds |
| R (reuse of D40k) | (train) PASS: D seeds 7 and 9 replayed 39,751 to 40,000 at depth 2, batch 222, with EXP-091's code are tensor-equal to EXP-088's judges; (search) PASS: D40k depth-9 seed 8 (161 solved) and random seed 2 (90) equal their records |
| H (reproducibility) | (a) PASS: D444-40k random seed 1 (106 solved) re-run equal; (b) PASS: seeds 6 and 8 replayed 39,751 to 40,000 are tensor-equal |
| T (trained) | PASS, mean overall margin 0.4513; bar 0.13564 |

## Claims

One-sided exact sign-flip over all 4096 flips, paired by seed (and by state, since both judges
search the same sets). A claim HOLDS at mean >= 0.02 with p < 0.025.

| claim | contrast, D444-40k minus D40k | mean | paired sd | ahead | p | result |
|---|---|---|---|---|---|---|
| **1** (primary, decides the verdict) | random cubes | **+0.0029** | 0.0373 | 6 of 12 | 0.4082 | **does not hold** |
| 2 | depth 11 | +0.0292 | 0.0416 | 9 of 12 | 0.0190 | HOLDS |
| 3 | depth 9 | +0.0042 | 0.0189 | 6 of 12 | 0.2598 | does not hold |

**Power:** the spec assumed a random-cube paired sd of 0.0354; it was 0.0373 (se 0.0108). The gain
the spec extrapolated from EXP-090 by log(batch), +0.026, sits 2.1 se above the measured mean, so the
run speaks against it. A gain of 0.02 or less is not excluded.

### Reported (never confirmations): did the judge move from its 32,000 start?

| measure | batch 444, D444-40k minus D32k | batch 222, D40k minus D32k |
|---|---|---|
| random cubes | +0.0304 (9 of 12, p 0.0588) | +0.0275 (10 of 12, p 0.0117) |
| depth 11 | +0.0421 (10 of 12, p 0.0029) | +0.0129 (5 of 12, p 0.1213) |
| depth 9 | +0.0367 (9 of 12, p 0.0042) | +0.0325 (9 of 12, p 0.0098) |

Far band, D444-40k minus D40k: +0.0078, p 0.1577.

### Per seed (solved of 200)

| seed | d9 D40k | d9 D444 | d11 D40k | d11 D444 | rand D40k | rand D444 |
|---|---|---|---|---|---|---|
| 0 | 166 | 165 | 59 | 72 | 100 | 96 |
| 1 | 171 | 171 | 73 | 87 | 103 | 106 |
| 2 | 159 | 162 | 61 | 72 | 90 | 85 |
| 3 | 161 | 165 | 79 | 79 | 114 | 111 |
| 4 | 164 | 169 | 79 | 86 | 117 | 118 |
| 5 | 168 | 165 | 69 | 75 | 100 | 100 |
| 6 | 167 | 159 | 76 | 83 | 105 | 106 |
| 7 | 166 | 169 | 80 | 71 | 95 | 100 |
| 8 | 161 | 165 | 66 | 82 | 96 | 96 |
| 9 | 167 | 171 | 74 | 82 | 104 | 119 |
| 10 | 171 | 170 | 78 | 85 | 106 | 115 |
| 11 | 159 | 159 | 84 | 74 | 97 | 82 |

### Random cubes by true distance (reported; distance labels results only)

| judge | 5 (n 1) | 6 (n 3) | 7 (n 24) | 8 (n 82) | 9 (n 219) | 10 (n 622) | 11 (n 846) | 12 (n 538) | 13 (n 65) | pooled |
|---|---|---|---|---|---|---|---|---|---|---|
| D40k | 1.0000 | 1.0000 | 1.0000 | 0.9634 | 0.8767 | 0.5611 | 0.4350 | 0.3569 | 0.2923 | 0.5112 |
| D444-40k | 1.0000 | 1.0000 | 1.0000 | 0.9390 | 0.8858 | 0.5884 | 0.4243 | 0.3569 | 0.2769 | 0.5142 |

## What the run says

1. **On random cubes, doubling the batch from 222 to 444 bought nothing we can resolve**, at twice
   the judge evaluations per update. From batch 50 to 222 the same 8000 updates bought +0.0546.
   The batch lever pays much less above 222, and may not pay at all.
2. **Depth 11 is the exception, and it is not settled.** Batch 444 moved depth 11 by +0.0421 from the
   32,000 start, where batch 222 moved it +0.0129. The claim held, but see the cautions above: a
   replication would be needed before building on it.
3. **The judge still learns.** D444 gained on D32k at both fixed depths, so this is not a dead arm.
   It gained about what D40k gained, except at depth 11.
4. **Doubling the batch did not double the distinct states.** D444 trained on 1,566,463 distinct
   states (mean of 12) against D's 951,912: 1.65 times, not the roughly 2 times the spec expected. The run
   cannot separate distinct states from gradient noise, since batch sets both.

The spec's section 7 said in advance that this row leaves the next stage to Michael, with
three-move targets at batch 222 (#32 option 1) still open.

## Other measurements (reported)

| | D40k (EXP-088) | D444-40k |
|---|---|---|
| encoder drift | 31.878 | 32.486 |
| loss_last (mean) | 0.8155 | 0.6954 |
| random optimality / mean steps | 0.7808 / 13.22 | 0.7862 / 13.13 |
| depth 11 optimality / mean steps | 0.7875 / 13.98 | 0.7918 / 13.91 |
| depth 9 optimality / mean steps | 0.9592 / 9.38 | 0.9571 / 9.40 |
| search wall per cell (mean) | | d9 3,877 s; d11 9,225 s; random 9,914 s |

The walk-stream replay behind the distinct-state count ends at D444's own state on 12 of 12 seeds.

**Read the verdict file's `s/update` with care.** Its 9.715 is each seed's speed over the last 250
updates only, because training runs in two legs around the snapshot at 39,751. The per-wave speeds
in Cost come from wall time and cover the whole run.

## Events during the run

- **The laptop slowed on Dec 24** to 12 to 13 s per update (clock often 58 to 80% of rated, on mains
  power), then recovered to about 9.3 s early on Dec 25. The cause is unknown. It cost time, not
  correctness: runs are seeded, and Gate H (b) replayed seeds 6 and 8 tensor-equal.
- **Hibernated for travel** from 10:09 to 15:05 on Dec 25, during the last wave. The same processes
  carried on afterwards; no work was lost. This was the first use of the travel pause. The stop
  file was not needed.
- No crash and no reboot; the last boot stayed at 2026-12-17 23:05.
- Nothing was edited after the first number. The aggregator, spec and gates are as merged at
  `0052215`.

## Cost

Spec section 11 estimated about 3.3 days. Actual: **launched 2026-12-22 16:18, verdict 2026-12-26
01:06 (laptop time), 80.8 h, of which 4.9 h was hibernation**. Gate R (train) 20 min, pre-flight
14 min (7.61 s per update), Gate R (search) 33 min, training 71.6 h wall in three waves of 4 (about
9.4, 9.8 and 10.8 s per update, hibernation excluded), count 15 min, search 7.0 h (37 cells,
12 workers, including Gate H (a)'s cell), Gate H (b) 48 min. The pre-flight under-read the real
training speed by about a quarter.

## Provenance

- Machine: SwizzlesDuo laptop (Intel Ultra 9 185H, 31.4 GB), CPU, torch 2.13.0+cpu, 4 training
  and 12 search workers, spawn start method.
- All 80 EXP-091 JSON records carry `git_commit` 0052215.
- Seeds 0 to 11; 200 states per search cell. Fixed-depth cells use EXP-075's held-out sets and
  streams; random cells use EXP-087's sets.
- References: D40k is EXP-088's tracked records and judges (`25e6052`); D444 starts from EXP-087's
  tracked arm-D judges at 32,000 (`33c7570`).
- Tracked: every JSON record in `outputs/` and each seed's final `arm_D444/judge_X_s*/judge.pt`
  and `state.json`. Snapshots, optimizer state and the target network stay on the laptop.
- Regenerate the verdict from the tracked records (needs EXP-088's and EXP-087's tracked records):
  `PYTHONPATH=src .venv/bin/python experiments/091_larger_batch/aggregate.py`
- Re-run the chain (laptop, repo root):
  `powershell -ExecutionPolicy Bypass -File experiments/091_larger_batch/chain091.ps1`
