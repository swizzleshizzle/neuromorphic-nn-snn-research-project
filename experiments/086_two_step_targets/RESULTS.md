# EXP-086 results: do two-move targets move depth 11?

**Verdict: TWO-MOVE TARGETS PAY AT DEPTH 11.** All four gates passed. Claim 1 (the primary) is
CONFIRMED: at depth 11 the search with arm D's judge solves **0.2988 against arm O's 0.2587**
(+0.0400, ahead on **11 of 12** seeds, **p 0.0020**). This is the first #29 stage to confirm its
primary. Claim 2 (the mechanism) is REFUTED: D's far-band margin is no better than O's (-0.0011,
6 of 12, p 0.5703). The guard did not trip; depth 9 went up, not down (+0.0575). The aggregator
did exactly what spec section 8 says, and re-running it on the VPS from the pulled records
reproduces the laptop's verdict file line for line.

**The search got better without the judge's far-band margin getting better.** That is the split to
read carefully (section "What the run says" below). Two-move targets made the search solve more at
both depths, by a similar amount, while the probe margin at distances 9 to 11 stayed where O's is.

| | depth 9 solved (J4V) | depth 11 solved (J4V) | margin d7 | margin d8 | margin d9 | margin d10 | margin d11 |
|---|---|---|---|---|---|---|---|
| X16k (EXP-082, update 16,000) | 0.6200 | 0.2083 | 0.8364 | 0.5663 | 0.1790 | 0.1495 | 0.1134 |
| EXP-085 C (one move, max length 14), update 24,000 | 0.5229 | 0.2238 | 0.6148 | 0.4247 | 0.1890 | 0.0929 | 0.1067 |
| **O** (EXP-085, one move, the control), update 24,000 | 0.6958 | 0.2587 | 0.8281 | 0.6397 | 0.2557 | 0.1562 | 0.1050 |
| **D** (two moves, batch 222), update 24,000 | **0.7533** | **0.2988** | 0.8548 | 0.6563 | 0.2390 | 0.1812 | 0.0934 |

Margin columns are the Gate L probe means (hit minus chance) at distances 7 to 11. The X16k
margins are the update-16,000 start that both D and O continue from, measured in EXP-085. The
X16k and C rows are **reported, not claims** (spec section 9).

Spec: `docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md`. Plan:
`docs/superpowers/plans/2026-12-02-exp086-two-step-targets.md`.

## Gates

| gate | result |
|---|---|
| C (continuity: D's rebased start reproduces EXP-085's) | PASS on 12 of 12 seeds |
| R (reuse of EXP-085 arm O) | (train) PASS: O replayed from update 23,751 to 24,000 with the new code is tensor-equal; (search) PASS: one O cell per depth re-run equals EXP-085's record |
| H (cross-process determinism) | (a) search replay PASS on 4 of 4 cells; (b) training replay PASS on 2 of 2 seeds |
| T (arm trained) | D PASS, mean overall 0.4049; bar 0.13564 |

## Claims

One-sided exact sign-flip over all 4096 flips, paired by seed.

| claim | contrast | mean | ahead | p | result |
|---|---|---|---|---|---|
| **1** (primary) | J4V-D minus J4V-O, depth 11 | **+0.0400** | 11 of 12 | **0.0020** | **CONFIRMED** |
| 2 (mechanism) | D minus O, far band (probe distances 9 to 11) | -0.0011 | 6 of 12 | 0.5703 | REFUTED |
| guard | J4V-D minus J4V-O, depth 9 (trips on a drop) | +0.0575 | | drop p 1.0000 | not tripped |

### Per seed (solved of 200)

| seed | d9 O | d9 D | d11 O | d11 D | Gate L margin O | Gate L margin D |
|---|---|---|---|---|---|---|
| 0 | 148 | 152 | 45 | 53 | 0.490 | 0.478 |
| 1 | 143 | 163 | 49 | 59 | 0.396 | 0.444 |
| 2 | 130 | 133 | 46 | 53 | 0.425 | 0.417 |
| 3 | 137 | 148 | 61 | 66 | 0.376 | 0.344 |
| 4 | 150 | 157 | 54 | 69 | 0.410 | 0.406 |
| 5 | 115 | 150 | 41 | 56 | 0.333 | 0.389 |
| 6 | 116 | 133 | 46 | 59 | 0.299 | 0.379 |
| 7 | 147 | 160 | 50 | 65 | 0.407 | 0.395 |
| 8 | 136 | 149 | 55 | 56 | 0.396 | 0.384 |
| 9 | 148 | 152 | **64** | **57** | 0.415 | 0.439 |
| 10 | 152 | 162 | 52 | 62 | 0.400 | 0.376 |
| 11 | 148 | 149 | 58 | 62 | 0.418 | 0.410 |

## What the run says

1. **The power statement erred safe this time.** Spec section 7 took EXP-085's measured paired sd
   of 0.0746 and said p < 0.025 would need about +0.045. The paired depth-11 sd here is
   **0.033**, less than half, because no seed collapsed and both arms share a competent start. At
   that sd the observed +0.040 sits at about 4 se. The spec's caution cost nothing; the
   UNRESOLVED row was not needed.
2. **The gain is not a single seed.** D is ahead at depth 11 on 11 of 12 seeds; the one loss is
   seed 9 (57 against 64). At depth 9 D is ahead on **12 of 12** (reported, not a claim). The
   largest depth-9 gain is seed 5 (115 to 150), O's weakest seed.
3. **Claim 2 is refuted, and it is the more informative half.** The spec's mechanism was that a
   two-move target spreads correct ordering two distances per sync, so the judge's far band should
   sharpen. It did not: D's margins at distances 9 and 11 are slightly below O's, distance 10
   slightly above, net -0.0011. Spearman over distances 7 to 11 is 0.404 for D against 0.367 for O
   (reported). Whatever made the search better, the probe that measures far-band ordering cannot
   see it. Candidates, none tested here:
   - The search uses the judge to rank the children of states it actually visits, and the probe
     measures states sampled by BFS distance. A judge can rank siblings better without separating
     distance bands better.
   - D's near band is sharper (distance 7 0.8548 against 0.8281, distance 8 0.6563 against
     0.6397). A search at depth 11 spends its last moves in that band, so a better near band could
     carry the depth-11 gain on its own.
4. **D did not show arm C's near-band loss** (spec section 9's last item). Its margins at
   distances 7 and 8 rose from update 16,000 (0.8364, 0.5663) through 20,000 (0.8481, 0.6297) to
   24,000 (0.8548, 0.6563).
5. **Depth 9 at 0.7533 and depth 11 at 0.2988 are the repo's best solver numbers.** These come
   from value iteration with no true distances in training. Both are reported, not claims, against
   X16k and C.
6. **The gain cannot yet be credited to the target.** Spec section 12: at equal compute, D
   differs from O in both target (two moves) and batch (222 states against 1000). One arm cannot
   separate them. A third arm, one-move targets at batch 222, would; it costs about 1.5 days at
   this run's pace. Until then, the confirmed claim is "two-move targets at batch 222 beat one-move
   targets at batch 1000 at equal target evaluations", which is usable as a recipe but not as an
   explanation.

## Other measurements (reported)

| | O (EXP-085) | D |
|---|---|---|
| s/update per process, 4 workers | 7.873 | 5.122 |
| loss_last (mean) | 0.3057 | 0.7565 (two-move targets are larger and noisier; not comparable) |
| encoder drift | 29.642 | 27.267 |
| probe monotone over distances 7 to 11 | 9 of 12 | 10 of 12 |
| depth 11 optimality / mean steps / goal fired | 0.7991 / 13.81 / 0.0483 | 0.8112 / 13.58 / 0.0569 |
| depth 9 optimality / mean steps / goal fired | 0.9519 / 9.47 / 0.2179 | 0.9574 / 9.40 / 0.2475 |
| search wall per depth-11 cell (mean) | 13,256 s | 11,138 s |

**An identical-looking margin line is not a bug.** The verdict file prints D's margins at distances
9 and 10 as the same at updates 20,000 and 24,000 (0.2390 and 0.1812). Checked: the two records
hold different probes, and the per-seed margins differ (seed 0 at distance 9 moves 0.3289 to
0.3889). Each distance has 50 probe states, so a seed's hit rate moves in steps of 0.02, and over
12 seeds the changes summed to exactly zero at both distances.

## Rulings made during the run

None. The chain ran from check to aggregate with no crash, no reboot and no stop.

## Cost

Spec section 11 estimated about 3 to 3.5 days and said to treat that as the earliest. Actual:
**launched 2026-12-02 01:00, verdict 2026-12-03 19:02 (laptop time), 1 day 18 h**, about half the
estimate. The difference is per-update cost under load. The pre-flight measured D at 0.80x O's
s/update for one process alone; with 4 workers it ran at **0.65x** (5.1 against 7.9 s/update), so
training took 33.5 h instead of the estimated 2.5 days. Search took 4.8 h, Gate H (a) 1.7 h,
Gate R (search) 52 min, Gate H (b) 25 min, Gate R (train) 29 min before training.

## Provenance

- Machine: SwizzlesDuo laptop (Intel Ultra 9 185H, 31.4 GB), CPU, torch 2.13.0+cpu (EXP-085's
  version, checked by the chain), 4 training and 12 search workers, spawn start method.
- Every record carries `git_commit` 84c3026 and `device` cpu.
- Seeds 0 to 11; 200 scrambles per search cell; EXP-075's held-out sets and streams. The control
  is EXP-085 arm O's tracked records (`8ce5a4a`).
- Tracked: every JSON record in `outputs/` and each seed's final `arm_D/judge_X_s*/judge.pt` and
  `state.json`. Snapshots, optimizer state and the target network (`jt.pt`, `opt.pt`, `snap_u*`)
  stay on the laptop.
- Regenerate the verdict from the tracked records (needs EXP-085's and EXP-082's tracked records):
  `PYTHONPATH=src .venv/bin/python experiments/086_two_step_targets/aggregate.py`
- Re-run the chain (laptop, repo root):
  `powershell -ExecutionPolicy Bypass -File experiments/086_two_step_targets/chain086.ps1`
