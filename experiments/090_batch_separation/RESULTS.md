# EXP-090 results: was EXP-089's loss the three-move target or the smaller batch?

The aggregator's verdict line, verbatim:

```
VERDICT: THE SMALLER BATCH, NOT THE TARGET
```

All gates passed (C, R, V, H, T). EXP-089's depth-9 gap (D40k minus D3-40k, +0.0304) splits as
**S = +0.0425** (D40k minus D2s-40k, the batch piece: ahead on 12 of 12 seeds, p 0.0002, carries)
and **T = -0.0121** (D2s-40k minus D3-40k, the target piece: ahead on 4 of 12, p 0.8958; reversed,
8 of 12, p 0.1255; neither direction carries). D2s-40k trained on exactly D3's batches (Gate V:
same end random state on 12 of 12 seeds), so the whole of EXP-089's loss, and slightly more, is
the move from batch 222 to batch 50. At matched batches the three-move target is level with the
two-move one, if anything slightly ahead.

**The sharper reading: at batch 50, neither target moves the judge from 32,000.** D2s-40k against
EXP-087's D32k is **-0.0100 at depth 9** (6 of 12, p 0.80), **-0.0142 at depth 11** (5 of 12) and
**-0.0271 on random cubes** (0.4567 against 0.4838, pooled). D3-40k was +0.0021, +0.0000 and
-0.0021. Batch 222 two-move training over the same span bought +0.0325, +0.0129 and +0.0275. So
EXP-089's stall is a batch-50 stall, not a three-move stall. These D32k contrasts are reported,
not claims.

Re-running the aggregator on the VPS from the pulled records reproduces the laptop's verdict file
line for line (apart from PowerShell's trailing blank line), and the 12 tracked D2s judges hash
equal to the laptop's.

| judge | target, batch | depth 9 (J4V) | depth 11 (J4V) | random cubes, 31 moves | margin d7 | margin d8 | margin d9 | margin d10 | margin d11 |
|---|---|---|---|---|---|---|---|---|---|
| D32k (EXP-087) | two moves, 222 | 0.7925 | 0.3529 | 0.4838 | 0.8481 | 0.7080 | 0.3257 | 0.1895 | 0.1350 |
| D40k (EXP-088) | two moves, 222 | 0.8250 | 0.3658 | 0.5112 | 0.8464 | 0.7247 | 0.3340 | 0.1929 | 0.1234 |
| D3-40k (EXP-089) | three moves, 50 | 0.7946 | 0.3529 | 0.4817 | 0.8531 | 0.6980 | 0.3324 | 0.2095 | 0.1484 |
| **D2s-40k (this run)** | **two moves, 50** | **0.7825** | **0.3387** | **0.4567** | 0.8431 | 0.7063 | 0.3190 | 0.2079 | 0.1400 |

All 40k judges continue EXP-087's arm D from its tracked 32,000-update judges. Depth columns use
EXP-075's held-out sets at the `2*depth + 3` budget; random cells use 31 moves and EXP-087's sets.
Margin columns are the Gate L probe means (hit minus chance). Rows other than D2s-40k are their
experiments' tracked records, **reported, not claims**; D3-40k's and D40k's depth-9 cells were
spot re-run here by Gate R and matched.

Spec: `docs/superpowers/specs/2026-12-19-exp090-batch-separation-design.md` (amended
2026-12-19, before any number). Plan: `docs/superpowers/plans/2026-12-19-exp090-batch-separation.md`.

## Gates

| gate | result |
|---|---|
| C (continuity: the start equals EXP-087's arm D at 32,000) | PASS on 12 of 12 seeds |
| R (reuse of D3-40k and D40k) | (train) PASS: D3 seeds 6 and 8 replayed 39,751 to 40,000 at depth 3, batch 50, with EXP-090's code are tensor-equal to EXP-089's judges; (search) PASS: D3-40k depth-9 seed 7 (160 solved) and D40k depth-9 seed 9 (167) equal their records |
| V (D2s trains on D3's batches) | before training PASS on 12 of 12 (the batch-50 replay from 32,000 ends at D3's tracked random state at 40,000); at 40,000 PASS (each D2s `state.json` holds it) |
| H (reproducibility) | (a) PASS: D2s-40k depth-9 seed 3 (155 solved) re-run equal; (b) PASS: seeds 1 and 9 replayed 39,751 to 40,000 at depth 2, batch 50, are tensor-equal |
| T (trained) | D2s-40k PASS, mean overall margin 0.4433; bar 0.13564 |

## Claims

One-sided exact sign-flip over all 4096 flips, paired by seed (and by state, since all judges
search the same sets). A piece CARRIES at mean >= 0.015 with p below its alpha (family 0.025).

| claim | contrast, depth 9 | mean | paired sd | ahead | p | alpha | result |
|---|---|---|---|---|---|---|---|
| **S** (primary) | D40k minus D2s-40k | **+0.0425** | 0.0246 | 12 of 12 | 0.0002 | 0.0125 | **CARRIES** |
| **T** (primary) | D2s-40k minus D3-40k | -0.0121 | 0.0320 | 4 of 12 | 0.8958 | 0.00625 | does not carry |
| **T reversed** | D3-40k minus D2s-40k | +0.0121 | 0.0320 | 8 of 12 | 0.1255 | 0.00625 | does not carry |

S + T = +0.0304, EXP-089's gap. **Power:** the spec assumed EXP-089's paired sd of 0.0241; S's is
0.0246 (se 0.0071, S at 6.0 se) and T's 0.0320 (se 0.0092, T at -1.3 se). A three-move target
cost of 0.015 at matched batches would sit 2.9 se above the measured T and is ruled out at this
depth; a three-move benefit of 0.015 would sit 0.3 se from it and is not ruled out.

### Reported (never confirmations; underpowered for a 0.015 split)

| contrast | mean | paired sd | ahead | p | drop p |
|---|---|---|---|---|---|
| S, random cubes | +0.0546 | 0.0354 | 11 of 12 | 0.0007 | 0.9998 |
| T, random cubes | -0.0250 | 0.0493 | 5 of 12 | 0.9502 | 0.0566 |
| S, depth 11 | +0.0271 | 0.0474 | 10 of 12 | 0.0396 | 0.9658 |
| T, depth 11 | -0.0142 | 0.0521 | 4 of 12 | 0.8293 | 0.1853 |
| D2s-40k minus D32k, depth 9 | -0.0100 | | 6 of 12 | 0.7993 | 0.2202 |
| D2s-40k minus D32k, depth 11 | -0.0142 | | 5 of 12 | 0.8071 | 0.2114 |
| far band, D2s-40k minus D3-40k | -0.0078 | | | 0.8433 | |
| far band, D2s-40k minus D40k | +0.0056 | | | 0.2646 | |

### Per seed (solved of 200)

| seed | d9 D40k | d9 D2s | d9 D3 | d11 D40k | d11 D2s | d11 D3 | rand D40k | rand D2s | rand D3 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 166 | 154 | 159 | 59 | 65 | 59 | 100 | 87 | 103 |
| 1 | 171 | 165 | 168 | 73 | 68 | 85 | 103 | 96 | 110 |
| 2 | 159 | 150 | 152 | 61 | 59 | 65 | 90 | 85 | 82 |
| 3 | 161 | 155 | 159 | 79 | 57 | 72 | 114 | 93 | 106 |
| 4 | 164 | 160 | 155 | 79 | 74 | 75 | 117 | 108 | 109 |
| 5 | 168 | 160 | 161 | 69 | 68 | 69 | 100 | 86 | 81 |
| 6 | 167 | 152 | 153 | 76 | 60 | 69 | 105 | 83 | 96 |
| 7 | 166 | 165 | 160 | 80 | 66 | 79 | 95 | 100 | 93 |
| 8 | 161 | 153 | 150 | 66 | 79 | 68 | 96 | 86 | 90 |
| 9 | 167 | 164 | 163 | 74 | 64 | 74 | 104 | 92 | 113 |
| 10 | 171 | 154 | 163 | 78 | 75 | 67 | 106 | 93 | 92 |
| 11 | 159 | 146 | 164 | 84 | 78 | 65 | 97 | 87 | 81 |

### Random cubes by true distance, D2s-40k (reported; distance labels results only)

| 5 (n 1) | 6 (n 3) | 7 (n 24) | 8 (n 82) | 9 (n 219) | 10 (n 622) | 11 (n 846) | 12 (n 538) | 13 (n 65) | pooled |
|---|---|---|---|---|---|---|---|---|---|
| 1.0000 | 1.0000 | 1.0000 | 0.9390 | 0.8128 | 0.5241 | 0.3735 | 0.2900 | 0.2308 | 0.4567 |

Against EXP-089's table, D2s-40k equals D3-40k at distance 9 (0.8128 both) and trails it at 10 to
13; both trail D40k throughout.

## What the run says

1. **Batch size, not the target, is the whole of EXP-089's loss.** With the batches held exactly
   equal (Gate V), two-move and three-move targets land within 0.012 of each other at depth 9, and
   D40k beats the batch-50 two-move judge on every seed. The batch piece (+0.0425) is larger than
   EXP-089's gap (+0.0304), so the three-move target, if anything, recovered a little of it.
2. **At batch 50 the judge stops improving, whatever the target.** From the same 32,000 start, 8000
   updates at batch 50 moved D2s by -0.010, -0.014 and -0.027 (depth 9, depth 11, random) and D3
   by +0.002, 0.000 and -0.002. Both trained on 276,636 distinct states (mean of 12), against
   951,912 for D at batch 222. Fewer distinct states is the most likely reason. The run cannot
   tell distinct-state count from per-update gradient noise, since batch sets both.
3. **T leans toward three moves, unresolved.** T reversed is +0.012 at depth 9 (8 of 12),
   +0.025 on random cubes (7 of 12, drop p 0.057 read from D2s's side) and +0.014 at depth 11.
   None reaches its bar; all three point the same way. That is the question arm B (three-move
   targets at batch 222) would answer.
4. **The judge's far band barely moved.** Distance-11 margins: D2s 0.1400, D3 0.1484, D40k 0.1234,
   D32k 0.1350. The far-band contrasts are p 0.84 and 0.26. Neither batch-50 arm gained in the
   judge what it lost in solves.

## Other measurements (reported)

| | D40k (EXP-088) | D3-40k (EXP-089) | D2s-40k |
|---|---|---|---|
| s/update per process, 4 workers (mean) | 4.860 | 5.230 | 1.267 (pre-flight 1.341) |
| loss_last (mean) | 0.8155 | 0.9669 | 0.8000 |
| encoder drift | 31.878 | 30.883 | 30.984 |
| depth 11 optimality / mean steps | 0.7875 / 13.98 | 0.7939 / 13.87 | 0.7804 / 14.11 |
| depth 9 optimality / mean steps | 0.9592 / 9.38 | 0.9572 / 9.41 | 0.9570 / 9.41 |
| random optimality / mean steps | 0.7808 / | 0.7907 / 13.06 | 0.7629 / 13.42 |
| search wall per cell (mean) | | d9 2,970 s; d11 7,678 s; random 9,235 s | d9 4,194 s; d11 13,080 s; random 12,863 s |

Search ran about 1.4 times slower per cell than EXP-089's, with 12 workers in both. The cause is
unmeasured; it cost time, not correctness (search records are seeded and Gate H (a) re-ran one
equal).

## Rulings and events during the run

- **No reboot.** The laptop's last boot stayed at 2026-12-17 23:05 throughout.
- The pre-flight read 1.34 s per update, under the 2.5 s stop, so the chain did not stop.
- Nothing was edited after the first number. The aggregator, spec and gates are as merged at
  `de1f760`.

## Cost

Spec section 11 estimated about 18 h. Actual: **launched 2026-12-19 02:48, verdict 2026-12-19
21:42 (laptop time), 18.9 h**. Test check 1.5 min, Gate C 7 s, Gate R (train) 27 min, Gate V
6 min, pre-flight 4 min, Gate R (search) 29 min, training 9.0 h wall (three waves of 4), Gate V at
40,000 12 s, search 8.4 h wall (36 cells, 12 workers), Gate H (a) 14 min, Gate H (b) 5 min.

## Provenance

- Machine: SwizzlesDuo laptop (Intel Ultra 9 185H, 31.4 GB), CPU, torch 2.13.0+cpu, 4 training
  and 12 search workers, spawn start method.
- Every EXP-090 JSON record (81) carries `git_commit` de1f760.
- Seeds 0 to 11; 200 states per search cell. Fixed-depth cells use EXP-075's held-out sets and
  streams; random cells use EXP-087's sets.
- References: D3-40k is EXP-089's tracked records and judges (`d850eeb`); D40k is EXP-088's
  (`25e6052`); D2s starts from EXP-087's tracked arm-D judges at 32,000 (`33c7570`).
- Tracked: every JSON record in `outputs/` and each seed's final `arm_D2s/judge_X_s*/judge.pt`
  and `state.json`. Snapshots, optimizer state and the target network stay on the laptop.
- Regenerate the verdict from the tracked records (needs EXP-089's, EXP-088's and EXP-087's
  tracked records):
  `PYTHONPATH=src .venv/bin/python experiments/090_batch_separation/aggregate.py`
- Re-run the chain (laptop, repo root):
  `powershell -ExecutionPolicy Bypass -File experiments/090_batch_separation/chain090.ps1`
