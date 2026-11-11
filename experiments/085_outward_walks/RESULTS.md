# EXP-085 results: do outward walks move depth 11?

**Verdict: OUTWARD WALKS DO NOT MOVE DEPTH 11.** All three gates passed. Claim 1 (the primary)
was not confirmed: at depth 11 the search with arm O's judge solves **0.2587 against arm C's
0.2238** (+0.0350, ahead on 7 of 12 seeds, p 0.0664). The mean clears the 0.03 bar, but the
p-value does not clear 0.025. Claim 2 came out CONFIRMED (SMALL): O beats C in the far band by
**+0.0428** (10 of 12, p 0.0010), which is significant but under the 0.05 bar. Spec section 8 sends
SMALL to the next row, so with Claim 1 unconfirmed the verdict is the last row. The aggregator did
exactly what the spec says, and re-running it on the VPS from the pulled records reproduces the
laptop's verdict file line for line.

**The surprise is the control, not the outward arm.** Arm C continued X16k for 8000 more updates on
X's own walks (max length 14) and got **worse** near the goal. Its margin at distance 7 fell from
0.8364 to 0.6148 and at distance 8 from 0.5663 to 0.4247, and its depth-9 search fell to
**0.5229, against X16k's 0.6200** (EXP-082). Arm O held the near band (0.8281 and 0.6397) and
reached **0.6958 at depth 9**, the largest depth-9 rate the repo has recorded. Both comparisons
with EXP-082 are **reported, not claims** (spec section 9). The guard (O minus C at depth 9) reads
+0.1729, so it did not trip. But much of that +0.17 is C's decline, not O's gain over X16k
(+0.0758).

| | depth 9 solved (J4V) | depth 11 solved (J4V) | margin d7 | margin d8 | margin d9 | margin d10 | margin d11 |
|---|---|---|---|---|---|---|---|
| X16k (EXP-082, update 16,000) | 0.6200 | 0.2083 | 0.8364 | 0.5663 | 0.1790 | 0.1495 | 0.1134 |
| **C** (max length 14), update 24,000 | 0.5229 | 0.2238 | 0.6148 | 0.4247 | 0.1890 | 0.0929 | 0.1067 |
| **O** (max length 14 to 30), update 24,000 | **0.6958** | **0.2587** | 0.8281 | 0.6397 | 0.2557 | 0.1562 | 0.1050 |

Margin rows are the probe means at distances 7 to 11. The X16k margins are the update-16,000
start both arms share, measured in this run.

Spec: `docs/superpowers/specs/2026-11-03-exp085-outward-walks-design.md` (section 13 is the
2026-11-06 amendment that moved the run to the laptop CPU). Plan:
`docs/superpowers/plans/2026-11-03-exp085-outward-walks.md`.

## Gates

| gate | result |
|---|---|
| C (continuity: each rebased start reproduces X16k) | PASS on 12 of 12 seeds |
| H (cross-process determinism, amendment section 13) | (a) search replay PASS on 4 of 4 cells; (b) training replay PASS on 4 of 4 seeds |
| T (each arm trained) | C PASS, mean overall 0.2856; O PASS, mean overall 0.3969; bar 0.13564 |

## Claims

One-sided exact sign-flip over all 4096 flips, paired by seed.

| claim | contrast | mean | ahead | p | result |
|---|---|---|---|---|---|
| **1** (primary) | J4V-O minus J4V-C, depth 11 | +0.0350 | 7 of 12 | 0.0664 | **REFUTED** (not confirmed) |
| 2 (mechanism) | O minus C, far band (probe distances 9 to 11) | +0.0428 | 10 of 12 | 0.0010 | CONFIRMED (SMALL) |
| guard | J4V-O minus J4V-C, depth 9 (trips on a drop) | +0.1729 | | drop p 0.9988 | not tripped |

### Per seed (solved of 200)

| seed | d9 C | d9 O | d11 C | d11 O | Gate L margin C | Gate L margin O |
|---|---|---|---|---|---|---|
| 0 | 124 | 148 | 43 | 45 | 0.402 | 0.490 |
| 1 | 98 | 143 | 31 | 49 | 0.316 | 0.396 |
| 2 | 138 | 130 | 54 | 46 | 0.377 | 0.425 |
| 3 | 130 | 137 | 48 | 61 | 0.340 | 0.376 |
| 4 | 111 | 150 | 49 | 54 | 0.226 | 0.410 |
| 5 | 49 | 115 | 30 | 41 | 0.145 | 0.333 |
| 6 | 82 | 116 | 46 | 46 | 0.195 | 0.299 |
| 7 | 148 | 147 | 60 | 50 | 0.383 | 0.407 |
| 8 | **22** | 136 | **13** | 55 | **0.064** | 0.396 |
| 9 | 130 | 148 | 44 | 64 | 0.327 | 0.415 |
| 10 | 112 | 152 | 53 | 52 | 0.344 | 0.400 |
| 11 | 111 | 148 | 66 | 58 | 0.310 | 0.418 |

## What the run says

1. **The power statement was wrong, in the direction the spec said it would not be.** Section 7
   assumed a paired depth-11 sd of about 0.043 and said the shared start made it "likely lower,
   never higher". It measured **0.0746**. At that sd the se at n = 12 is 0.0215, so the observed
   +0.035 sits at 1.6 se. The spec said a true gain of about 0.035 confirms more often than not;
   at the real sd it does not. Much of the extra spread is seed 8, where arm C collapsed (Gate L
   margin 0.064, 13 of 200 at depth 11 against O's 55). Without seed 8 the depth-11 mean is
   +0.0191. That figure is reported, not a re-test: dropping a seed after the fact is exactly the
   outcome-dependent editing the pre-registration exists to prevent.
2. **Arm C degraded, and the degradation is not confined to seed 8.** C's Gate L margin at
   24,000 is below O's on 12 of 12 seeds. C's depth-9 rate is below X16k's 0.62 on average, and
   below it even with seed 8 removed. Arm C differs from X16k's own training in one respect only,
   the probe exclusion (section 2, applied equally to both arms). Why 8000 more updates on X's
   walks lose the near band is **not explained by this run**. Candidates, none tested: the value
   targets of a 14-step walk distribution start chasing their own errors once near states are
   learned (overtraining on a narrow distribution); or the probe exclusion removed more near
   states than expected (see the walk pre-flight ruling below, which found it removes most of
   distances 1 and 2).
3. **Outward walks protected the near band rather than extending the far one.** O's margins at
   distances 7 and 8 held at X16k's level while C's fell. Its far-band gain over C is real
   (Claim 2, p 0.0010) but small, and at distance 11 the two arms are equal (0.1050 and 0.1067).
   The most defensible reading is that O's broader walk mix kept training useful for longer, not
   that it taught distance 11.
4. **Depth 9 at 0.6958 is a real solver number** (value iteration, no true distances in training),
   above X16k's 0.6200. It is reported, not a claim, and it comes from a run whose control lost
   ground, so it should not be read as "outward walks raise depth 9" without a replication.

## Rulings made during the run

- **Moved to the laptop CPU before any number existed** (spec section 13, 2026-11-06). The desktop
  logged memory faults (bugcheck 0x7A, an access violation, with badmemorylist entries); its RAM is
  being tested. `cells.DEVICE = "cpu"` is checked on every record. Gate H became a cross-process
  determinism check on the laptop; its gate bars did not change. EXP-084 is parked, not void.
- **Walk pre-flight against the spec's share table.** At update 20,000 arm O's walks measured
  0.4398 / 0.1201 / 0.1783 / 0.1651 / 0.0968 (distances 0-8 / 9 / 10 / 11 / 12+) against the
  table's 0.524 / 0.108 / 0.149 / 0.141 / 0.079, outside the 0.02 tolerance. Cause: the table was
  measured with no exclusion, and the run excludes the probe plus EXP-075's states, which removes
  most distance-1 and distance-2 states. The run proceeded because distance is an instrument only;
  the measured shares are what the run actually trained on, and both arms carry the same
  exclusion. Measured at the run's commit, `exp085_preflight_walks.json`.

## Cost

Spec section 11 estimated 12 to 15 h on the desktop GPU; the amendment estimated about 4 days on
the laptop. Actual: **launched 2026-11-06 00:46, verdict 2026-11-11 04:17 (laptop time), about
5 days 3.5 h.** Training took 4 days 11 h at about 7.9 s/update per process with 4 workers (2.6
s/update for one process alone in the pre-flight). The search took 12 h on 12 workers (depth-11
cells 3.6 to 4.2 h each), and Gate H 4 h 12 min. No crashes and no reboots during the run.

## Provenance

- Machine: SwizzlesDuo laptop (Intel Ultra 9 185H, 31.4 GB), CPU, 4 training and 12 search
  workers, spawn start method.
- Every record carries `git_commit` 518ae04 and `device` cpu.
- Seeds 0 to 11, both arms; 200 scrambles per search cell; EXP-075's held-out sets and streams.
- Tracked: every JSON record in `outputs/` and each arm's final `judge.pt` and `state.json`.
  Snapshots, optimizer state and the shared `start/` copies stay on the laptop.
- Regenerate the verdict from the tracked records:
  `PYTHONPATH=src .venv/bin/python experiments/085_outward_walks/aggregate.py`
- Re-run the chain (laptop, repo root):
  `powershell -ExecutionPolicy Bypass -File experiments/085_outward_walks/chain085.ps1`
