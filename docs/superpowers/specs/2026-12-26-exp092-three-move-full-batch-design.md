# EXP-092 design: do three-move targets pay at the full batch?

Status: **APPROVED by Michael in chat on 2026-12-26 ("Yea build it"), for the build. The desktop needs a separate go.** On 2026-12-26 Michael chose
three-move targets at batch 222 on #33, on the desktop's RX 9070 XT, relayed by the Project Manager
session ("I'm totally down with using the GPU on my desktop for more runs"). The memory gate, the
corruption check, the retrained reference and the laptop fallback were asked for in the same
message. Every other design choice is marked as my call.

**Nothing runs on the desktop, not even a timing test, until Michael is home and says go.**

## 0. What Michael decides

1. Approve this design, or change it. **Two rules in it are my calls and can send the run to the
   laptop for 7 to 9 days even though he prefers the desktop:** if the GPU does not repeat itself
   exactly (Gate D), the desktop is not used; and one mismatch between twin runs discards every
   desktop result (section 5).
2. When home: run the memory test in section 4, and tell me which pair passed.
3. Switch the laptop on, plugged in, for about 30 minutes so I can copy the start files off it and
   build the cube sets there (section 3).
4. Say "go" for the desktop. The run needs its GPU for **about 2.5 days** (estimate, section 10). It
   can be paused at any time for games or renders.

## 1. The question

EXP-089 tried three-move targets and lost to two-move ones. EXP-090 showed the loss was its smaller
batch (50), not the target: at matched batch 50, three-move leaned ahead by +0.012 at depth 9,
+0.025 on random cubes and +0.014 at depth 11, none of them resolved. EXP-091 then found that a batch
above 222 brings no resolved gain on random cubes.

**So: at batch 222, where training does move the judge, does a three-move target beat a two-move
one?**

## 2. Design: two new arms, trained on the same machine

Both arms continue EXP-087's arm D from update 32,000 to 40,000 on the desktop GPU.

| | **D2g** (reference) | **D3g** (new) |
|---|---|---|
| target | two moves (27 evaluations per state) | **three moves (120 per state)** |
| batch | 222 | 222 |
| judge evaluations per update | 5,994 | 26,640 |
| training states | the same 1,776,000 walk states, in the same order | the same |

- **One contrast:** D3g-40k minus D2g-40k, paired by seed and cube. Only the target differs.
- **The reference is retrained, as asked.** EXP-088's D40k trained on the laptop CPU with a different
  spike stream, so it cannot be the paired reference for a GPU arm.
- **Compute is not matched (my call).** D3g spends 4.4 times the evaluations per update. A win means
  "better per update", not "better per unit of compute". Matching compute is what forced EXP-089
  down to batch 50.
- Every other setting is D's: walks fixed at 30, sync_every 100, probe_every 250, draws 1, readout
  `wide`, hidden 512, Adam at 1e-3 (head) and 1e-4 (encoder), the same exclusion and probe sets.
- **Seeds 0 to 11.** Only these have a 32,000-update start.

### More cubes per test (my call)

I split the noise in earlier runs into cube sampling and seed-to-seed differences. **Most of it is
sampling**, from testing only 200 cubes per seed. On random cubes:

| contrast | paired sd | sampling part | standard error, 200 cubes | expected, 800 cubes |
|---|---|---|---|---|
| D444 minus D40k (EXP-091) | 0.0373 | 0.0373 | 0.0108 | 0.0054 |
| D3-40k minus D2s-40k (EXP-090) | 0.0493 | 0.0388 | 0.0142 | 0.0104 |

So each random cell searches **800 cubes**: EXP-087's 200 first, in the same positions, then 600 new
ones drawn the same way without repeats. Keeping the first 200 in place means their search streams
are unchanged, so D2g can be compared with EXP-088's records at no extra cost (Gate W).

## 3. Inputs

- EXP-087's arm D at 32,000: `judge.pt` and `state.json` are tracked, but **`opt.pt` and
  `jt.pt` exist only on the laptop**, which is off. All four files are copied and hashed, as in
  EXP-091's Gate C.
- The same laptop session builds the 800-cube sets with their distances, and the reference hash for
  Gate B. Both need the full cube table, which is too heavy for the VPS beside other work.
- **CPU to GPU handover (new code).** `train_judge` refuses to resume a CPU checkpoint on a GPU,
  because the spike generator's state belongs to its device. A handover step writes a new start:
  same judge, target network, optimizer and walk state, plus a fresh GPU generator seeded by a stated formula. Both
  arms of a seed start from the same file. The guard in `src/` stays.
- Desktop: `D:\gpu083\repo` and `D:\gpu083\venv` predate the Dec 17 Windows reinstall and have a
  newer GPU driver under them, so they count as **untested** until Gate E passes. If the venv is
  broken, it is rebuilt from the same wheels.

## 4. Gate M: the memory, before anything else

The desktop corrupted data on Nov 3 (#30) and all four sticks are still in. Nothing recorded since
clears them; long GPU renders without a crash do not test for wrong values.

1. Leave the memory at 2133 with XMP off, for the test and for the whole experiment.
2. Label the sticks by the slot they are in now. Power off, and leave only **A1 + B1** in.
3. Boot MemTest86 from USB and run the full 4 passes. This takes hours; overnight is easiest.
4. Repeat with only **A2 + B2**.
5. If a pair will not boot in A1 + B1, move it to A2 + B2, the usual slots for two sticks, and
   write down which sticks they are.

| result | what happens |
|---|---|
| exactly one pair passes with zero errors | that pair stays in, in the slots it passed in; the other stays out |
| both pairs pass | use **A2 + B2 only** (my call). The fault may need all four, so four never go back in for this run |
| neither passes | the desktop is out; go to section 9 |

One error is a fail. 32 GB is enough: the run is one process at a time. The result is recorded with
a photo of each MemTest86 summary screen. **A pass lowers the risk but does not prove the memory is
good**, which is why section 5 exists.

## 5. Catching silent corruption during the run

A flipped bit that lands on a valid colour raises no error. Four checks cover it.

1. **Every training step is run twice (Gate X).** Each seed trains in legs of 1,000 updates. A leg
   runs once, then again from the same start in a **new process**. The weights, target network,
   optimizer state and both random states are hashed at every checkpoint (250 updates), and must
   match exactly. The next leg starts only from a matched one. A flip in either copy that changes
   the result shows up as a mismatch.
2. **The training cubes are checked on another machine (Gate V).** Every 250 updates the run logs a
   hash of the exact cubes it trained on. The VPS generates the same cubes independently and compares.
   This catches a wrong cube even if both copies saw it.
3. **Inputs are hashed.** The start files, cube sets, exclusion set and judges are hashed when
   loaded and again when a process ends, against a list made on the VPS. This covers a bad file or
   a bad cached copy, which would fool both copies in check 1.
4. **Searches are verified (Gate H).** Each search records its moves, and the VPS replays every
   claimed solution, so a false solve cannot count. A wrongly missed solve can still slip through,
   so **6 of the 24 random cells, 3 per arm, are also run twice** and must match cube for cube.

**On any mismatch the chain stops and pushes an alert.** It does not retry, and it does not take the
best two of three: a mismatch means the machine cannot be trusted, and every desktop result from
the run is discarded. The laptop fallback starts clean.

**This only works if the GPU repeats itself exactly.** That held on a GTX 1070 but has never been
measured on this card. **Gate D** tests it first, at the size the run uses: 1,250 updates of each
arm, so it crosses a leg boundary, twice in new processes, plus one 800-cube search cell twice, all
identical. If they are not, corruption cannot be told apart from normal GPU variation and the desktop
is not used. A pass covers 2,500 updates out of 192,000, so it cannot rule out a rare difference that
is harmless; such a one would still stop the run. I accept that cost, because the two cannot be told
apart afterwards.

## 6. Gates, in order

| gate | what must hold | if it fails |
|---|---|---|
| **M** memory | section 4 | laptop |
| **B** stability | the plain-Python cube-table build that crashed 3 of 4 times on Oct 31 runs 10 times, each time matching the laptop's hash | laptop |
| **E** GPU search still right | 4 of EXP-084's GPU cells, and 2 of EXP-088's D40k random cells (200 cubes, laptop CPU records), each within 2 solves of the published count (Michael's EXP-084 bar; EXP-084's cells were exact then). The D40k cells are there because Gate W compares against those records | stop and ask |
| **C** start | each seed's start equals EXP-087's arm D at 32,000; both arms share one handover file | VOID |
| **D** repeatability | section 5 | laptop |
| pre-flight | 100 updates of each arm, timed; stops if the whole run projects past 4 days | stop and ask |
| **X** twin training | section 5, every checkpoint of every leg | VOID, laptop |
| **V** same cubes | both arms' logged cube hashes equal the VPS's, and both end at EXP-088's D40k walk state | VOID |
| **T** trained | each arm's mean overall margin above 0.13564 | UNRESOLVED (ARM UNTRAINED) |
| **W** working reference | D2g minus EXP-088's D40k on the shared 200 random cubes is above -0.03 | UNRESOLVED (REFERENCE TOO WEAK) |
| **H** searches | section 5 | VOID |

Gate W exists because GPU training of a judge has never been confirmed on this machine: EXP-084's
training gate was the one the memory fault stopped. Its bar is a little over 2 standard errors
(0.011 to 0.014) below zero, so an equal reference would fail it about 1 time in 60 or less.

Also checked: update count, target depth, batch, cube-set hash and device on every record, and one
`git_commit` across the experiment.

## 7. Claims and verdicts

Search is unchanged from EXP-091 (J4V, mode C, k 4, goal check at 4, no-revisit), run on the desktop
GPU for both arms. Random cubes get 31 moves; depths 9 and 11 use EXP-075's held-out sets, 200
cubes each, at `2*depth + 3`. Exact one-sided sign-flip test over all 4096 flips.

| claim | D3g-40k minus D2g-40k | HOLDS when |
|---|---|---|
| **1** (decides the verdict) | random cubes, 800 per seed | mean >= 0.02 and p < 0.025 |
| 2 | depth 11 | mean >= 0.02 and p < 0.0125 |
| 3 | depth 9 | mean >= 0.02 and p < 0.0125 |

Claims 2 and 3 share one 0.025 (my call), after EXP-091's depth-11 claim held at p 0.019 and was hard
to interpret.

**Power, if the true gain is +0.025 (EXP-090's lean on random cubes):**

| claim | chance it holds |
|---|---|
| 1, random cubes, 800 per seed | about 65 to 80% (with 200 cubes: 40 to 60%) |
| 2, depth 11, 200 per seed | about 30 to 45% |
| 3, depth 9, 200 per seed | about 65 to 80% |

The ranges use the smaller and larger noise seen in EXP-090 and EXP-091. **A miss on claim 2 is not a
refutation.**

Rows apply top to bottom, and the aggregator prints them:

| condition | VERDICT |
|---|---|
| Gate C, X, V or H failed | VOID, with the gate named |
| Gate T failed | UNRESOLVED (ARM UNTRAINED) |
| Gate W failed | UNRESOLVED (REFERENCE TOO WEAK) |
| mean >= 0.02, p < 0.025 | THREE-MOVE TARGETS PAY AT FULL BATCH |
| p < 0.025, mean < 0.02 | THREE-MOVE TARGETS PAY, BY LESS THAN 0.02 |
| mean <= -0.02, drop p < 0.025 | THREE-MOVE TARGETS LOSE |
| drop p < 0.025, mean > -0.02 | THREE-MOVE TARGETS LOSE, BY LESS THAN 0.02 |
| otherwise | NO RESOLVED DIFFERENCE |

The verdict line also prints the 95% interval, so "no resolved difference" says what it rules out.
**Every row leaves the next stage to Michael.**

## 8. Reported, never confirmations

D2g against EXP-088's D40k (GPU against CPU training); both arms against D32k; random cubes by true
distance; margins at distances 7 to 11; loss, drift, optimality, mean steps, seconds per update and
per cell. Distance to solved labels results only; it is never an input.

Not searched (my call): the seen and never-seen sets, as in EXP-090 and EXP-091.

## 9. If the desktop is out: the laptop

Triggers: Gate M, B, D or X fails, or Michael prefers it.

- **D3 at batch 222 trains on the laptop CPU, from the same start. EXP-088's D40k is reused** as the
  reference, since it trained there, with EXP-091's replay gates (R and H) in place of Gates X, W
  and D. Both judges are searched on the 800-cube sets.
- **About 7 to 9 days, plugged in.** Training is about 6 days at an estimated 21 to 22 s per update
  (EXP-089's speed scaled by evaluations), and longer if the laptop slows as it did on Dec 24.
  Search adds about a day. Its pre-flight also measures committed memory with 4 workers: this target
  sends 26,640 states through the judge at once, and running out of memory killed the laptop's
  worker pool before. Fewer workers would make the run longer. Hibernating for travel worked in EXP-091 and stays available.
- The claims and the claim rows of the verdict table are the same. Desktop and laptop results are
  never mixed.
- The laptop is off now, with Michael's OK. I ask before starting there, since it has to be on and
  plugged in for a week.

## 10. Cost (estimates; the pre-flight replaces them)

| stage, on the desktop | time |
|---|---|
| MemTest86, two pairs (Michael) | hours each, not included below |
| Gates B, E, C, D and pre-flight | about 4 h |
| training D2g, 12 seeds, run twice | about 7 to 8 h |
| training D3g, 12 seeds, run twice | about 24 to 30 h |
| search: 24 random cells of 800, 24 at depth 11, 24 at depth 9 | about 15 h |
| 6 random cells run again | about 3 h |
| **total GPU time** | **about 2.5 days** |

Basis: EXP-084's prototype timings on this card (0.108 s for 7,000 evaluations, 0.33 s for 28,000),
which predict about 0.32 s of GPU work for a three-move update. The Python part, measured on the VPS
on 2026-12-26, is 0.19 s for a three-move update and 0.04 s for a two-move one. Search uses
EXP-084's 275 s per 200-cube depth-9 cell, scaled by moves. None of this has been timed for these
arms on this card. **Retraining the reference costs about 4 h, or 7 to 8 h run twice.** Running
everything twice roughly doubles training; that is the price of using a machine that has corrupted
data before.

## 11. Running on Michael's daily PC

- **Start only when Michael is home and says go.** One GPU process at a time.
- **Pause:** a stop file frees the GPU for games or renders. Training stops within about 2 minutes, at
  its next checkpoint. **Search stops at the end of the current cell, up to about 30 minutes.**
  Relaunching continues from there. BAP's renders and this run must not
  overlap; I check for a running render before starting or resuming.
- **Restarts (my call):** the chain reads the Windows event log to tell them apart. After a clean
  restart, such as an update, it relaunches from the last matched leg. After a blue screen, a dirty
  shutdown or a crashed process it pushes an alert and waits for Michael, because on this machine a
  crash is evidence about the memory.
- A VPS watcher polls it and pushes on a stop, a crash, a mismatch or the verdict.

## 12. Build notes for the plan

- `experiments/092_three_move_full_batch/`, from EXP-089 and EXP-091's drivers. `target_depth=3` and
  the device path already exist in `src/`.
- Possible small `src/` changes, additive and off by default: recording the search's moves, and a
  hook to hash each training batch. CPU results must stay byte-identical (EXP-084's golden tests).
- Built and tested on the VPS with a CPU stand-in for the GPU. The desktop is not needed to build.
- Tests that must be able to fail: flip one bit in one copy's weights, one training cube (to another
  valid colour), one input file and one recorded move, and check that the matching gate catches each.

## 13. What this does not answer

- Whether three-move targets pay per unit of compute.
- Whether they would beat two-move targets from the start of training rather than from 32,000.
- Whether EXP-091's depth-11 gain at batch 444 is real.
- Whether the desktop's fault is fixed for other uses.
