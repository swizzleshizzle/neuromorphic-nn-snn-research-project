# EXP-092 Implementation Plan: three-move targets at batch 222 on the desktop GPU

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and test, on the VPS only, everything EXP-092 needs: arms D2g and D3g trained on the desktop GPU with every leg run twice, 800-cube searches, all gates, the verdict, the chain and the watcher.

**Architecture:** One additive hook in `src/` (`train_judge(on_batch=None)`). `experiments/092_three_move_full_batch/` holds small modules: each unit of GPU work (one copy of one leg, one search cell) is its own process, started by a driver that compares hashes and decides. Everything that needs the full cube table is built once on the laptop and shipped with hashes; the desktop builds that table only in Gate B. Gates V and H are settled on the VPS.

**Tech Stack:** Python 3.12 / torch 2.9.1+rocm7.2.1 (desktop), 3.10 / 2.13.0+cpu (VPS), pytest, PowerShell chain, bash watcher.

**Spec:** `docs/superpowers/specs/2026-12-26-exp092-three-move-full-batch-design.md` (approved 2026-12-26 for the build).

## Global Constraints

- Nothing runs on the desktop or laptop during the build. The launcher refuses without a go file that I create only on Michael's own word.
- Arms D2g (target depth 2) and D3g (3): batch 222, 32,000 to 40,000, seeds 0 to 11, sync 100, probe 250, draws 1, walks 30, readout wide, hidden 512. Legs of 1,000 updates.
- Search: J4V, mode C, k 4, goal check 4, no-revisit. Random: 800 cubes, budget 31, EXP-087's 200 first. Depths 9 and 11: EXP-075 held-out, 200 cubes, 2*depth+3.
- Claim 1 random: mean >= 0.02, p < 0.025. Claims 2 (depth 11) and 3 (depth 9): mean >= 0.02, p < 0.0125.
- Gate T > 0.13564. Gate W > -0.03 on the shared 200. Gate E within 2 solves. Pre-flight stops above 96 h.
- One mismatch stops the chain, is never retried, and discards the run.
- One `git_commit` across desktop records. CPU golden tests stay byte-identical.
- No em-dashes; plain commit messages without trailers; explicit paths; explicit timeouts.

## Rulings

- Held-out sets, exclusion set, probe and Gate T's leaf distances come from laptop-built bundles, not rebuilt per process. Why: the old path builds nearly the full table per process, the job that crashed this desktop. Cost if wrong: a wrong bundle, caught by the walk replay ending at D40k's tracked state and by the held-out sets' use in Gate E and the tests.
- The VPS computes the expected cube hashes before the run and ships them, so the desktop stops at the first bad leg; the VPS compares again at the end. Cost if wrong: none.
- GPU processes run with deterministic algorithms on and rocBLAS atomics off (`ROCBLAS_DEFAULT_ATOMICS_MODE=0`). Why: rocBLAS documents its atomics as non-deterministic. Cost if wrong: some speed, which the pre-flight measures.
- JSON inputs are hashed with CRLF read as LF, since git may rewrite line endings on Windows. Cost if wrong: a flip between those two forms goes unseen, harmless to JSON.
- A copy killed between its checkpoint and its log entry restarts from the leg's start (recorded). Cost: up to 1,000 updates.
- Inputs are built from an earlier commit than the run, so the one-commit rule covers desktop records only; inputs are held by the manifest.
- The laptop fallback (spec section 9) is not built now: it is EXP-091's drivers with the target depth and sets changed, and is built only if a gate sends the run there. Cost if wrong: about a session of delay then.
- A child process that raises is a crash (stop, ask), never "the GPU does not repeat". Only two finished copies that differ fail Gate D or X. Cost if wrong: a config fault would send the run to the laptop.
- The 95% interval is the paired t interval, mean +/- 2.201 sd / sqrt(12). No scipy; the claims keep the exact sign-flip test. Cost if wrong: a reported line.
- The launcher refuses while any `blender.exe` runs (BAP renders, per BAP's own runner). Cost if wrong: another program's GPU use slows the run.
- `claim()` and the verdict rows take differences only, so the laptop path can reuse them.

## Interfaces

- **Exit codes** (`proc.py`): 0 done, 3 paused, 5 mismatch, 6 gate failed (desktop out), 7 stop and ask, anything else a crash.
- **Latch:** `outputs/MISMATCH.json`, written on exit 5. Every stage refuses while it exists.
- **Checkpoints per leg from S to E:** `cells.checkpoints(S, E)` gives S+1, S+251, S+501, S+751, E. Each check is `{"update", "hash": {judge, jt, opt, walk, generator}, "batches"}`, where `batches` is a running sha256 over every batch since the previous checkpoint.
- **Records in `outputs/`:** `exp092_gateB.json`, `exp092_gateE.json`, `exp092_gatec_s{s}.json`, `exp092_gateD.json`, `exp092_preflight.json`, `exp092_X_{arm}_s{s}_u{end}.json`, `exp092_{arm}_u40000_s{s}.json`, `exp092_J4V-{judge}_{rand|d11|d9}_s{s}.json`, `exp092_H_J4V-{judge}_rand_s{s}.json`.
- **Inputs in `outputs/inputs/`:** `start_s{s}/`, `exp092_bundle_s{s}.json`, `exp092_cubes_s{s}.json`, `exp092_walks_s{s}.json`, `exp092_bfs_ref.json`. Hash list: `inputs_manifest.json` beside the drivers. Memory result: `gatem.json` beside the drivers.
- **Trust chain for files made on the desktop:** the handover copies the three `.pt` files byte for byte and changes only `state.json`; its GPU generator state is made in two processes and compared. Each leg hashes its start at load and at exit against the last matched hash. Each search does the same with its judge.

## Review Focus

- A machine restart between the leg record, the promotion of copy a, and the cleanup: no lost, repeated or skipped leg.
- Both copies reading one bad input: caught by the manifest, not by the twin check.
- A relaunch after a mismatch: must refuse.
- A pause at any point: exit 3, no STOP, no alert, same result as a straight run.
- A crash, or a restart Windows does not record as planned: never relaunched automatically.

---

### Task 1: `on_batch` hook; cells, manifest, checkpoint hashing
**Files:** `src/neuromorphic/training/value_iteration.py`; `cells.py`, `inputs.py`; `tests/experiments/test_exp092.py`; `tests/training/test_value_iteration.py`.
**Produces:** `on_batch(update, states)`, called after the step; `inputs.file_sha(path)`, `inputs.check(paths, manifest)`, `inputs.ckpt_hashes(dir) -> {judge, jt, opt, walk, generator, update}`, `inputs.batch_sha(states)`; `cells.checkpoints(start, end)`.
Tests: hook sees exactly the trained states and leaves the run byte-identical; one flipped bit in each checkpoint part changes only that part's hash; a changed input byte fails `check`.

### Task 2: laptop preparation and VPS walk hashes
**Files:** `prepare.py` (cube sets, bundles, BFS hash, start files), `bfs.py`, `walks.py`, `manifest.py`.
Tests: the 200 come first, no repeats, no solved cube; the walk hashes equal what `train_judge` logs through the hook; a wrong exclusion set fails the end-state check.

### Task 3: handover (Gate C), one-copy leg, twin driver (Gate X)
**Files:** `handover.py`, `leg.py`, `twin.py`.
Tests: legs equal a straight run; a flipped weight bit in one copy, or a changed training cube in both, stops the run; relaunch refuses; pause and kill points resume to the same result.

### Task 4: search cells and Gates B, E, D, pre-flight
**Files:** `search.py`, `gates.py`, `run.py`.
Tests: moves recorded; the first 200 of 800 equal a 200-cube cell; policy loader equals EXP-070's; each gate fails on its defect.

### Task 5: VPS verification and aggregate
**Files:** `verify.py`, `aggregate.py`.
Tests: a changed move, a false solve, and a differing repeat fail Gate H; every verdict row, the bar edge, gate precedence, mixed commits.

### Task 6: chain, launch, pause, resume, status, watcher, finish
Tests by text checks and a stubbed ssh: go file, memory record, clean restart relaunches, crash or dirty restart does not, pause is quiet, a mismatch pushes.

### After the build
Whole-branch review by a fresh reviewer, one fix pass, chunked full suite, merge `--no-ff`, push, card and log. Then wait: MemTest and the laptop session need Michael, and the desktop needs a separate go.
