# EXP-092 runbook

Spec: `docs/superpowers/specs/2026-12-26-exp092-three-move-full-batch-design.md`. **Nothing runs on the
desktop, not even a timing test, before Michael is home and says go in their own words.** The laptop
also needs a yes first.

1. **Memory test (Michael):** MemTest86, 4 passes, 2133: A1+B1 alone, then A2+B2 alone. Both pass:
   leave A2+B2 in. Write the result to `gatem.json` here, for example
   `{"pass": true, "errors": 0, "passes": 4, "pair": "A2+B2", "speed": 2133,
   "sticks": ["SLOT SERIAL", "SLOT SERIAL"], "photos": "where they are"}`,
   and commit it. Fill `sticks` with the passing pair installed, one entry per stick, from
   `Get-CimInstance Win32_PhysicalMemory` (`DeviceLocator`, a space, `SerialNumber`); check there that
   `ConfiguredClockSpeed` reads exactly 2133, which the chain requires. Neither passes: the laptop fallback (spec section 9), which is not built yet.
2. **Laptop, about 30 minutes, plugged in:** pull this commit, run `prepare.py`, copy
   `outputs/inputs/` to the same folder on the VPS.
3. **VPS:** check the load first. Run `walks.py` (about 95 s per seed, 19 minutes), then `manifest.py`. Commit
   `inputs_manifest.json` and everything in `outputs/inputs/` with `git add -f`, except `jt.pt` and
   `opt.pt`, which stay untracked. Push.
4. **Desktop, after go:** pull into `D:\gpu083\repo`; copy each `outputs/inputs/start_s*/jt.pt` and
   `opt.pt` there. Check no render is queued. Create `D:\gpu083\go092.txt`, run `launch092.ps1`.
5. **Watch:** run `watch092.sh` in the background on the VPS and re-arm it on exit 5. Clear
   `/root/scratch/exp092/done` only after a stop has been dealt with.
6. **Pause and resume:** `pause092.ps1`, `resume092.ps1`.
   **Agent hours (Michael, 2026-12-30, on the admin page, relayed by the Project Manager):** the run
   pauses outside the desktop's agent hours, Mon-Fri 9 AM to 5 PM ET at the time of writing. Request
   the pause at about 4:20 PM: a search cell can take about 30 minutes to end, and copying and
   checking need time after that; training stops in about 2. Measured stop times replace this. Resume after 9 AM on the next weekday. Nothing does this automatically yet: arrange it
   before the first start. These hours are not a go; steps 1 and 4 still apply.
7. **A stop is never retried without Michael.** MISMATCH and GATE FAILED mean the laptop. CRASH and a
   dirty restart mean wait; `launch092.ps1` then refuses until `D:\gpu083\crash_ok092.txt` exists,
   created only when Michael has decided to continue. ASK is a question for them. After a MISMATCH, copy `outputs/MISMATCH.json`
   here too: `aggregate.py` then prints the VOID verdict.
8. **Verdict:** `finish092.sh` runs on the VPS by itself when the chain is done.

One commit covers every desktop record, so do not pull there between launches.

## Moving to another machine

Michael also wants the run "ready to satchel over to another device by the time the agent hours
window closes" (same decision). **Not built, and the current plan does not allow it:** the chain
accepts only the RX 9070 XT, and the aggregator refuses records from any other GPU.

- **Never mid-leg.** Both copies of a leg must match bit for bit, which different GPUs are not
  expected to do.
- **Not leg by leg either.** The checkpoint could be loaded elsewhere, but a judge would then be
  trained partly on each machine, and the two arms could get different mixes.
- **Whole seeds can be split.** Both arms of a seed, with all their training and searches, stay on
  one machine, so each paired difference is within one machine. A seed is about 4.5 h on the
  desktop (estimate). At 5 PM a started seed waits for the next window, and seeds not yet started
  can run elsewhere.
- **A speed test elsewhere is not a run.** Keep its records out of this experiment's `outputs/`:
  `run.py` stops on records from another commit, and `aggregate.py` refuses the whole result if one
  record comes from another commit, torch version or GPU.
- **Needed first, also for running all of it on another GPU:** a dated spec amendment that Michael approves before any result exists, with the
  rule that assigns seeds to machines; a chain for Linux and NVIDIA; Gates E and D and the pre-flight
  passed on each machine; an aggregator whose GPU
  rule fits the plan (the new card, or one machine per seed). Ask Michael for these as one question.
