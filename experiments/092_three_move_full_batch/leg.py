"""EXP-092: one copy of one training leg, in its own process (spec section 5, check 1).

It checks its inputs and its start against the recorded hashes, trains from the start to the leg's
end in a private work folder, and after every checkpoint logs the hash of the weights, target
network, optimizer and both random states, plus the hash of every cube trained on since the last
checkpoint. Before exiting it checks the inputs and the start again. twin.py compares two copies.

Pause: at a checkpoint that is not the leg's last, the stop file ends the process with code 3; a
relaunch continues from that checkpoint. A copy killed between its files and its log starts again
from the leg's start, and the log says so; the twin comparison still guards it. But files that
changed after a clean pause or after the copy was done are corruption: a mismatch, never a retry.

`--record` instead writes the arm's final training record (margin, drift) from its matched judge.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
proc = cells.load("exp092_proc", HERE / "proc.py")

import torch  # noqa: E402

from neuromorphic.envs.cube import N_ACTIONS  # noqa: E402
from neuromorphic.training import value_iteration as vi  # noqa: E402

t75 = cells.load("exp075_train_for_92", cells.c75.HERE / "train.py")
gatec88 = cells.load("exp088_gatec_for_92", cells.E88 / "gatec.py")
_UPDATE = re.compile(r"update (\d+): loss (\S+)")


def _resumable(work, log) -> bool:
    ck = work / "ck"
    try:
        if not log["checks"]:
            return False
        last = log["checks"][-1]
        return inputs.ckpt_update(ck) == last["update"] and inputs.ckpt_hashes(ck) == last["hash"]
    except Exception:  # a torn file from a kill: anything unreadable restarts the copy
        return False


def _open(work, start_dir, start_hash, start) -> dict:
    """The copy's log, with its checkpoint folder ready to train from."""
    path, ck = work / "log.json", work / "ck"
    log = None
    if path.exists():
        try:
            log = json.loads(path.read_text())
        except ValueError:
            pass
    if log and log["start_hash"] == start_hash:
        if _resumable(work, log):
            if log.pop("paused", False):
                proc.write_json(path, log)  # from here on a kill may tear the files again
            return log
        if log.get("paused") or log["done"]:
            raise inputs.InputMismatch(f"{work} changed on disk after it was safely stored")
    restarts = (log or {}).get("restarts", 0) + int(work.exists())
    shutil.rmtree(work, ignore_errors=True)
    ck.mkdir(parents=True)
    for n in inputs.CKPT_FILES:
        shutil.copyfile(Path(start_dir) / n, ck / n)
    log = {"start_hash": start_hash, "start": start, "checks": [], "restarts": restarts,
           "wall_s": 0.0, "done": False}
    proc.write_json(path, log)
    return log


def _check_start(start_dir, start_hash, start) -> None:
    if inputs.ckpt_update(start_dir) != start:
        raise inputs.InputMismatch(f"{start_dir} is at update {inputs.ckpt_update(start_dir)}, "
                                   f"not {start}")
    if inputs.ckpt_hashes(start_dir) != start_hash:
        raise inputs.InputMismatch(f"{start_dir} differs from its last matched hash")


def run_copy(arm, seed, start_dir, start_hash, work, start, end, device) -> dict:
    proc.check_pause()
    dev = proc.setup(device)
    work, start_dir = Path(work), Path(start_dir)
    files = inputs.train_inputs(seed)
    inputs.check(files)
    _check_start(start_dir, start_hash, start)
    log = _open(work, start_dir, start_hash, start)
    if log["done"]:
        return log
    bundle, digest = inputs.Bundle(seed), inputs.BatchDigest()
    judge = cells.c75.make_judge(seed, cells.SRC_ARM, cells.E75_OUT)

    mark = [time.time()]

    def on_log(msg):
        print(f"{arm} s{seed} {msg}", flush=True)
        m = _UPDATE.match(msg)
        n = int(m.group(1)) + 1
        log["checks"].append({"update": n, "hash": inputs.ckpt_hashes(work / "ck"),
                              "batches": digest.take()})
        log["loss_last"] = float(m.group(2))
        log["wall_s"] += time.time() - mark[0]  # over every session of a paused copy
        mark[0] = time.time()
        proc.write_json(work / "log.json", log)
        if n < end and cells.pause_file().exists():
            proc.write_json(work / "log.json", {**log, "paused": True})
            proc.check_pause()

    vi.train_judge(
        judge, t75.VI_ARM, n_updates=end, batch=cells.BATCH, max_len=cells.max_len_schedule(),
        n_actions=N_ACTIONS, exclude=bundle.exclude, probe=bundle.probe, seed=seed,
        sync_every=cells.SYNC_EVERY, probe_every=cells.PROBE_EVERY, draws=cells.DRAWS,
        ckpt_dir=work / "ck", log=on_log, device=device, target_depth=cells.TARGET_DEPTH[arm],
        on_batch=lambda u, states: digest.add(states))
    inputs.check(files)
    _check_start(start_dir, start_hash, start)
    log.update(done=True, batch=cells.BATCH,
               target_depth=cells.TARGET_DEPTH[arm], **proc.stamp(dev))
    proc.write_json(work / "log.json", log)
    return log


def record(arm, seed, want_hash, device) -> dict:
    """The final training record, from the arm's last matched checkpoint."""
    dev = proc.setup(device)
    files, ck = inputs.train_inputs(seed), cells.arm_dir(arm, seed)
    inputs.check(files)
    _check_start(ck, want_hash, cells.END)
    judge = cells.c75.make_judge(seed, cells.SRC_ARM, cells.E75_OUT)
    judge.load_state_dict(torch.load(ck / "judge.pt", map_location="cpu"))
    judge.eval()
    drift = t75._encoder_drift(judge, cells.SRC_ARM, seed, cells.E75_OUT)
    bundle = inputs.Bundle(seed)
    gate_l = gatec88.measure(judge.to(dev), bundle.probe, bundle.distance(), seed)
    legs = [json.loads((Path(cells.OUT) / cells.twin_name(arm, seed, b)).read_text())
            for _, b in cells.legs()]
    n = cells.END - cells.START
    rec = {"arm": arm, "seed": seed, "n_updates": cells.END, "batch": cells.BATCH,
           "target_depth": cells.TARGET_DEPTH[arm], "max_len_schedule": cells.SCHEDULE_LABEL,
           "sync_every": cells.SYNC_EVERY, "probe_every": cells.PROBE_EVERY,
           "draws": cells.DRAWS, "hash": want_hash,
           "judge_sha256": inputs.file_sha(ck / "judge.pt"), "gate_l": gate_l,
           "encoder_drift": drift, "loss_last": legs[-1]["loss_last"],
           "s_per_update": sum(x["wall_s"][0] for x in legs) / n,
           "restarts": sum(sum(x["restarts"]) for x in legs), **proc.stamp(dev)}
    inputs.check(files)
    _check_start(ck, want_hash, cells.END)
    proc.write_json(Path(cells.OUT) / cells.train_name(arm, seed), rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=cells.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--hash-file", type=Path, required=True, help="the start's matched hash")
    ap.add_argument("--start-dir", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    want = json.loads(a.hash_file.read_text())["hash"]
    if a.record:
        record(a.arm, a.seed, want, a.device)
    else:
        run_copy(a.arm, a.seed, a.start_dir, want, a.work, a.start, a.end, a.device)


if __name__ == "__main__":
    proc.main_guard(main)
