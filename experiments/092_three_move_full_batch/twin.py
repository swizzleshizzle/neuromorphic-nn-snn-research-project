"""EXP-092 Gate X: every leg trained twice, in two processes, and compared (spec section 5).

Per arm and seed, in legs of 1,000 updates: copy a, then copy b, from the same matched start. Every
checkpoint's hashes must agree between the copies, and the cube and walk hashes must also equal the
VPS's list (walks.py). Then the leg's record is written, copy a becomes the arm's checkpoint, and
the next leg starts from it. Any difference latches MISMATCH: no retry, no best of three.

A restart between the record and the promotion is safe: the record is the commit point, and the
next launch finishes the promotion from copy a, whose hash it checks.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")
proc = cells.load("exp092_proc", HERE / "proc.py")


def start_copy(arm, seed, start_dir, hash_file, work, start, end, device) -> None:
    """One copy of one leg in a new process; returns when it is done."""
    code = proc.spawn("leg.py", "--arm", arm, "--seed", seed, "--device", device, "--start-dir",
                      start_dir, "--hash-file", hash_file, "--work", work, "--start", start,
                      "--end", end)
    proc.raise_for(code, f"{arm} s{seed} to {end} ({Path(work).name})")


def read_log(work) -> dict:
    return json.loads((Path(work) / "log.json").read_text())


def compare(a, b, start, end) -> list[str]:
    """Every way two finished logs of one leg can differ."""
    bad = []
    want = cells.checkpoints(start, end)
    for name, log in (("a", a), ("b", b)):
        if not log["done"] or [c["update"] for c in log["checks"]] != want:
            bad.append(f"copy {name} did not log every checkpoint")
    if a["start_hash"] != b["start_hash"]:
        bad.append("the copies started from different hashes")
    for x, y in zip(a["checks"], b["checks"]):
        parts = [k for k in x["hash"] if x["hash"][k] != y["hash"].get(k)]
        parts += ["batches"] if x["batches"] != y["batches"] else []
        if parts:
            bad.append(f"update {x['update']}: {', '.join(parts)} differ")
    return bad


def against_walks(log, seed) -> list[str]:
    """The cubes this leg trained on against the VPS's independent list (Gate V, early)."""
    want = json.loads(cells.walks_path(seed).read_text())["checks"]
    bad = []
    for c in log["checks"]:
        w = want.get(str(c["update"]))
        if w is None or c["batches"] != w["batches"] or c["hash"]["walk"] != w["walk"]:
            bad.append(f"update {c['update']}: training cubes differ from the VPS's")
    return bad


def _promote(src, dst, want) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for n in inputs.CKPT_FILES:
        tmp = dst / (n + ".tmp")
        shutil.copyfile(src / n, tmp)
        tmp.replace(dst / n)
    if inputs.ckpt_hashes(dst) != want:
        raise proc.mismatch(f"{dst} differs from the matched copy after promotion")


def _is(ck, update, want) -> bool:
    try:
        return inputs.ckpt_update(ck) == update and inputs.ckpt_hashes(ck) == want
    except Exception:  # missing or torn by a kill during promotion
        return False


def matched_start(arm, seed) -> tuple[Path, Path, int]:
    """(folder, record holding its hash, update) of the last matched state, finishing a promotion
    a restart interrupted."""
    out = Path(cells.OUT)
    at = (cells.handover_dir(seed), out / cells.gatec_name(seed), cells.START)
    for a, b in cells.legs():
        path = out / cells.twin_name(arm, seed, b)
        if not path.exists():
            break
        rec = json.loads(path.read_text())
        if rec["equal"] is not True:
            raise proc.mismatch(f"{path.name} records a mismatch")
        at = (cells.arm_dir(arm, seed), path, b)
    folder, path, update = at
    want = json.loads(path.read_text())["hash"]
    if update != cells.START and not _is(folder, update, want):
        copy = cells.twin_dir(arm, seed, update) / "a" / "ck"
        if not _is(copy, update, want):
            raise proc.mismatch(f"{arm} s{seed}: the matched checkpoint at {update} is damaged")
        _promote(copy, folder, want)
    if update != cells.START:
        shutil.rmtree(cells.twin_dir(arm, seed, update), ignore_errors=True)
    return at


def run_leg(arm, seed, folder, hash_file, start, end, device) -> dict:
    root = cells.twin_dir(arm, seed, end)
    for name in ("a", "b"):
        proc.check_pause()
        start_copy(arm, seed, folder, hash_file, root / name, start, end, device)
    a, b = read_log(root / "a"), read_log(root / "b")
    bad = compare(a, b, start, end) + against_walks(a, seed)
    rec = {"arm": arm, "seed": seed, "start": start, "end": end, "equal": not bad, "bad": bad,
           "start_hash": a["start_hash"], "hash": a["checks"][-1]["hash"],
           "checks": a["checks"], "wall_s": [a["wall_s"], b["wall_s"]],
           "loss_last": a.get("loss_last"), "restarts": [a["restarts"], b["restarts"]],
           "batch": a["batch"], "target_depth": a["target_depth"],
           **{k: a[k] for k in ("device", "device_name", "torch_version", "deterministic",
                                "git_commit")}}
    proc.write_json(Path(cells.OUT) / cells.twin_name(arm, seed, end), rec)
    if bad:
        raise proc.mismatch(f"{arm} s{seed} leg to {end}: {bad[:3]}")
    return rec


def run_arm(arm, seed, device) -> None:
    out = Path(cells.OUT)
    if (out / cells.train_name(arm, seed)).exists():
        return
    folder, hash_file, at = matched_start(arm, seed)
    for a, b in cells.legs():
        if b <= at:
            continue
        rec = run_leg(arm, seed, folder, hash_file, a, b, device)
        folder, hash_file, at = matched_start(arm, seed)
        print(f"  {arm} s{seed} leg to {b} matched, {rec['wall_s'][0]:.0f} s", flush=True)
    code = proc.spawn("leg.py", "--record", "--arm", arm, "--seed", seed, "--device", device,
                      "--hash-file", hash_file)
    proc.raise_for(code, f"{arm} s{seed} record")


def run(device) -> None:
    for s in cells.SEEDS:
        if json.loads((Path(cells.OUT) / cells.gatec_name(s)).read_text())["pass"] is not True:
            raise proc.mismatch(f"Gate C did not pass for seed {s}")
    for s in cells.SEEDS:
        for arm in cells.ARMS:
            proc.check_pause()
            run_arm(arm, s, device)
