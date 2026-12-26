"""EXP-092 Gates B, E and D and the timing pre-flight, in that order (spec section 6). Gate M (the
memory test) is Michael's and is recorded in gatem.json; Gate C is handover.py.

A gate that measures and fails exits 6 (the desktop is out) or, for Gate E and the pre-flight, 7
(ask Michael). A process that crashes inside a gate is a crash, not a gate result, except in Gate
B, whose whole question is whether the build crashes.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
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
twin = cells.load("exp092_twin", HERE / "twin.py")
search = cells.load("exp092_search", HERE / "search.py")


def _rec(name):
    p = Path(cells.OUT) / name
    return json.loads(p.read_text()) if p.exists() else None


def gate_m_bad(rec) -> list[str]:
    """What is wrong with the memory-test record Michael's result was written into."""
    if rec is None:
        return ["no memory test recorded (gatem.json)"]
    bad = []
    if rec.get("pass") is not True or rec.get("errors") != 0:
        bad.append("the memory test did not pass with zero errors")
    if not isinstance(rec.get("passes"), int) or rec["passes"] < cells.MEM_PASSES:
        bad.append(f"fewer than {cells.MEM_PASSES} passes")
    if rec.get("pair") not in ("A1+B1", "A2+B2"):
        bad.append("no stick pair named")
    if len(set(rec.get("sticks") or [])) != 2:
        bad.append("the two tested sticks are not named (sticks: slot and serial number)")
    if rec.get("speed") != cells.MEM_SPEED:
        bad.append(f"memory not at {cells.MEM_SPEED}")
    return bad


def gate_m() -> None:
    rec = json.loads(cells.GATE_M.read_text()) if cells.GATE_M.exists() else None
    bad = gate_m_bad(rec)
    if bad:
        raise proc.Stop(proc.ASK, f"Gate M: {bad}")


def bfs_once() -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-u", str(HERE / "bfs.py")], capture_output=True,
                       text=True, cwd=cells.REPO)
    lines = [x for x in r.stdout.splitlines() if x.startswith("BFS ")]
    return r.returncode, lines[-1] if lines else ""


def gate_b(device) -> None:
    rec = _rec(cells.GATE_B)
    if rec is None or (rec["pass"] and len(rec["runs"]) < cells.BFS_RUNS):
        inputs.check([cells.bfs_ref_path()])
        want = json.loads(cells.bfs_ref_path().read_text())["line"]
        runs = rec["runs"] if rec else []
        while len(runs) < cells.BFS_RUNS:
            proc.check_pause()
            code, line = bfs_once()
            runs.append({"exit": code, "ok": code == 0 and line == want, "line": line})
            rec = {"pass": all(r["ok"] for r in runs), "runs": runs, **proc.stamp(device)}
            proc.write_json(Path(cells.OUT) / cells.GATE_B, rec)
            print(f"  Gate B {len(runs)}/{cells.BFS_RUNS} {'ok' if runs[-1]['ok'] else runs[-1]}",
                  flush=True)
            if not rec["pass"]:
                break
    if not rec["pass"]:
        raise proc.Stop(proc.GATE, f"Gate B failed on build {len(rec['runs'])}")


def published(judge, kind, seed) -> int:
    """The published solved count of a Gate E cell, from its tracked record."""
    if kind == "rand200":
        rec = json.loads((Path(cells.E88_OUT)
                          / cells.c88.set_cell_name(judge, "rand", seed)).read_text())
    else:
        arm = {"X16k": "J4V-X16k", "X4k": "J4V-X"}[judge]
        rec = json.loads((Path(cells.E83_OUT) / f"exp083_{arm}_d9_s{seed}.json").read_text())
    if rec["n"] != 200 or rec.get("limit_states") is not None:
        raise RuntimeError(f"{judge} {kind} s{seed}: the reference is not a full 200-cube cell")
    return int(rec["solved"])


def gate_e(device) -> None:
    rec = _rec(cells.GATE_E)
    if rec is None:
        rows = []
        for judge, kind, seed in cells.gate_e_picks():
            r = search.spawn_cell(judge, kind, seed, device, f"exp092_E_{judge}_{kind}_s{seed}.json")
            want = published(judge, kind, seed)
            rows.append({"judge": judge, "kind": kind, "seed": seed, "solved": r["solved"],
                         "published": want, "ok": abs(r["solved"] - want) <= cells.GATE_E_TOL})
            print(f"  Gate E {judge} {kind} s{seed}: {r['solved']} vs {want}", flush=True)
        rec = {"pass": all(r["ok"] for r in rows), "cells": rows, **proc.stamp(device)}
        proc.write_json(Path(cells.OUT) / cells.GATE_E, rec)
    if not rec["pass"]:
        raise proc.Stop(proc.ASK, f"Gate E: a cell is more than {cells.GATE_E_TOL} solves off: "
                                  f"{[r for r in rec['cells'] if not r['ok']]}")


def _two_legs(arm, name, device) -> list[dict]:
    """GATE_D_UPDATES of one arm as the run trains them: a full leg, then the start of the next
    in another process. Returns both logs."""
    seed, root = cells.GATE_D_SEED, Path(cells.OUT) / "gated" / f"{arm}_{name}"
    mid, end = cells.START + cells.LEG, cells.START + cells.GATE_D_UPDATES
    first = Path(cells.OUT) / cells.gatec_name(seed)
    twin.start_copy(arm, seed, cells.handover_dir(seed), first, root / "leg1", cells.START, mid,
                    device)
    one = twin.read_log(root / "leg1")
    hash_file = root / "leg1_hash.json"
    proc.write_json(hash_file, {"hash": one["checks"][-1]["hash"]})
    twin.start_copy(arm, seed, root / "leg1" / "ck", hash_file, root / "leg2", mid, end, device)
    return [one, twin.read_log(root / "leg2")]


def gate_d(device) -> None:
    rec = _rec(cells.GATE_D)
    if rec is None:
        bad, walls = [], {}
        mid, end = cells.START + cells.LEG, cells.START + cells.GATE_D_UPDATES
        for arm in cells.ARMS:
            a, b = _two_legs(arm, "a", device), _two_legs(arm, "b", device)
            for i, (lo, hi) in enumerate(((cells.START, mid), (mid, end))):
                bad += [f"{arm}: {x}" for x in twin.compare(a[i], b[i], lo, hi)]
            walls[arm] = a[0]["wall_s"]
            print(f"  Gate D {arm} {'repeats' if not bad else bad[:3]}", flush=True)
        cellsab = [search.spawn_cell("D40k", "rand", cells.GATE_D_SEED, device,
                                     f"exp092_D_rand_{x}.json") for x in "ab"]
        bad += [f"search: {k}" for k in search.differences(*cellsab)]
        rec = {"pass": not bad, "bad": bad, "leg_wall_s": walls,
               "search_wall_s": cellsab[0]["wall_s"], **proc.stamp(device)}
        proc.write_json(Path(cells.OUT) / cells.GATE_D, rec)
        shutil.rmtree(Path(cells.OUT) / "gated", ignore_errors=True)
    if not rec["pass"]:
        raise proc.Stop(proc.GATE, f"Gate D: the GPU does not repeat itself: {rec['bad'][:3]}")


def project(s_per_update, rand_wall_s, overhead_s) -> float:
    """Hours for the whole run from measured speeds: every leg twice, and the search cells scaled
    from the measured 800-cube cell by cubes times move budget."""
    n, updates = len(list(cells.SEEDS)), cells.END - cells.START
    train = 2 * n * updates * sum(s_per_update.values())
    train += 2 * n * len(cells.ARMS) * len(cells.legs()) * overhead_s
    per = {d: rand_wall_s * (200 / cells.N_RANDOM) * (2 * d + 3) / cells.BUDGET
           for d in cells.DEPTHS}
    cells_s = (2 * n + 6) * rand_wall_s + 2 * n * sum(per.values())
    return (train + cells_s) / 3600


def preflight(device) -> None:
    import time
    rec = _rec(cells.PREFLIGHT)
    if rec is None:
        seed, speed, over = cells.GATE_D_SEED, {}, []
        end = cells.START + cells.PREFLIGHT_UPDATES
        for arm in cells.ARMS:
            work = Path(cells.OUT) / "preflight" / arm
            shutil.rmtree(work, ignore_errors=True)
            t0 = time.time()
            twin.start_copy(arm, seed, cells.handover_dir(seed),
                            Path(cells.OUT) / cells.gatec_name(seed), work, cells.START, end,
                            device)
            wall = twin.read_log(work)["wall_s"]
            speed[arm] = wall / cells.PREFLIGHT_UPDATES
            over.append(time.time() - t0 - wall)
        shutil.rmtree(Path(cells.OUT) / "preflight", ignore_errors=True)
        hours = project(speed, _rec(cells.GATE_D)["search_wall_s"], max(over))
        rec = {"s_per_update": speed, "overhead_s": max(over), "projected_h": hours,
               "max_h": cells.PREFLIGHT_MAX_H, "launch_ok": hours <= cells.PREFLIGHT_MAX_H,
               **proc.stamp(device)}
        proc.write_json(Path(cells.OUT) / cells.PREFLIGHT, rec)
        print(f"  pre-flight: {speed} s per update, about {hours:.0f} h in all", flush=True)
    approved = (Path(cells.OUT) / "exp092_preflight_approved.txt").exists()
    if not rec["launch_ok"] and not approved:
        raise proc.Stop(proc.ASK, f"pre-flight projects {rec['projected_h']:.0f} h, over "
                                  f"{cells.PREFLIGHT_MAX_H:.0f}")
