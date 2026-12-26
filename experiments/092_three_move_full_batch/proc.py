"""EXP-092 process handling: exit codes, the pause file, the mismatch latch, and the environment
every GPU process runs in.

Exit codes: 0 done, 3 paused, 5 mismatch (latched: every later stage refuses, no retry), 6 a gate
failed and the desktop is out, 7 stop and ask Michael. Anything else is a crash. A crash is never
read as "the two copies differ".
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]
inputs = cells.load("exp092_inputs", HERE / "inputs.py")

from neuromorphic.training.device import setup_device  # noqa: E402

DONE, PAUSED, MISMATCH, GATE, ASK = 0, 3, 5, 6, 7
# rocBLAS documents its atomics as non-deterministic; both must be set before torch loads.
GPU_ENV = {"ROCBLAS_DEFAULT_ATOMICS_MODE": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


class Stop(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def check_pause() -> None:
    if cells.pause_file().exists():
        raise Stop(PAUSED, "paused")


def latch_path() -> Path:
    return Path(cells.OUT) / cells.LATCH


def check_latch() -> None:
    if latch_path().exists():
        raise Stop(MISMATCH, f"an earlier mismatch discarded this run: "
                             f"{latch_path().read_text().strip()}")


def mismatch(msg) -> Stop:
    p = latch_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(json.dumps({"mismatch": msg}) + "\n")
    return Stop(MISMATCH, msg)


def setup(device) -> torch.device:
    """The run's device. The CPU path is untouched; a GPU gets fp32 and deterministic kernels."""
    torch.set_num_threads(1)
    dev = setup_device(str(device))
    if dev.type != "cpu":
        missing = [k for k, v in GPU_ENV.items() if os.environ.get(k) != v]
        if missing:
            raise Stop(ASK, f"environment not set for a deterministic GPU: {missing}")
        torch.use_deterministic_algorithms(True, warn_only=True)
    return dev


def stamp(device) -> dict:
    """Fields every record carries."""
    dev = torch.device(device)
    g81 = cells.load("exp088_gatec_for_92", cells.E88 / "gatec.py").g81
    return {"device": str(device),
            "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "deterministic": dev.type == "cpu" or torch.are_deterministic_algorithms_enabled(),
            "git_commit": g81._git_commit()}


def write_json(path, rec) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def spawn(script, *argv) -> int:
    """Run one unit of work in a new process and return its exit code."""
    env = {**os.environ, **GPU_ENV, "PYTHONPATH": str(cells.REPO / "src"),
           "PYTHONFAULTHANDLER": "1"}
    cmd = [sys.executable, "-u", str(HERE / script), *[str(a) for a in argv]]
    return subprocess.run(cmd, cwd=cells.REPO, env=env).returncode


def raise_for(code, what) -> None:
    if code == DONE:
        return
    if code == PAUSED:
        raise Stop(PAUSED, "paused")
    if code == MISMATCH:
        raise mismatch(f"{what}: a hash check failed inside the process; see the stage log")
    if code == ASK:
        raise Stop(ASK, f"{what}: setup problem; see the stage log")
    raise Stop(1, f"{what}: the process crashed with exit code {code}")


def main_guard(fn) -> None:
    """Run a script body, turning Stop and InputMismatch into exit codes."""
    try:
        fn()
    except Stop as e:
        print(f"STOP {e.code}: {e}", flush=True)
        raise SystemExit(e.code)
    except inputs.InputMismatch as e:
        print(f"STOP {MISMATCH}: {mismatch(str(e))}", flush=True)
        raise SystemExit(MISMATCH)
    except inputs.InputMissing as e:
        print(f"STOP {ASK}: {e}", flush=True)
        raise SystemExit(ASK)
