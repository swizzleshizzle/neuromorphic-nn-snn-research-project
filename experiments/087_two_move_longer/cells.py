"""EXP-087 cells: EXP-086's arm D continued from update 24,000 to 32,000 on the laptop CPU, with
every training setting unchanged, against D at 24,000 (reused, Gate R checks the reuse). Plus
uniformly random cubes at one fixed budget of 31 moves for D32k, D24k and EXP-085's O at 24,000.
Distance-to-solved draws the fixed-depth sets, checks the random set is uniform (Gate S) and
labels results afterwards; it never enters training or the search.

Spec: docs/superpowers/specs/2026-12-05-exp087-two-move-longer-random-cubes-design.md.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E86 = REPO / "experiments" / "086_two_step_targets"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c86 = _load("exp086_cells", E86 / "cells.py")
c85, c75 = c86.c85, c86.c75

ARM = "D"
JUDGES = ("D32k", "D24k", "O24k")
START = 24000
END = 32000
# Spec section 2: a record at 28,000, a snapshot at 31,751 for Gate H (b), a record at 32,000.
LEGS = (28000, 31751, 32000)
RECORD_LEGS = (28000, 32000)
SNAP_UPDATE = 31751

# EXP-086's training settings, unchanged.
SRC_ARM = c86.SRC_ARM
TARGET_DEPTH = c86.TARGET_DEPTH
BATCH = c86.BATCH
SYNC_EVERY = c86.SYNC_EVERY
PROBE_EVERY = c86.PROBE_EVERY
DRAWS = c86.DRAWS
SCHEDULE_LABEL = c86.SCHEDULE_LABEL
max_len_schedule = c86.max_len_schedule

DEPTHS = (9, 11)
# Spec section 2: one budget for every random cube, the fixed-depth rule at God's number.
BUDGET_DEPTH = 14
BUDGET = 2 * BUDGET_DEPTH + 3
N_RANDOM = 200
RANDOM_BASE = 87_000_000
GATE_S_TOL = 0.03
BANDS = ("<=9", "10", "11", "12", ">=13")
# States at each distance on the 6-move 2x2, measured 2026-12-05 from the unbounded BFS table;
# pinned by a slow test.
CUBE_COUNTS = {0: 1, 1: 6, 2: 27, 3: 120, 4: 534, 5: 2256, 6: 8969, 7: 33058, 8: 114149,
               9: 360508, 10: 930588, 11: 1350852, 12: 782536, 13: 90280, 14: 276}

DEVICE = "cpu"
SEEDS = c75.EVAL_SEEDS
H_SEED = 87
OUT = HERE / "outputs"
E86_OUT = c86.OUT
E85_OUT = c86.E85_OUT
E82_OUT = c86.E82_OUT
E75_OUT = c86.E75_OUT
GATE_S_NAME = "exp087_gate_s.json"
PREFLIGHT_NAME = "exp087_preflight.json"


def _out(out):
    return OUT if out is None else Path(out)


def arm_root(out=None) -> Path:
    return _out(out) / f"arm_{ARM}"


def ckpt_dir(seed: int, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, arm_root(out))


def snap_dir(seed: int, out=None) -> Path:
    return ckpt_dir(seed, out) / f"snap_u{SNAP_UPDATE}"


def judge_root(judge: str, out=None) -> Path:
    if judge == "D32k":
        return arm_root(out)
    if judge == "D24k":
        return c86.arm_root(E86_OUT)
    if judge == "O24k":
        return c85.arm_root("O", E85_OUT)
    raise ValueError(f"unknown judge {judge!r}; valid: {JUDGES}")


def judge_updates(judge: str) -> int:
    judge_root(judge)  # validates the name
    return END if judge == "D32k" else START


def gatec_name(seed: int) -> str:
    return f"exp087_gatec_s{seed}.json"


def record_name(update: int, seed: int) -> str:
    return f"exp087_{ARM}_u{update}_s{seed}.json"


def search_name(judge: str, depth: int, seed: int) -> str:
    return f"exp087_J4V-{judge}_d{depth}_s{seed}.json"


def random_name(judge: str, seed: int) -> str:
    return f"exp087_J4V-{judge}_rand_s{seed}.json"


def set_name(seed: int) -> str:
    return f"exp087_randset_s{seed}.json"


def h_search_name(kind: str, seed: int) -> str:
    return f"exp087_H_J4V-D32k_{kind}_s{seed}.json"


def h_train_name(seed: int) -> str:
    return f"exp087_Hb_{ARM}_s{seed}.json"


def r_train_name(seed: int) -> str:
    return f"exp087_R_{ARM}_s{seed}.json"


def r_search_name(depth: int, seed: int) -> str:
    return f"exp087_R_J4V-D24k_d{depth}_s{seed}.json"
