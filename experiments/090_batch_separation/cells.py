"""EXP-090 cells: EXP-087's arm D continued from update 32,000 to 40,000 with two-move targets at
batch 50 (arm D2s), on exactly EXP-089's D3 batches, against two reused references: EXP-089's
D3-40k (three-move targets, same batches) and EXP-088's D40k (two-move targets, batch 222). Scored
at 40,000 on depths 9 and 11 and EXP-087's random cubes. Depth 9 decides. Distance-to-solved labels
the sets; it never enters training or the search.

Spec: docs/superpowers/specs/2026-12-19-exp090-batch-separation-design.md.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E89 = REPO / "experiments" / "089_three_move_targets"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c89 = _load("exp089_cells_for_90", E89 / "cells.py")
c88 = c89.c88
E88 = c89.E88
c87, c86, c85, c75 = c88.c87, c88.c86, c88.c85, c88.c75

ARM = "D2s"
JUDGES = ("D2s-40k", "D3-40k", "D40k")
START = 32000
END = 40000
LEGS = (39751, 40000)
RECORD_LEGS = (40000,)
SNAP_UPDATE = 39751

# Spec section 2: D's settings with two-move targets at D3's batch.
SRC_ARM = c88.SRC_ARM
TARGET_DEPTH = 2
BATCH = 50
D_BATCH = c88.BATCH  # 222, for the test that a batch-222 replay cannot pass Gate V
# Gate R (train) replays EXP-089's D3, so it uses D3's own target and batch.
R_TARGET_DEPTH = 3
R_BATCH = 50
SYNC_EVERY = c88.SYNC_EVERY
PROBE_EVERY = c88.PROBE_EVERY
DRAWS = c88.DRAWS
SCHEDULE_LABEL = c88.SCHEDULE_LABEL
max_len_schedule = c88.max_len_schedule

DEPTHS = (9, 11)
BUDGET_DEPTH = c88.BUDGET_DEPTH
BUDGET = c88.BUDGET
SET_KINDS = ("rand",)

# Spec section 6: depth 9 decides. A piece carries the gap at mean >= 0.015 (half of EXP-089's
# 0.030) with p below its share of the 0.025 family alpha.
DECIDING_DEPTH = 9
CARRY_MIN = 0.015
S_ALPHA = 0.0125
T_ALPHA = 0.00625  # per tail; T is tested in both directions

# Spec section 10: the timing pre-flight.
PREFLIGHT_UPDATES = 100
PREFLIGHT_MAX_S = 2.5
PREFLIGHT_SEEDS = (0, 1, 2, 3)

DEVICE = "cpu"
SEEDS = c88.SEEDS
H_SEED = 90
OUT = HERE / "outputs"
E89_OUT = c89.OUT
E88_OUT = c88.OUT
E87_OUT = c88.E87_OUT
E86_OUT = c88.E86_OUT
E85_OUT = c88.E85_OUT
E82_OUT = c88.E82_OUT
E75_OUT = c88.E75_OUT
GATE_V40_NAME = "exp090_gatev40.json"
PREFLIGHT_NAME = "exp090_preflight.json"


def _out(out):
    return OUT if out is None else Path(out)


def arm_root(out=None) -> Path:
    return _out(out) / f"arm_{ARM}"


def ckpt_dir(seed: int, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, arm_root(out))


def snap_dir(seed: int, out=None) -> Path:
    return ckpt_dir(seed, out) / f"snap_u{SNAP_UPDATE}"


def judge_root(judge: str, out=None) -> Path:
    if judge == "D2s-40k":
        return arm_root(out)
    if judge == "D3-40k":
        return c89.arm_root(E89_OUT)
    if judge == "D40k":
        return c88.arm_root(E88_OUT)
    raise ValueError(f"unknown judge {judge!r}; valid: {JUDGES}")


def judge_updates(judge: str) -> int:
    judge_root(judge)  # validates the name
    return END


def gatec_name(seed: int) -> str:
    return f"exp090_gatec_s{seed}.json"


def record_name(update: int, seed: int) -> str:
    return f"exp090_{ARM}_u{update}_s{seed}.json"


def search_name(judge: str, depth: int, seed: int) -> str:
    return f"exp090_J4V-{judge}_d{depth}_s{seed}.json"


def set_cell_name(judge: str, kind: str, seed: int) -> str:
    return f"exp090_J4V-{judge}_{kind}_s{seed}.json"


def gatev_name(seed: int) -> str:
    return f"exp090_gatev_s{seed}.json"


def h_search_name(kind: str, seed: int) -> str:
    return f"exp090_H_J4V-D2s-40k_{kind}_s{seed}.json"


def h_train_name(seed: int) -> str:
    return f"exp090_Hb_{ARM}_s{seed}.json"


def r_train_name(seed: int) -> str:
    return f"exp090_R_D3_s{seed}.json"


def r_search_name(judge: str, seed: int) -> str:
    return f"exp090_R_J4V-{judge}_d9_s{seed}.json"
