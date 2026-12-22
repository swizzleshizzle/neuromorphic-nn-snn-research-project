"""EXP-091 cells: EXP-087's arm D continued from update 32,000 to 40,000 with two-move targets at
batch 444 (arm D444), against one reused reference, EXP-088's D40k (the same target and start at
batch 222). Scored at 40,000 on EXP-087's random cubes (primary) and depths 11 and 9.
Distance-to-solved labels the sets; it never enters training or the search.

Spec: docs/superpowers/specs/2026-12-22-exp091-larger-batch-design.md.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E88 = REPO / "experiments" / "088_two_move_40k"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c88 = _load("exp088_cells_for_91", E88 / "cells.py")
c87, c86, c85, c75 = c88.c87, c88.c86, c88.c85, c88.c75

ARM = "D444"
JUDGES = ("D444-40k", "D40k")
START = 32000
END = 40000
LEGS = (39751, 40000)
RECORD_LEGS = (40000,)
SNAP_UPDATE = 39751

# Spec section 2: D's settings with the batch doubled.
SRC_ARM = c88.SRC_ARM
TARGET_DEPTH = 2
BATCH = 444
D_BATCH = c88.BATCH  # 222: D40k's batch, and Gate R (train)'s replay batch
R_TARGET_DEPTH = 2
R_BATCH = D_BATCH
SYNC_EVERY = c88.SYNC_EVERY
PROBE_EVERY = c88.PROBE_EVERY
DRAWS = c88.DRAWS
SCHEDULE_LABEL = c88.SCHEDULE_LABEL
max_len_schedule = c88.max_len_schedule

DEPTHS = (9, 11)
BUDGET_DEPTH = c88.BUDGET_DEPTH
BUDGET = c88.BUDGET
SET_KINDS = ("rand",)

# Spec section 6: claims hold at mean >= 0.02 (bar included) and one-sided p < 0.025. Claim 1
# (random cubes) decides the verdict.
CLAIM_MIN = 0.02
ALPHA = 0.025
CLAIMS = (("1", "rand"), ("2", 11), ("3", 9))

# Spec section 10: the timing pre-flight.
PREFLIGHT_UPDATES = 100
PREFLIGHT_MAX_S = 13.0
PREFLIGHT_SEEDS = (0, 1, 2, 3)

# Spec section 4: a stop file pauses the run at the next stage or training checkpoint.
PAUSE_FILE_DEFAULT = r"C:\Users\mlgbr\pause091.txt"


def pause_file() -> Path:
    return Path(os.environ.get("EXP091_PAUSE_FILE", PAUSE_FILE_DEFAULT))


DEVICE = "cpu"
SEEDS = c88.SEEDS
H_SEED = 91
OUT = HERE / "outputs"
E88_OUT = c88.OUT
E87_OUT = c88.E87_OUT
E86_OUT = c88.E86_OUT
E85_OUT = c88.E85_OUT
E82_OUT = c88.E82_OUT
E75_OUT = c88.E75_OUT
PREFLIGHT_NAME = "exp091_preflight.json"


def _out(out):
    return OUT if out is None else Path(out)


def arm_root(out=None) -> Path:
    return _out(out) / f"arm_{ARM}"


def ckpt_dir(seed: int, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, arm_root(out))


def snap_dir(seed: int, out=None) -> Path:
    return ckpt_dir(seed, out) / f"snap_u{SNAP_UPDATE}"


def judge_root(judge: str, out=None) -> Path:
    if judge == "D444-40k":
        return arm_root(out)
    if judge == "D40k":
        return c88.arm_root(E88_OUT)
    raise ValueError(f"unknown judge {judge!r}; valid: {JUDGES}")


def judge_updates(judge: str) -> int:
    judge_root(judge)  # validates the name
    return END


def gatec_name(seed: int) -> str:
    return f"exp091_gatec_s{seed}.json"


def record_name(update: int, seed: int) -> str:
    return f"exp091_{ARM}_u{update}_s{seed}.json"


def search_name(judge: str, depth: int, seed: int) -> str:
    return f"exp091_J4V-{judge}_d{depth}_s{seed}.json"


def set_cell_name(judge: str, kind: str, seed: int) -> str:
    return f"exp091_J4V-{judge}_{kind}_s{seed}.json"


def count_name(seed: int) -> str:
    return f"exp091_count_s{seed}.json"


def h_search_name(kind: str, seed: int) -> str:
    return f"exp091_H_J4V-D444-40k_{kind}_s{seed}.json"


def h_train_name(seed: int) -> str:
    return f"exp091_Hb_{ARM}_s{seed}.json"


def r_train_name(seed: int) -> str:
    return f"exp091_R_D_s{seed}.json"


def r_search_name(judge: str, kind: str, seed: int) -> str:
    return f"exp091_R_J4V-{judge}_{kind}_s{seed}.json"
