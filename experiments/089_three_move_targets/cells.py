"""EXP-089 cells: EXP-087's arm D continued from update 32,000 to 40,000 with three-move targets
at batch 50 (arm D3, compute-matched to D's two-move targets at batch 222), against EXP-088's
D40k (reused; Gate R checks the reuse), scored at 40,000 on depths 9 and 11, EXP-087's random
cubes and EXP-088's never-seen (U) and seen (K) sets. D3's walks are a prefix of D's walk stream,
so EXP-088's U sets stay never-seen; Gate V checks it before training. Distance-to-solved labels
the sets; it never enters training or the search.

Spec: docs/superpowers/specs/2026-12-15-exp089-three-move-targets-design.md.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E88 = REPO / "experiments" / "088_two_move_40k"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c88 = _load("exp088_cells", E88 / "cells.py")
c87, c86, c85, c75 = c88.c87, c88.c86, c88.c85, c88.c75

ARM = "D3"
JUDGES = ("D3-40k", "D40k")
START = 32000
END = 40000
# Spec section 3: a full snapshot at 39,751 for Gate H (b), a record at 40,000. No midpoint.
LEGS = (39751, 40000)
RECORD_LEGS = (40000,)
SNAP_UPDATE = 39751

# Spec section 3: D's settings except the target and the batch (equal target evaluations:
# 50 x 120 = 6000 against D's 222 x 27 = 5994).
SRC_ARM = c88.SRC_ARM
TARGET_DEPTH = 3
BATCH = 50
D_BATCH = c88.BATCH  # D's batch, for Gate V's prefix check
# Gate R (train) replays EXP-088's D, so it uses D's own target and batch, never D3's.
R_TARGET_DEPTH = 2
R_BATCH = 222
SYNC_EVERY = c88.SYNC_EVERY
PROBE_EVERY = c88.PROBE_EVERY
DRAWS = c88.DRAWS
SCHEDULE_LABEL = c88.SCHEDULE_LABEL
max_len_schedule = c88.max_len_schedule

DEPTHS = (9, 11)
BUDGET_DEPTH = c88.BUDGET_DEPTH
BUDGET = c88.BUDGET
SET_KINDS = ("rand", "U", "K")

# Spec section 10: the timing pre-flight.
PREFLIGHT_UPDATES = 100
PREFLIGHT_MAX_S = 7.5
PREFLIGHT_SEEDS = (0, 1, 2, 3)

DEVICE = "cpu"
SEEDS = c88.SEEDS
H_SEED = 89
OUT = HERE / "outputs"
E88_OUT = c88.OUT
E87_OUT = c88.E87_OUT
E86_OUT = c88.E86_OUT
E85_OUT = c88.E85_OUT
E82_OUT = c88.E82_OUT
E75_OUT = c88.E75_OUT
GATE_V40_NAME = "exp089_gatev40.json"
PREFLIGHT_NAME = "exp089_preflight.json"


def _out(out):
    return OUT if out is None else Path(out)


def arm_root(out=None) -> Path:
    return _out(out) / f"arm_{ARM}"


def ckpt_dir(seed: int, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, arm_root(out))


def snap_dir(seed: int, out=None) -> Path:
    return ckpt_dir(seed, out) / f"snap_u{SNAP_UPDATE}"


def judge_root(judge: str, out=None) -> Path:
    if judge == "D3-40k":
        return arm_root(out)
    if judge == "D40k":
        return c88.arm_root(E88_OUT)
    raise ValueError(f"unknown judge {judge!r}; valid: {JUDGES}")


def judge_updates(judge: str) -> int:
    judge_root(judge)  # validates the name
    return END


def gatec_name(seed: int) -> str:
    return f"exp089_gatec_s{seed}.json"


def record_name(update: int, seed: int) -> str:
    return f"exp089_{ARM}_u{update}_s{seed}.json"


def search_name(judge: str, depth: int, seed: int) -> str:
    return f"exp089_J4V-{judge}_d{depth}_s{seed}.json"


def set_cell_name(judge: str, kind: str, seed: int) -> str:
    return f"exp089_J4V-{judge}_{kind}_s{seed}.json"


def gatev_name(seed: int) -> str:
    return f"exp089_gatev_s{seed}.json"


def h_search_name(kind: str, seed: int) -> str:
    return f"exp089_H_J4V-D3-40k_{kind}_s{seed}.json"


def h_train_name(seed: int) -> str:
    return f"exp089_Hb_{ARM}_s{seed}.json"


def r_train_name(seed: int) -> str:
    return f"exp089_R_D_s{seed}.json"


def r_search_name(kind: str, seed: int) -> str:
    return f"exp089_R_J4V-D40k_{kind}_s{seed}.json"
