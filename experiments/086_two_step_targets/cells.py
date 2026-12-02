"""EXP-086 cells: X16k continued from update 16,000 to 24,000 on the laptop CPU in one arm, D,
with two-move value-iteration targets at batch 222 and EXP-085 arm O's walk schedule. The control
is EXP-085's arm O, reused, not retrained (Gate R checks the reuse). Distance-to-solved is the
probe's yardstick and the search's success test only.

Spec: docs/superpowers/specs/2026-11-13-exp086-two-step-targets-design.md, sections 2 to 6.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E85 = REPO / "experiments" / "085_outward_walks"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c85 = _load("exp085_cells", E85 / "cells.py")
c75 = c85.c75

ARM = "D"
CONTROL = "O"
ARMS = (ARM,)
# EXP-075's arm and folder name, so EXP-075's load_judge reads our checkpoints unchanged.
SRC_ARM = c85.SRC_ARM
START = 16000
END = 24000
# Legs as EXP-085: records at 20,000 and 24,000; 23,751 only snapshots for Gate H (b).
LEGS = (20000, 23751, 24000)
RECORD_LEGS = (20000, 24000)
SNAP_UPDATE = 23751
# Spec section 3: equal target evaluations per update, 222 x 27 = 5994 against O's 1000 x 6.
BATCH = 222
TARGET_DEPTH = 2
CONTROL_BATCH = c85.BATCH
CONTROL_TARGET_DEPTH = 1
SYNC_EVERY = 100
PROBE_EVERY = 250
DRAWS = 1
DEPTHS = (9, 11)
DEVICE = "cpu"
SEEDS = c75.EVAL_SEEDS
H_SEED = 86
COST_GUARD = 1.5
OUT = HERE / "outputs"
E75_OUT = c85.E75_OUT
E82_OUT = c85.E82_OUT
E85_OUT = c85.OUT
PREFLIGHT_NAME = "exp086_preflight.json"
SCHEDULE_LABEL = c85.schedule_label(CONTROL)


def max_len_schedule():
    """Arm O's schedule from EXP-085, unchanged (spec section 3)."""
    return c85.max_len_schedule(CONTROL)


def _out(out):
    return OUT if out is None else Path(out)


def arm_root(out=None) -> Path:
    return _out(out) / f"arm_{ARM}"


def ckpt_dir(seed: int, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, arm_root(out))


def snap_dir(seed: int, out=None) -> Path:
    return ckpt_dir(seed, out) / f"snap_u{SNAP_UPDATE}"


def gatec_name(seed: int) -> str:
    return f"exp086_gatec_s{seed}.json"


def record_name(update: int, seed: int) -> str:
    return f"exp086_{ARM}_u{update}_s{seed}.json"


def search_name(arm: str, depth: int, seed: int) -> str:
    return f"exp086_J4V-{arm}_d{depth}_s{seed}.json"


def h_search_name(depth: int, seed: int) -> str:
    return f"exp086_H_J4V-{ARM}_d{depth}_s{seed}.json"


def h_train_name(seed: int) -> str:
    return f"exp086_Hb_{ARM}_s{seed}.json"


def r_train_name(seed: int) -> str:
    return f"exp086_R_{CONTROL}_s{seed}.json"


def r_search_name(depth: int, seed: int) -> str:
    return f"exp086_R_J4V-{CONTROL}_d{depth}_s{seed}.json"
