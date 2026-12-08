"""EXP-088 cells: EXP-087's arm D continued from update 32,000 to 40,000 on the laptop CPU with
every training setting unchanged, against D at 32,000 (reused, Gate R checks the reuse), scored
at 36,000 and 40,000 on depth 11 and EXP-087's random cubes, and at 40,000 on per-seed sets of
cubes no training batch ever held (U) and cubes it trained on by 32,000 (K). The sets are fixed
before training by replaying the walk stream (EXP-083's method). Distance-to-solved draws and
labels the sets; it never enters training or the search.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E87 = REPO / "experiments" / "087_two_move_longer"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c87 = _load("exp087_cells", E87 / "cells.py")
c86, c85, c75 = c87.c86, c87.c85, c87.c75

ARM = "D"
JUDGES = ("D40k", "D36k", "D32k")
START = 32000
MID = 36000
END = 40000
# Spec section 2: a record and judge snapshot at 36,000, a snapshot at 39,751 for Gate H (b), a
# record at 40,000.
LEGS = (36000, 39751, 40000)
RECORD_LEGS = (36000, 40000)
SNAP_UPDATE = 39751

# EXP-087's training settings, unchanged.
SRC_ARM = c87.SRC_ARM
TARGET_DEPTH = c87.TARGET_DEPTH
BATCH = c87.BATCH
SYNC_EVERY = c87.SYNC_EVERY
PROBE_EVERY = c87.PROBE_EVERY
DRAWS = c87.DRAWS
SCHEDULE_LABEL = c87.SCHEDULE_LABEL
max_len_schedule = c87.max_len_schedule

DEPTHS = (9, 11)
BUDGET_DEPTH = c87.BUDGET_DEPTH
BUDGET = c87.BUDGET
BANDS = c87.BANDS

# The never-seen (U) and seen (K) sets, spec section 2.
SET_DEPTHS = (9, 10, 11, 12, 13)
N_SET = 200
U_BASE = 88_000_000
K_BASE = 88_500_000
K_BY = 32000
U_UNTIL = 40000
# The walk stream's first stage (EXP-075 and EXP-082's arm X): batch 1000, walks up to 14 moves.
BASE_END = 16000
BASE_BATCH = 1000
BASE_MAX_LEN = 14
# Gate V: the tracked checkpoints the replay must reproduce before training.
V_POINTS = (4000, 16000, 24000, 32000)

DEVICE = "cpu"
SEEDS = c87.SEEDS
H_SEED = 88
OUT = HERE / "outputs"
E87_OUT = c87.OUT
E86_OUT = c87.E86_OUT
E85_OUT = c87.E85_OUT
E82_OUT = c87.E82_OUT
E75_OUT = c87.E75_OUT
GATE_V40_NAME = "exp088_gatev40.json"
PREFLIGHT_NAME = "exp088_preflight.json"


def quotas(counts, depths, n) -> dict:
    """Largest remainder: floor of each share, then one more to the largest remainders (ties to
    the smaller distance)."""
    total = sum(counts[d] for d in depths)
    exact = {d: n * counts[d] / total for d in depths}
    out = {d: int(exact[d]) for d in depths}
    order = sorted(depths, key=lambda d: (-(exact[d] - out[d]), d))
    for d in order[:n - sum(out.values())]:
        out[d] += 1
    return out


QUOTAS = quotas(c87.CUBE_COUNTS, SET_DEPTHS, N_SET)

_SCHEDULE = max_len_schedule()


def walk_plan(u: int) -> tuple:
    """(batch, max walk length, stage) of training update u: the base stage before 16,000
    (EXP-075's exclusion), the probe stage after (exclusion plus probe, O's schedule)."""
    if u < BASE_END:
        return BASE_BATCH, BASE_MAX_LEN, "base"
    return BATCH, _SCHEDULE(u), "probe"


def _out(out):
    return OUT if out is None else Path(out)


def arm_root(out=None) -> Path:
    return _out(out) / f"arm_{ARM}"


def ckpt_dir(seed: int, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, arm_root(out))


def snap_dir(seed: int, out=None) -> Path:
    return ckpt_dir(seed, out) / f"snap_u{SNAP_UPDATE}"


def mid_root(out=None) -> Path:
    return _out(out) / f"arm_{ARM}36k"


def mid_dir(seed: int, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, mid_root(out))


def judge_root(judge: str, out=None) -> Path:
    if judge == "D40k":
        return arm_root(out)
    if judge == "D36k":
        return mid_root(out)
    if judge == "D32k":
        return c87.arm_root(E87_OUT)
    raise ValueError(f"unknown judge {judge!r}; valid: {JUDGES}")


def judge_updates(judge: str) -> int:
    judge_root(judge)  # validates the name
    return {"D40k": END, "D36k": MID, "D32k": START}[judge]


def v_dir(update: int, seed: int) -> Path:
    if update == 4000:
        return c75.ckpt_dir("X", seed, E75_OUT)
    if update == 16000:
        return c75.ckpt_dir("X", seed, E82_OUT)
    if update == 24000:
        return c86.ckpt_dir(seed, E86_OUT)
    if update == 32000:
        return c87.ckpt_dir(seed, E87_OUT)
    raise ValueError(f"no tracked checkpoint at update {update}; valid: {V_POINTS}")


def gatec_name(seed: int) -> str:
    return f"exp088_gatec_s{seed}.json"


def record_name(update: int, seed: int) -> str:
    return f"exp088_{ARM}_u{update}_s{seed}.json"


def search_name(judge: str, depth: int, seed: int) -> str:
    return f"exp088_J4V-{judge}_d{depth}_s{seed}.json"


def set_cell_name(judge: str, kind: str, seed: int) -> str:
    return f"exp088_J4V-{judge}_{kind}_s{seed}.json"


def sets_name(seed: int) -> str:
    return f"exp088_sets_s{seed}.json"


def h_search_name(kind: str, seed: int) -> str:
    return f"exp088_H_J4V-D40k_{kind}_s{seed}.json"


def h_train_name(seed: int) -> str:
    return f"exp088_Hb_{ARM}_s{seed}.json"


def r_train_name(seed: int) -> str:
    return f"exp088_R_{ARM}_s{seed}.json"


def r_search_name(kind: str, seed: int) -> str:
    return f"exp088_R_J4V-D32k_{kind}_s{seed}.json"
