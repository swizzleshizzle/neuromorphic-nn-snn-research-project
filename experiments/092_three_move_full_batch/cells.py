"""EXP-092 cells: EXP-087's arm D continued from update 32,000 to 40,000 on the desktop GPU at
batch 222, once with two-move targets (D2g, the reference) and once with three-move targets (D3g).
Only the target differs. Both are scored at 40,000 on 800 random cubes per seed (primary) and on
depths 11 and 9. Distance-to-solved labels the sets; it never enters training or the search.

Spec: docs/superpowers/specs/2026-12-26-exp092-three-move-full-batch-design.md.
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E88 = REPO / "experiments" / "088_two_move_40k"


def load(name, path):
    """One module object per name in a process, so a patched constant reaches every driver."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


c88 = load("exp088_cells_for_92", E88 / "cells.py")
c87, c86, c85, c75 = c88.c87, c88.c86, c88.c85, c88.c75

# Spec section 2: D's settings; only the target differs between the arms.
ARMS = ("D2g", "D3g")
TARGET_DEPTH = {"D2g": 2, "D3g": 3}
SRC_ARM = c88.SRC_ARM
START = 32000
END = 40000
LEG = 1000
BATCH = c88.BATCH
SYNC_EVERY = c88.SYNC_EVERY
PROBE_EVERY = c88.PROBE_EVERY
DRAWS = c88.DRAWS
SCHEDULE_LABEL = c88.SCHEDULE_LABEL
max_len_schedule = c88.max_len_schedule
SEEDS = c88.SEEDS
DEVICE = "cuda"
GPU_NAME = "9070"

# Spec section 3: the handover's fresh GPU generator is seeded GEN_BASE + seed, shared by the arms.
GEN_BASE = 92_000_000

# Spec section 2: EXP-087's 200 random cubes first, then 600 new ones.
N_FIRST = 200
N_RANDOM = 800
RANDOM_BASE = 92_500_000

DEPTHS = (9, 11)
BUDGET_DEPTH = c88.BUDGET_DEPTH
BUDGET = c88.BUDGET
K = 4

# Spec section 7: (claim, cell kind, alpha). Claim 1 decides the verdict.
CLAIM_MIN = 0.02
CLAIMS = (("1", "rand", 0.025), ("2", "d11", 0.0125), ("3", "d9", 0.0125))

# Spec section 6.
GATE_E_TOL = 2
GATE_W_MIN = -0.03
BFS_RUNS = 10
GATE_D_SEED = 0
GATE_D_UPDATES = 1250
PREFLIGHT_UPDATES = 100
PREFLIGHT_MAX_H = 96.0
MEM_PASSES = 4
MEM_SPEED = 2133
PICK_SEED = 92

JUDGES = ("D2g-40k", "D3g-40k", "D40k", "X16k", "X4k")
ARM_JUDGE = {"D2g": "D2g-40k", "D3g": "D3g-40k"}

OUT = Path(os.environ.get("EXP092_OUT", HERE / "outputs"))
MANIFEST = HERE / "inputs_manifest.json"
GATE_M = HERE / "gatem.json"
E88_OUT = c88.OUT
E87_OUT = c88.E87_OUT
E82_OUT = c88.E82_OUT
E75_OUT = c88.E75_OUT
E83_OUT = REPO / "experiments" / "083_unseen_depth9" / "outputs"

PAUSE_FILE_DEFAULT = r"D:\gpu083\pause092.txt"
LATCH = "MISMATCH.json"
GATE_B = "exp092_gateB.json"
GATE_E = "exp092_gateE.json"
GATE_D = "exp092_gateD.json"
PREFLIGHT = "exp092_preflight.json"


def go_file() -> Path:
    """Exists only on Michael's own word; nothing runs on the GPU without it."""
    return Path(os.environ.get("EXP092_GO_FILE", r"D:\gpu083\go092.txt"))


def pause_file() -> Path:
    return Path(os.environ.get("EXP092_PAUSE_FILE", PAUSE_FILE_DEFAULT))


def legs(start=None, end=None) -> list[tuple[int, int]]:
    start, end = START if start is None else start, END if end is None else end
    return [(a, min(a + LEG, end)) for a in range(start, end, LEG)]


def checkpoints(start: int, end: int) -> list[int]:
    """The `update` fields of the checkpoints train_judge writes from `start` to `end`: after
    every update divisible by PROBE_EVERY, and after the last."""
    return [u + 1 for u in range(start, end) if u % PROBE_EVERY == 0 or u == end - 1]


def repeat_picks(arm: str) -> list[int]:
    """Gate H: the 3 seeds of this arm whose random cell runs twice."""
    return sorted(random.Random(PICK_SEED + ARMS.index(arm)).sample(list(SEEDS), 3))


def gate_e_picks() -> list[tuple[str, str, int]]:
    """Four EXP-084 GPU cells (two per judge) and two EXP-088 D40k random cells."""
    rng = random.Random(PICK_SEED + 10)
    a, b, c = (sorted(rng.sample(list(SEEDS), 2)) for _ in range(3))
    return ([("X16k", "u9", s) for s in a] + [("X4k", "u9", s) for s in b]
            + [("D40k", "rand200", s) for s in c])


def _out(out):
    return OUT if out is None else Path(out)


def in_dir(out=None) -> Path:
    return _out(out) / "inputs"


def start_dir(seed, out=None) -> Path:
    return in_dir(out) / f"start_s{seed}"


def bundle_path(seed, out=None) -> Path:
    return in_dir(out) / f"exp092_bundle_s{seed}.json"


def cubes_path(seed, out=None) -> Path:
    return in_dir(out) / f"exp092_cubes_s{seed}.json"


def walks_path(seed, out=None) -> Path:
    return in_dir(out) / f"exp092_walks_s{seed}.json"


def bfs_ref_path(out=None) -> Path:
    return in_dir(out) / "exp092_bfs_ref.json"


def handover_dir(seed, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, _out(out) / "handover")


def arm_root(arm, out=None) -> Path:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; valid: {ARMS}")
    return _out(out) / f"arm_{arm}"


def arm_dir(arm, seed, out=None) -> Path:
    return c75.ckpt_dir(SRC_ARM, seed, arm_root(arm, out))


def twin_dir(arm, seed, end, out=None) -> Path:
    return _out(out) / "twin" / f"{arm}_s{seed}_u{end}"


def judge_root(judge, out=None) -> Path:
    roots = {"D2g-40k": arm_root("D2g", out), "D3g-40k": arm_root("D3g", out),
             "D40k": c88.arm_root(E88_OUT), "X16k": E82_OUT, "X4k": E75_OUT}
    if judge not in roots:
        raise ValueError(f"unknown judge {judge!r}; valid: {JUDGES}")
    return Path(roots[judge])


def judge_updates(judge) -> int:
    judge_root(judge)  # validates the name
    return {"X16k": 16000, "X4k": 4000}.get(judge, END)


def gatec_name(seed) -> str:
    return f"exp092_gatec_s{seed}.json"


def twin_name(arm, seed, end) -> str:
    return f"exp092_X_{arm}_s{seed}_u{end}.json"


def train_name(arm, seed) -> str:
    return f"exp092_{arm}_u{END}_s{seed}.json"


def search_name(judge, kind, seed) -> str:
    return f"exp092_J4V-{judge}_{kind}_s{seed}.json"


def repeat_name(judge, seed) -> str:
    return f"exp092_H_J4V-{judge}_rand_s{seed}.json"
