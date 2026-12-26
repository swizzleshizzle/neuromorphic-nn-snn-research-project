"""EXP-092 hashing and inputs (spec section 5, checks 2 and 3).

`check` compares files with `inputs_manifest.json`, the hash list made on the VPS; every process
calls it when it loads its inputs and again before it exits. JSON files are hashed with CRLF read
as LF, since git may rewrite line endings on Windows. `ckpt_hashes` hashes the CONTENT of a
checkpoint, part by part, so two copies compare by tensors and random states, never by pickling.

`Bundle` holds everything about a seed that needs the full cube table (exclusion set, probe,
Gate T's leaf distances, held-out sets), built once on the laptop by prepare.py: the desktop never
builds that table outside Gate B.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if "exp092_cells" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("exp092_cells", HERE / "cells.py")
    sys.modules["exp092_cells"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["exp092_cells"])
cells = sys.modules["exp092_cells"]

from neuromorphic.envs.cube import N_ACTIONS  # noqa: E402
from neuromorphic.training.lookahead import tree_levels  # noqa: E402

CKPT_FILES = ("judge.pt", "jt.pt", "opt.pt", "state.json")  # state.json last: marks it whole
LEAF_K, LEAF_LO, LEAF_HI = 3, 7, 11  # leaf_rank_margin's defaults (Gate T)


class InputMismatch(RuntimeError):
    """A file differs from its recorded hash: exit 5, latched, never a retry."""


class InputMissing(RuntimeError):
    """A file or its manifest entry is absent: a setup problem (exit 7), not corruption."""


def file_sha(path) -> str:
    data = Path(path).read_bytes()
    if Path(path).suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def rel(path) -> str:
    """A manifest key: relative to outputs/ ("out/...") or to the repository."""
    path = Path(path).resolve()
    for base, tag in ((Path(cells.OUT).resolve(), "out/"), (cells.REPO, "")):
        try:
            return tag + path.relative_to(base).as_posix()
        except ValueError:
            continue
    raise InputMissing(f"{path} is outside outputs and the repository")


def manifest() -> dict:
    return json.loads(Path(cells.MANIFEST).read_text())["sha256"]


def check(paths, listed=None) -> None:
    listed = manifest() if listed is None else listed
    for p in paths:
        key = rel(p)
        if key not in listed:
            raise InputMissing(f"{key} is not in the manifest")
        if not Path(p).exists():
            raise InputMissing(f"{key} is missing")
        if file_sha(p) != listed[key]:
            raise InputMismatch(f"{key} differs from the manifest")


def train_inputs(seed) -> list[Path]:
    return [cells.bundle_path(seed), cells.walks_path(seed),
            cells.c75.encoder_path(cells.SRC_ARM, seed, cells.E75_OUT)]


def start_files(seed) -> list[Path]:
    return [cells.start_dir(seed) / n for n in CKPT_FILES]


def policy_files(seed) -> list[Path]:
    """The depth-9 policy agent's encoder and head, which every search cell of the seed uses."""
    c70 = cells.c75.c70
    return [cells.REPO / c70.published_config(9, seed).encoder_state_path, c70.head_path(9, seed)]


def judge_files(judge, seed) -> list[Path]:
    ck = cells.c75.ckpt_dir(cells.SRC_ARM, seed, cells.judge_root(judge))
    return [ck / "judge.pt", ck / "state.json"]


def set_file(kind, seed) -> Path:
    if kind in ("rand", "rand200"):
        return cells.cubes_path(seed)
    if kind in ("d9", "d11"):
        return cells.bundle_path(seed)
    if kind == "u9":
        return cells.E83_OUT / f"exp083_sets_s{seed}.json"
    raise ValueError(f"unknown cell kind {kind!r}")


def _feed(h, obj) -> None:
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.reshape(-1).numpy().tobytes())
    elif isinstance(obj, dict):
        h.update(f"D{len(obj)}".encode())
        for k, v in obj.items():
            h.update(repr(k).encode())
            _feed(h, v)
    elif isinstance(obj, (list, tuple)):
        h.update(f"L{len(obj)}".encode())
        for v in obj:
            _feed(h, v)
    else:
        h.update(f"V{obj!r}".encode())


def content_sha(obj) -> str:
    h = hashlib.sha256()
    _feed(h, obj)
    return h.hexdigest()


def json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def ckpt_hashes(ck) -> dict:
    ck = Path(ck)
    state = json.loads((ck / "state.json").read_text())
    out = {n: content_sha(torch.load(ck / f"{n}.pt", map_location="cpu"))
           for n in ("judge", "jt", "opt")}
    out["walk"] = json_sha(state["random_state"])
    out["generator"] = json_sha([state.get("generator_device", "cpu"), state["generator_state"]])
    return out


def ckpt_update(ck) -> int:
    return int(json.loads((Path(ck) / "state.json").read_text())["update"])


class BatchDigest:
    """A running sha256 over every training cube since the last checkpoint."""

    def __init__(self):
        self._h, self.n = hashlib.sha256(), 0

    def add(self, states) -> None:
        for s in states:
            if len(s) != 24:
                raise ValueError(f"a training cube has {len(s)} facelets")
            self._h.update(bytes(s))
            self.n += 1

    def take(self) -> str:
        """The digest (with the cube count), then a reset."""
        out = f"{self.n}:{self._h.hexdigest()}"
        self.__init__()
        return out


def enc(state) -> str:
    return "".join(str(int(x)) for x in state)


def dec(text) -> tuple:
    return tuple(int(c) for c in text)


def leaves(state) -> list:
    return tree_levels(state, LEAF_K, N_ACTIONS)[LEAF_K]


class Bundle:
    def __init__(self, seed, out=None):
        rec = json.loads(cells.bundle_path(seed, out).read_text())
        if rec["seed"] != seed:
            raise InputMismatch(f"bundle for seed {seed} holds seed {rec['seed']}")
        self.exclude = {dec(s) for s in rec["exclude"]}
        self.probe = [(dec(s), d) for s, d in rec["probe"]]
        self.heldout = {int(d): [dec(s) for s in v] for d, v in rec["heldout"].items()}
        self._leaf_text = rec["leaf_distance"]

    def distance(self):
        """distance(state) for every leaf Gate T looks up; any other state raises."""
        near = [s for s, d in self.probe if LEAF_LO <= d <= LEAF_HI]
        if len(near) != len(self._leaf_text):
            raise InputMismatch("the bundle's leaf distances do not match its probe")
        table = {}
        for s, text in zip(near, self._leaf_text):
            got = leaves(s)
            if len(got) != len(text):
                raise InputMismatch("the bundle's leaf distances do not match its probe")
            table.update((x, int(c, 16)) for x, c in zip(got, text))
        return table.__getitem__


def cubes(seed, out=None) -> tuple[list, list]:
    """(states, true distances) of the seed's 800 random cubes."""
    rec = json.loads(cells.cubes_path(seed, out).read_text())
    return [dec(s) for s in rec["states"]], list(rec["distances"])
