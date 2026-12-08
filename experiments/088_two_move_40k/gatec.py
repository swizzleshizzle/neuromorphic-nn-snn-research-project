"""EXP-088 Gate C (continuity, voiding): copy, per seed, EXP-087's arm D at update 32,000 (all four
checkpoint files: judge, target network, optimizer, and state.json with both RNG streams) into
EXP-088's own arm folder, and check the copy. D40k continues from that copy, so it starts exactly
where D32k ended. `judge.pt` and `state.json` must also equal the git-tracked files of commit
33c7570's line (`git hash-object` of the copy against `git rev-parse HEAD:<path>`), so a laptop
whose working files drifted from the commit cannot pass. EXP-087's folders are never written.

Spec: docs/superpowers/specs/2026-12-07-exp088-two-move-40k-never-seen-design.md, section 5.

Usage (laptop, repo root, PYTHONPATH=src):
    python -u experiments/088_two_move_40k/gatec.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sets_mod = _load("exp088_sets", HERE / "sets.py")
cells = sets_mod.cells  # one module object, so a patched constant reaches every module
gatec87 = _load("exp087_gatec", cells.E87 / "gatec.py")
g81 = gatec87.g81

# EXP-087's training exclusion (EXP-075's set plus the seed's probe) and its Gate L call.
sets = gatec87.sets
measure = gatec87.measure

CKPT_FILES = gatec87.CKPT_FILES  # state.json last: its presence marks a whole checkpoint
TRACKED = ("judge.pt", "state.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(repo, *args) -> str | None:
    r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=repo)
    return r.stdout.strip() if r.returncode == 0 else None


def tracked_bad(src: Path, dst: Path, repo: Path) -> list[str]:
    """Each TRACKED file of the copy against the blob the commit holds at the source's path."""
    bad = []
    for n in TRACKED:
        try:
            rel = (src / n).resolve().relative_to(Path(repo).resolve()).as_posix()
        except ValueError:
            bad.append(f"{n}: source is outside the repository")
            continue
        want = _git(repo, "rev-parse", f"HEAD:{rel}")
        got = _git(repo, "hash-object", str(dst / n))
        if want is None:
            bad.append(f"{n}: {rel} is not tracked at HEAD")
        elif got != want:
            bad.append(f"{n}: copy differs from the commit's {rel}")
    return bad


def gate_c(seed, e87_out=cells.E87_OUT, out=cells.OUT, *, device=cells.DEVICE,
           repo=cells.REPO) -> dict:
    out, e87_out = Path(out), Path(e87_out)
    src, dst = cells.c87.ckpt_dir(seed, e87_out), cells.ckpt_dir(seed, out)
    rec_path = out / cells.gatec_name(seed)
    if (dst / "state.json").exists():
        at = json.loads((dst / "state.json").read_text()).get("update")
        if at != cells.START:
            # A started arm is never re-copied; it must have passed when it was copied.
            if not passed(seed, out):
                raise SystemExit(f"GATE C FAILED for seed {seed}: {dst} is at update {at} with "
                                 f"no passing Gate C record")
            return json.loads(rec_path.read_text())
    bad = [f"source {n} missing" for n in CKPT_FILES if not (src / n).exists()]
    source_sha = {}
    if not bad:
        at = json.loads((src / "state.json").read_text()).get("update")
        if at != cells.START:
            bad.append(f"source is at update {at}, not {cells.START}")
    if not bad:
        source_sha = {n: _sha(src / n) for n in CKPT_FILES}
        dst.mkdir(parents=True, exist_ok=True)
        for n in CKPT_FILES:
            g81._copy_atomic(src / n, dst / n)
        bad = [f"{n} copy differs from the source" for n in CKPT_FILES
               if _sha(dst / n) != source_sha[n]]
        bad += tracked_bad(src, dst, repo)
    rec = {"seed": seed, "pass": not bad, "bad": bad, "source_sha256": source_sha,
           "continued_from": {"experiment": "EXP-087 arm D", "update": cells.START},
           "device": str(device), "git_commit": g81._git_commit()}
    out.mkdir(parents=True, exist_ok=True)
    g81._write_json(rec_path, rec)
    if bad:
        raise SystemExit(f"GATE C FAILED for seed {seed}: {bad}")
    return rec


def passed(seed, out=cells.OUT) -> bool:
    p = Path(out) / cells.gatec_name(seed)
    return p.exists() and json.loads(p.read_text()).get("pass") is True


def pending(seeds, out=cells.OUT) -> list[int]:
    return [s for s in seeds if not passed(s, out)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e87-out", type=Path, default=cells.E87_OUT)
    ap.add_argument("--out-dir", type=Path, default=cells.OUT)
    args = ap.parse_args()
    jobs = pending(list(cells.SEEDS), args.out_dir)
    print(f"EXP-088 Gate C: {len(jobs)} seeds", flush=True)
    failed = 0
    for s in jobs:
        try:
            gate_c(s, args.e87_out, args.out_dir)
            print(f"  seed {s}  PASS", flush=True)
        except SystemExit as e:
            failed += 1
            print(f"  seed {s}  {e}", flush=True)
    if failed:
        raise SystemExit(f"Gate C failed on {failed} seed(s): the experiment is VOID")
    print("done.")


if __name__ == "__main__":
    main()
