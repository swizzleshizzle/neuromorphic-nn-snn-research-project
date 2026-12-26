"""Tests for EXP-092's desktop scripts and its VPS watcher. The PowerShell is checked by text (no
PowerShell here); the watcher runs against a stub ssh. Each docstring names the defect it catches."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[2] / "experiments" / "092_three_move_full_batch"


def code(name):
    """A script without its comment lines, so a word in a comment cannot satisfy a test."""
    return "\n".join(x for x in (EXP / name).read_text().splitlines()
                     if not x.lstrip().startswith("#"))


CHAIN = code("chain092.ps1")


def test_the_stages_run_in_spec_order_and_all_exist():
    m = re.search(r"foreach \(\$s in @\((.*?)\)\)", CHAIN)
    stages = re.findall(r'"(\w+)"', m.group(1))
    assert stages == ["check", "inputs", "gatem", "gateb", "tests", "gatee", "gatec", "gated", "preflight",
                      "train", "search"]
    src = (EXP / "run.py").read_text()
    for s in stages:
        assert s in ("check", "tests") or f'"{s}":' in src, s


def test_nothing_starts_without_the_go_file():
    """Michael's rule: not even a timing test before their own go."""
    launch = code("launch092.ps1")
    assert launch.index("go092.txt") < launch.index("Invoke-CimMethod")
    refusal = launch.index('"REFUSED: no go file')
    assert refusal < launch.index("Invoke-CimMethod")
    assert CHAIN.index("go092.txt") < CHAIN.index("foreach ($s in")
    others = [p.name for p in EXP.glob("*.ps1") if "Set-Content" in p.read_text()
              and re.search(r"Set-Content[^\n]*go092", p.read_text())]
    assert others == []


def test_launch_refuses_beside_a_render_or_a_second_chain():
    launch = code("launch092.ps1")
    create = launch.index("Invoke-CimMethod")
    for what in ("blender.exe", "chain092 already running", "pause092.txt", "092_three_move"):
        assert launch.index(what) < create, what


def test_an_unclean_restart_is_never_relaunched_without_michael():
    launch, resume, status = code("launch092.ps1"), code("resume092.ps1"), code("status092.ps1")
    i = launch.index('restart (dirty|unknown)')
    assert i < launch.index("crash_ok092.txt") < launch.index("Invoke-CimMethod")
    assert "launch092.ps1" in resume and "Invoke-CimMethod" not in resume
    # A crash line is only excused by a shutdown Windows announced before it.
    assert "$_.Id -eq 1074 -and $_.TimeCreated -le $logged" in status
    assert '$why -eq "clean" -and $last -match "STOP: (CRASH|tests failed)"' in status


def test_the_chain_sets_the_deterministic_environment_before_python():
    import importlib.util
    spec = importlib.util.spec_from_file_location("p92", EXP / "proc.py")
    proc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proc)
    for k, v in proc.GPU_ENV.items():
        assert CHAIN.index(f'$env:{k} = "{v}"') < CHAIN.index("& $py")
    for n, word in ((proc.PAUSED, "PAUSED"), (proc.MISMATCH, "STOP: MISMATCH"),
                       (proc.GATE, "STOP: GATE FAILED"), (proc.ASK, "STOP: ASK MICHAEL")):
        assert re.search(rf'\$code -eq {n}\) {{ Say "{word}', CHAIN), n
    assert f'"{proc.cells.PAUSE_FILE_DEFAULT.split(chr(92))[-1]}"'.strip('"') in CHAIN


def test_every_stop_is_seen_by_the_watcher_and_a_pause_is_not_one():
    for line in CHAIN.splitlines():
        if "exit 1 }" in line or line.strip().endswith("exit 1"):
            assert 'Say "STOP:' in line, line
        if "PAUSED" in line and "Say" in line:
            assert "STOP" not in line and "exit 0" in line, line


def test_the_check_stage_requires_exactly_the_tested_pair_at_2133():
    """Two sticks at 2133 can still be the pair that failed, so slot and serial must match."""
    assert '.sticks' in CHAIN and "$_.DeviceLocator.Trim()" in CHAIN and "$_.SerialNumber" in CHAIN
    assert re.search(r'if \(\$tested -ne \$here\) \{ Say "STOP:', CHAIN)
    assert "$dimms.Count -ne 2" in CHAIN and "ConfiguredClockSpeed -ne 2133" in CHAIN


def test_scripts_have_no_em_dashes_or_backticks():
    for p in EXP.iterdir():
        if p.suffix in (".py", ".ps1", ".sh", ".md"):
            text = p.read_text()
            assert "\u2014" not in text, p.name
            assert p.suffix != ".ps1" or "`" not in text, p.name


# ------------------------------------------------------------------ The watcher


def watch(tmp_path, *statuses, launch="LAUNCHED rv=0 pid=1", finish="VERDICT: X", finish_code=0):
    """watch092.sh, one round per status (None: unreachable). Returns (code, output, pushes,
    number of launches)."""
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    seq = tmp_path / "seq"
    seq.mkdir(exist_ok=True)
    for i, s in enumerate(statuses):
        (seq / str(i)).write_text("" if s is None else s + "\r\n")
    (tmp_path / "n").write_text("0")
    (b / "ssh").write_text(f"""#!/usr/bin/env bash
case "$*" in
  *launch092.ps1*) echo x >> {tmp_path}/launches; echo "{launch}";;
  *"desktop "*status092.ps1*) n=$(cat {tmp_path}/n); cat {seq}/$n; echo $((n+1)) > {tmp_path}/n;;
  *) echo "unexpected ssh $*" >&2; exit 9;;
esac
""")
    (b / "push").write_text(f'#!/usr/bin/env bash\necho "$1 :: $2" >> {tmp_path}/pushes\n')
    (b / "finish").write_text(f'#!/usr/bin/env bash\necho "{finish}"\nexit {finish_code}\n')
    for f in b.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "WATCH092_SLEEP": "0",
           "WATCH092_ROUNDS": str(len(statuses)), "WATCH092_STATE": str(tmp_path / "state"),
           "WATCH092_PUSH": str(b / "push"), "WATCH092_FINISH": str(b / "finish")}
    r = subprocess.run(["bash", str(EXP / "watch092.sh")], env=env, capture_output=True, text=True,
                       timeout=60)

    def lines(name):
        p = tmp_path / name
        return p.read_text().splitlines() if p.exists() else []
    return r.returncode, r.stdout, lines("pushes"), len(lines("launches"))


def st(done="False", py=1, ch=1, pause="False", restart="same", last="stage train"):
    return f"{done}|py {py}|ch {ch}|X 3|S 0|pause {pause}|restart {restart}|{last}"


DEAD = {"py": 0, "ch": 0}


def test_a_running_chain_is_left_alone(tmp_path):
    assert watch(tmp_path, st(), st(py=0), st())[::2] == (5, [])


def test_a_planned_restart_relaunches(tmp_path):
    code, _, pushes, launches = watch(tmp_path, st(restart="clean", **DEAD), st())
    assert (code, launches) == (5, 1) and "planned restart" in pushes[0]


@pytest.mark.parametrize("why", ["dirty", "unknown", "same", "none"])
def test_a_crash_or_unexplained_death_waits_for_michael(tmp_path, why):
    """On this machine a crash is evidence about the memory: relaunching would bury it."""
    code, _, pushes, launches = watch(tmp_path, st(restart=why, **DEAD), st())
    assert (code, launches, len(pushes)) == (4, 0, 1)


@pytest.mark.parametrize("restart", ["same", "clean"])
def test_a_stop_is_pushed_once_and_never_relaunched(tmp_path, restart):
    s = st(restart=restart, last="STOP: MISMATCH in stage train", **DEAD)
    code, _, pushes, launches = watch(tmp_path, s, s)
    assert (code, launches, len(pushes)) == (3, 0, 1) and "MISMATCH" in pushes[0]
    code, out, pushes, launches = watch(tmp_path, s)
    assert (code, launches, len(pushes)) == (3, 0, 1) and "already finished" in out


def test_a_pause_is_quiet_until_the_gpu_is_free_and_survives_a_restart(tmp_path):
    code, _, pushes, launches = watch(
        tmp_path, st(pause="True"), st(pause="True", last="PAUSED during stage train", **DEAD),
        st(pause="True", restart="clean", last="PAUSED during stage train", **DEAD))
    assert (code, launches, len(pushes)) == (5, 0, 1) and "GPU is free" in pushes[0]


@pytest.mark.parametrize("restart,last", [
    ("dirty", "stage search"), ("dirty", "PAUSED during stage train"), ("unknown", "stage search"),
    ("same", "stage search")])
def test_a_death_during_a_pause_is_not_reported_as_a_pause(tmp_path, restart, last):
    """A blue screen while a search cell was finishing read as "paused, the GPU is free"."""
    code, _, pushes, launches = watch(tmp_path, st(pause="True", restart=restart, last=last, **DEAD))
    assert (code, launches, len(pushes)) == (4, 0, 1) and "GPU is free" not in pushes[0]


def test_a_planned_restart_before_the_pause_took_hold_stays_quiet(tmp_path):
    code, _, pushes, launches = watch(tmp_path, st(pause="True", restart="clean", **DEAD))
    assert (code, launches, len(pushes)) == (5, 0, 1) and "GPU is free" in pushes[0]


def test_a_crash_line_written_by_a_planned_shutdown_relaunches(tmp_path):
    s = st(restart="clean", last="ENDED BY SHUTDOWN: CRASH in stage train (exit 1)", **DEAD)
    assert watch(tmp_path, s)[0::3] == (5, 1)


def test_a_failed_launch_is_not_pushed_as_continued(tmp_path):
    _, _, pushes, _ = watch(tmp_path, st(restart="clean", **DEAD), launch="LAUNCHED rv=8 pid=")
    assert len(pushes) == 1 and "waiting to continue" in pushes[0]


def test_an_unreachable_desktop_is_not_a_crash(tmp_path):
    code, _, pushes, launches = watch(tmp_path, None, None, None, None)
    assert (code, launches, len(pushes)) == (5, 0, 1) and "unreachable" in pushes[0]


def test_a_refused_relaunch_is_pushed_once_and_tried_again(tmp_path):
    s = st(restart="clean", **DEAD)
    code, _, pushes, launches = watch(tmp_path, s, s, launch="REFUSED: Blender is running")
    assert (code, launches, len(pushes)) == (5, 2, 1) and "Blender" in pushes[0]


@pytest.mark.parametrize("finish_code,want", [(0, 0), (1, 6)])
def test_done_runs_the_vps_checks_and_pushes_the_verdict(tmp_path, finish_code, want):
    """A finished chain is not a verdict: Gates V and H are settled on the VPS."""
    code, _, pushes, _ = watch(tmp_path, st(done="True", last="chain done", **DEAD),
                               finish_code=finish_code)
    assert code == want and len(pushes) == 1
    assert ("verdict ::" in pushes[0]) == (want == 0)


@pytest.mark.parametrize("bad_seed,code", [(None, 0), ("3", 1), ("9", 1)])
def test_finish_replays_every_seed_and_stops_if_either_half_fails(tmp_path, bad_seed, code):
    """Two background halves: a failure in one must not be hidden by the other."""
    e = tmp_path / "experiments" / "092_three_move_full_batch" / "outputs"
    e.mkdir(parents=True)
    py = tmp_path / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f"""#!/usr/bin/env bash
echo "$@" >> {tmp_path}/calls
case "$*" in *aggregate.py) echo "VERDICT: X"; exit 0;; esac
case " $* " in *" {bad_seed} "*) exit 1;; esac
""")
    py.chmod(0o755)
    r = subprocess.run(["bash", str(EXP / "finish092.sh")], capture_output=True, text=True,
                       timeout=60, env={**os.environ, "FINISH092_REPO": str(tmp_path),
                                        "FINISH092_NO_COPY": "1"})
    calls = (tmp_path / "calls").read_text()
    seeds = re.findall(r"--seeds ([\d ]+)", calls)
    assert sorted(int(s) for x in seeds for s in x.split()) == list(range(12))
    assert r.returncode == code and ("VERDICT: X" in r.stdout) == (code == 0)
