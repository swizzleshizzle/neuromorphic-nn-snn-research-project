# EXP-091 chain for the laptop (SwizzlesDuo, CPU): check -> Gate C (copy EXP-087's arm D at
# 32,000) -> Gate R (train) replay of EXP-088's D 39,751 to 40,000 at depth 2, batch 222 ->
# timing pre-flight (stops and asks above 13 s per update) -> Gate R (search: one D40k depth-9
# and one D40k random cell) and its comparison -> train (12 seeds, 4 workers, 32,000 to 40,000,
# two-move targets at batch 444) -> distinct-state count (4 workers) -> search (36 cells plus
# Gate H (a)'s random re-run, 12 workers) -> Gate H (a) fill-in -> Gate H (b) training replay ->
# aggregate into C:\Users\mlgbr\verdict091.txt.
# Re-runnable from the top: every stage skips finished work and training resumes its checkpoints,
# so a restart costs at most 250 updates per seed (or the search cells in progress). It reads
# EXP-087's arm D and EXP-088's D40k (with EXP-088's laptop-only snapshots) in this checkout and
# never writes them. Launch it from the VPS with launch091.ps1 (Win32_Process.Create).
# PAUSE (spec section 4): while C:\Users\mlgbr\pause091.txt exists the chain stops before its
# next stage, and training stops each seed at its next checkpoint (train.py exits 3); either way
# the chain logs a PAUSED line and exits 0. resume091.ps1 removes the file and relaunches.
# NO BACKTICKS IN DOUBLE-QUOTED OUTPUT STRINGS, and NO COMMA-SEPARATED ARGUMENTS across ssh.
param([ValidateSet("check","gatec","gater","preflight","gaters","gaterchk","train","count","search","gateha","gatehb","aggregate")][string]$From = "check")
$repo = "C:\Users\mlgbr\Desktop\Projects\neuromorphic-nn-snn-research-project"
$py = Join-Path $repo ".venv\Scripts\python.exe"
$exp = "experiments\091_larger_batch"
$out = Join-Path $repo "$exp\outputs"
$e87 = Join-Path $repo "experiments\087_two_move_longer\outputs"
$e88 = Join-Path $repo "experiments\088_two_move_40k\outputs"
$log = "C:\Users\mlgbr\chain091.log"
$pause = "C:\Users\mlgbr\pause091.txt"
$verdictFile = "C:\Users\mlgbr\verdict091.txt"
Set-Location $repo
$src = Join-Path $repo "src"
$env:PYTHONPATH = $src
$env:PYTHONFAULTHANDLER = "1"
function Say($m) { $line = (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + " " + $m; Add-Content -Path $log -Value $line; $line }
function WriteVerdict($text) {
    Set-Content -Path ($verdictFile + ".tmp") -Value $text
    Move-Item -Force ($verdictFile + ".tmp") $verdictFile
}
function Stage($name, $script, $argv) {
    Say "stage $name"
    $stageLog = Join-Path $repo ("$exp\stage_" + $name + ".log")
    & $py -u (Join-Path $exp $script) @argv *>&1 | Tee-Object -FilePath $stageLog -Append | Out-Null
    $code = $LASTEXITCODE
    Say "stage $name exit $code"
    if (($code -eq 3) -and (Test-Path $pause)) { Say "PAUSED during stage $name; run resume091.ps1 to continue"; exit 0 }
    if ($code -ne 0) { Say "STOP: stage $name failed"; exit 1 }
}
function Inline($name, $script, $argv) {
    # A voiding gate is a deliberate STOP, so the watcher pushes it instead of relaunching.
    # Every other output is discarded: a PowerShell function returns ALL uncaptured output, so
    # an unsilenced Say would make the caller's exit code an array.
    Say "stage $name" | Out-Null
    & $py -u (Join-Path $exp $script) @argv *>&1 | Tee-Object -FilePath (Join-Path $repo ("$exp\stage_" + $name + ".log")) -Append | Out-Null
    $code = $LASTEXITCODE
    Say "stage $name exit $code" | Out-Null
    return $code
}
Say "chain start from $From at $(git rev-parse --short HEAD)"
$order = @("check","gatec","gater","preflight","gaters","gaterchk","train","count","search","gateha","gatehb","aggregate")
$go = $false
foreach ($s in $order) {
    if ($s -eq $From) { $go = $true }
    if (-not $go) { continue }
    if (Test-Path $pause) { Say "PAUSED before stage $s; run resume091.ps1 to continue"; exit 0 }
    switch ($s) {
        "check" {
            $where = & $py -c "import neuromorphic, sys; sys.stdout.write(neuromorphic.__file__)"
            if (-not $where -or -not $where.StartsWith($src, [System.StringComparison]::OrdinalIgnoreCase)) { Say "STOP: neuromorphic resolved to $where, expected under $src"; exit 1 }
            # EXP-087's arm D (all four files, Gate C), random sets and D32k records; EXP-088's D snapshot at 39,751, judge and records (Gate R, the reference).
            $have = & $py -c "import sys; from pathlib import Path; e = Path(r'$e87'); f = Path(r'$e88'); ok = all(all((e / 'arm_D' / f'judge_X_s{s}' / n).exists() for n in ('judge.pt', 'jt.pt', 'opt.pt', 'state.json')) and (e / f'exp087_randset_s{s}.json').exists() and (f / 'arm_D' / f'judge_X_s{s}' / 'snap_u39751' / 'state.json').exists() and (f / 'arm_D' / f'judge_X_s{s}' / 'judge.pt').exists() and all((f / f'exp088_J4V-D40k_{c}_s{s}.json').exists() and (e / f'exp087_J4V-D32k_{c}_s{s}.json').exists() for c in ('d9', 'd11', 'rand')) for s in range(12)); sys.stdout.write(str(ok))"
            if ($have -ne "True") { Say "STOP: inputs missing in this checkout (EXP-087 arm D files, random sets or D32k records, or EXP-088 D snapshots, judges or records under 087_two_move_longer and 088_two_move_40k)"; exit 1 }
            # Finished stages are skipped on a relaunch, so after a pull their records would keep the old commit and the aggregate would refuse the mix days later.
            $mix = & $py -c "import json, subprocess, sys; from pathlib import Path; h = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip(); sys.stdout.write(' '.join(p.name for p in sorted(Path(r'$out').glob('exp091_*.json')) if json.loads(p.read_text()).get('git_commit') != h))"
            if (($LASTEXITCODE -ne 0) -or $mix) { Say "STOP: records from another commit than this checkout ($mix); the aggregate would refuse them"; exit 1 }
            # Gate R (search) compares with EXP-088's records, so a changed torch would void it.
            $tv = & $py -c "import json, sys, torch; from pathlib import Path; r = json.loads((Path(r'$e88') / 'exp088_J4V-D40k_d11_s0.json').read_text()); sys.stdout.write(str(torch.__version__ == r['torch_version']) + ' ' + torch.__version__ + ' ' + r['torch_version'])"
            if (("$tv" -split " ")[0] -ne "True") { Say "STOP: torch differs from EXP-088's ($tv); Gate R (search) would void"; exit 1 }
            $t = & $py -m pytest tests/experiments/test_exp091.py tests/training/test_value_iteration.py -q -m "not slow" 2>&1 | Out-String
            $code = $LASTEXITCODE
            Add-Content -Path (Join-Path $repo "$exp\stage_check.log") -Value $t
            Say ("check pytest exit " + $code + ": " + ($t.Trim() -split '\r?\n')[-1])
            if ($code -ne 0) { Say "STOP: tests failed on the laptop"; exit 1 }
        }
        "gatec" {
            $code = Inline "gatec" "gatec.py" @("--out-dir", $out)
            if ($code -ne 0) { Say "STOP: Gate C failed (exit $code), the experiment is VOID; see stage_gatec.log"; exit 1 }
        }
        "gater" {
            Stage "gater" "gater.py" @("--part", "train", "--device", "cpu")
            $eq = & $py -c "import json, sys; from pathlib import Path; rs = [json.loads(p.read_text()) for p in sorted(Path(r'$out').glob('exp091_R_D_s*.json'))]; sys.stdout.write(str(len(rs) == 2 and all(r.get('equal') is True for r in rs)))"
            Say ("gate R (train) equal " + $eq)
            if ($eq -ne "True") { Say "STOP: Gate R (train) failed, reference not reproduced; the experiment would be VOID"; exit 1 }
        }
        "preflight" {
            Stage "preflight" "preflight.py" @("--device", "cpu")
            $ok = & $py -c "import json, sys; from pathlib import Path; r = json.loads((Path(r'$out') / 'exp091_preflight.json').read_text()); sys.stdout.write(str(r['launch_ok']) + ' ' + str(round(r['s_per_update'], 2)))"
            Say ("pre-flight launch_ok " + $ok)
            # The record is measured once and kept. An approved slow run passes through an override file Michael asks for, never by rewriting the record.
            $approved = Test-Path (Join-Path $out "exp091_preflight_approved.txt")
            if ((("$ok" -split " ")[0] -ne "True") -and -not $approved) { Say "STOP: pre-flight above 13 s per update ($ok), ask Michael; see exp091_preflight.json"; exit 1 }
        }
        # Gate R (search) runs before training: D40k never changes, so a reference that does
        # not reproduce voids in hours instead of after days.
        "gaters" { Stage "gaters" "gater.py" @("--part", "search", "--device", "cpu") }
        "gaterchk" {
            $code = Inline "gaterchk" "aggregate.py" @("--gate-r", "--out-dir", $out)
            if ($code -ne 0) { Say "STOP: Gate R (search) failed (exit $code), reference not reproduced; the experiment would be VOID; see stage_gaterchk.log"; exit 1 }
        }
        "train" { Stage "train" "train.py" @("--device", "cpu", "--workers", "4") }
        "count" { Stage "count" "count.py" @("--workers", "4") }
        "search" { Stage "search" "evaluate.py" @("--device", "cpu", "--workers", "12") }
        "gateha" { Stage "gateha" "gateh.py" @("--part", "a", "--device", "cpu") }
        "gatehb" { Stage "gatehb" "gateh.py" @("--part", "b", "--device", "cpu") }
        "aggregate" {
            $a = & $py (Join-Path $exp "aggregate.py") 2>&1 | Out-String
            $code = $LASTEXITCODE
            Say ("aggregate exit " + $code)
            # Written only on success, so a watcher never mistakes an error for a verdict.
            if ($code -ne 0) { Say ("STOP: the aggregate exited " + $code + ": " + $a.Trim()); exit 1 }
            WriteVerdict $a
        }
    }
}
Say "chain done"
