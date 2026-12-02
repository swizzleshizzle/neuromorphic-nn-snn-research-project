# EXP-086 chain for the laptop (SwizzlesDuo, CPU): check -> Gate C (rebuild O's start for arm D)
# -> Gate R (train) replay of EXP-085 arm O -> pre-flight and the cost guard -> train (12 seeds,
# 4 workers) -> search (24 cells, 12 workers) -> Gate H (a) search replay and Gate R (search) ->
# Gate H (b) training replay -> aggregate into C:\Users\mlgbr\verdict086.txt. Re-runnable from
# the top: every stage skips finished work and training resumes its checkpoints, so a Windows
# Update restart costs at most 250 updates per seed. It reads EXP-085's start/ folders, arm O
# snapshots and tracked records in this checkout and never writes them. Launch it from the VPS
# with launch086.ps1 (Win32_Process.Create).
# NO BACKTICKS IN DOUBLE-QUOTED OUTPUT STRINGS, and NO COMMA-SEPARATED ARGUMENTS across ssh.
param([ValidateSet("check","gatec","gater","preflight","train","search","gateha","gatehb","aggregate")][string]$From = "check")
$repo = "C:\Users\mlgbr\Desktop\Projects\neuromorphic-nn-snn-research-project"
$py = Join-Path $repo ".venv\Scripts\python.exe"
$exp = "experiments\086_two_step_targets"
$out = Join-Path $repo "$exp\outputs"
$e85 = Join-Path $repo "experiments\085_outward_walks\outputs"
$log = "C:\Users\mlgbr\chain086.log"
$verdictFile = "C:\Users\mlgbr\verdict086.txt"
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
    if ($code -ne 0) { Say "STOP: stage $name failed"; exit 1 }
}
Say "chain start from $From at $(git rev-parse --short HEAD)"
$order = @("check","gatec","gater","preflight","train","search","gateha","gatehb","aggregate")
$go = $false
foreach ($s in $order) {
    if ($s -eq $From) { $go = $true }
    if (-not $go) { continue }
    switch ($s) {
        "check" {
            $where = & $py -c "import neuromorphic, sys; sys.stdout.write(neuromorphic.__file__)"
            if (-not $where -or -not $where.StartsWith($src, [System.StringComparison]::OrdinalIgnoreCase)) { Say "STOP: neuromorphic resolved to $where, expected under $src"; exit 1 }
            $have = & $py -c "import sys; from pathlib import Path; o = Path(r'$e85'); ok = all((o / 'start' / f'judge_X_s{s}' / 'state.json').exists() and (o / 'arm_O' / f'judge_X_s{s}' / 'snap_u23751' / 'state.json').exists() and (o / 'arm_O' / f'judge_X_s{s}' / 'judge.pt').exists() and (o / f'exp085_rebase_O_s{s}.json').exists() for s in range(12)); sys.stdout.write(str(ok))"
            if ($have -ne "True") { Say "STOP: EXP-085 start folders, arm O snapshots or records missing in this checkout"; exit 1 }
            # Gate R (search) compares torch_version with EXP-085's records, so a changed torch would void it after the whole run.
            $tv = & $py -c "import json, sys, torch; from pathlib import Path; r = json.loads((Path(r'$e85') / 'exp085_J4V-O_d9_s0.json').read_text()); sys.stdout.write(str(torch.__version__ == r['torch_version']) + ' ' + torch.__version__ + ' ' + r['torch_version'])"
            if (("$tv" -split " ")[0] -ne "True") { Say "STOP: torch differs from EXP-085's ($tv); Gate R (search) would void"; exit 1 }
            $t = & $py -m pytest tests/experiments/test_exp086.py tests/training/test_value_iteration.py -q -m "not slow" 2>&1 | Out-String
            $code = $LASTEXITCODE
            Add-Content -Path (Join-Path $repo "$exp\stage_check.log") -Value $t
            Say ("check pytest exit " + $code + ": " + ($t.Trim() -split '\r?\n')[-1])
            if ($code -ne 0) { Say "STOP: tests failed on the laptop"; exit 1 }
        }
        "gatec" {
            # A voiding Gate C is a deliberate STOP, so the watcher pushes it instead of relaunching.
            Say "stage gatec"
            & $py -u (Join-Path $exp "gatec.py") "--out-dir" $out *>&1 | Tee-Object -FilePath (Join-Path $repo "$exp\stage_gatec.log") -Append | Out-Null
            $code = $LASTEXITCODE
            Say "stage gatec exit $code"
            if ($code -ne 0) { Say "STOP: Gate C failed (exit $code), the experiment is VOID; see stage_gatec.log"; exit 1 }
        }
        "gater" {
            Stage "gater" "gater.py" @("--part", "train", "--device", "cpu")
            $eq = & $py -c "import json, sys; from pathlib import Path; rs = [json.loads(p.read_text()) for p in sorted(Path(r'$out').glob('exp086_R_O_s*.json'))]; sys.stdout.write(str(len(rs) == 2 and all(r.get('equal') is True for r in rs)))"
            Say ("gate R (train) equal " + $eq)
            if ($eq -ne "True") { Say "STOP: Gate R (train) failed, control not reproduced; the experiment would be VOID"; exit 1 }
        }
        "preflight" {
            Stage "preflight" "preflight.py" @("--device", "cpu")
            $ok = & $py -c "import json, sys; from pathlib import Path; r = json.loads((Path(r'$out') / 'exp086_preflight.json').read_text()); sys.stdout.write(str(r['launch_ok']) + ' ' + format(r['ratio'], '.2f'))"
            $parts = "$ok" -split " "
            Say ("pre-flight launch_ok " + $ok)
            if ($parts[0] -ne "True") { Say ("STOP: cost guard, D is " + $parts[1] + "x O per update, over 1.5x; ask Michael"); exit 1 }
        }
        "train" { Stage "train" "train.py" @("--device", "cpu", "--workers", "4") }
        "search" { Stage "search" "evaluate.py" @("--device", "cpu", "--workers", "12") }
        "gateha" {
            Stage "gateha" "gateh.py" @("--part", "a", "--device", "cpu")
            Stage "gaters" "gater.py" @("--part", "search", "--device", "cpu")
        }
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
