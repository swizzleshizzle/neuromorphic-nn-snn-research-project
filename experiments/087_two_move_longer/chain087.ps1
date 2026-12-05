# EXP-087 chain for the laptop (SwizzlesDuo, CPU): check -> Gate C (copy EXP-086's final arm D)
# -> Gate R (train) replay of EXP-086's arm D -> random sets and Gate S -> pre-flight (random-cell
# timing, sampler determinism) -> Gate R (search) -> train (12 seeds, 4 workers, 24,000 to 32,000) -> search (60
# cells, 12 workers) -> Gate H (a) search replay -> Gate H (b) training
# replay -> aggregate into C:\Users\mlgbr\verdict087.txt. Re-runnable from the top: every stage
# skips finished work and training resumes its checkpoints, so a Windows Update restart costs at
# most 250 updates per seed. It reads EXP-086's arm D (with its laptop-only target network,
# optimizer and snapshots) and EXP-085's arm O in this checkout and never writes them. Launch it
# from the VPS with launch087.ps1 (Win32_Process.Create).
# NO BACKTICKS IN DOUBLE-QUOTED OUTPUT STRINGS, and NO COMMA-SEPARATED ARGUMENTS across ssh.
param([ValidateSet("check","gatec","gater","randset","preflight","gaters","train","search","gateha","gatehb","aggregate")][string]$From = "check")
$repo = "C:\Users\mlgbr\Desktop\Projects\neuromorphic-nn-snn-research-project"
$py = Join-Path $repo ".venv\Scripts\python.exe"
$exp = "experiments\087_two_move_longer"
$out = Join-Path $repo "$exp\outputs"
$e86 = Join-Path $repo "experiments\086_two_step_targets\outputs"
$e85 = Join-Path $repo "experiments\085_outward_walks\outputs"
$log = "C:\Users\mlgbr\chain087.log"
$verdictFile = "C:\Users\mlgbr\verdict087.txt"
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
$order = @("check","gatec","gater","randset","preflight","gaters","train","search","gateha","gatehb","aggregate")
$go = $false
foreach ($s in $order) {
    if ($s -eq $From) { $go = $true }
    if (-not $go) { continue }
    switch ($s) {
        "check" {
            $where = & $py -c "import neuromorphic, sys; sys.stdout.write(neuromorphic.__file__)"
            if (-not $where -or -not $where.StartsWith($src, [System.StringComparison]::OrdinalIgnoreCase)) { Say "STOP: neuromorphic resolved to $where, expected under $src"; exit 1 }
            $have = & $py -c "import sys; from pathlib import Path; d = Path(r'$e86') / 'arm_D'; o = Path(r'$e85') / 'arm_O'; ok = all(all((d / f'judge_X_s{s}' / f).exists() for f in ('judge.pt', 'jt.pt', 'opt.pt', 'state.json')) and (d / f'judge_X_s{s}' / 'snap_u23751' / 'state.json').exists() and (o / f'judge_X_s{s}' / 'judge.pt').exists() for s in range(12)) and (Path(r'$e86') / 'exp086_J4V-D_d9_s0.json').exists(); sys.stdout.write(str(ok))"
            if ($have -ne "True") { Say "STOP: EXP-086 arm D files, snapshots or records, or EXP-085 arm O judges, missing in this checkout"; exit 1 }
            # Gate R (search) compares torch_version with EXP-086's records, so a changed torch would void it after the whole run.
            $tv = & $py -c "import json, sys, torch; from pathlib import Path; r = json.loads((Path(r'$e86') / 'exp086_J4V-D_d9_s0.json').read_text()); sys.stdout.write(str(torch.__version__ == r['torch_version']) + ' ' + torch.__version__ + ' ' + r['torch_version'])"
            if (("$tv" -split " ")[0] -ne "True") { Say "STOP: torch differs from EXP-086's ($tv); Gate R (search) would void"; exit 1 }
            $t = & $py -m pytest tests/experiments/test_exp087.py tests/training/test_value_iteration.py -q -m "not slow" 2>&1 | Out-String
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
            $eq = & $py -c "import json, sys; from pathlib import Path; rs = [json.loads(p.read_text()) for p in sorted(Path(r'$out').glob('exp087_R_D_s*.json'))]; sys.stdout.write(str(len(rs) == 2 and all(r.get('equal') is True for r in rs)))"
            Say ("gate R (train) equal " + $eq)
            if ($eq -ne "True") { Say "STOP: Gate R (train) failed, reference not reproduced; the experiment would be VOID"; exit 1 }
        }
        "randset" {
            # Gate S voids the whole run, so a failure is a deliberate STOP before any training.
            Say "stage randset"
            & $py -u (Join-Path $exp "randset.py") "--out-dir" $out *>&1 | Tee-Object -FilePath (Join-Path $repo "$exp\stage_randset.log") -Append | Out-Null
            $code = $LASTEXITCODE
            Say "stage randset exit $code"
            if ($code -ne 0) { Say "STOP: Gate S failed (exit $code), the random set is not uniform; see stage_randset.log"; exit 1 }
        }
        "preflight" {
            Stage "preflight" "preflight.py" @("--device", "cpu")
            $ok = & $py -c "import json, sys; from pathlib import Path; r = json.loads((Path(r'$out') / 'exp087_preflight.json').read_text()); sys.stdout.write(str(r['launch_ok']) + ' ' + format(r['s_per_state'], '.1f'))"
            $parts = "$ok" -split " "
            Say ("pre-flight launch_ok " + $ok)
            if ($parts[0] -ne "True") { Say "STOP: sampler not deterministic, a fresh process drew another set; see exp087_preflight.json"; exit 1 }
        }
        # Spec section 13: Gate R (search) runs before training; D24k never changes, so a
        # reference that does not reproduce voids in an hour instead of after two days.
        "gaters" { Stage "gaters" "gater.py" @("--part", "search", "--device", "cpu") }
        "train" { Stage "train" "train.py" @("--device", "cpu", "--workers", "4") }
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
