# EXP-088 chain for the laptop (SwizzlesDuo, CPU): check -> Gate C (copy EXP-087's final arm D)
# -> Gate R (train) replay of EXP-087's arm D -> never-seen and seen sets with Gates V and S (4
# workers) -> pre-flight (fresh-process sets sha) -> Gate R (search) -> train (12 seeds, 4
# workers, 32,000 to 40,000) -> Gate V at 40,000 -> search (84 cells, 12 workers) -> Gate H (a)
# search replay -> Gate H (b) training replay -> aggregate into C:\Users\mlgbr\verdict088.txt.
# Re-runnable from the top: every stage skips finished work and training resumes its checkpoints,
# so a Windows Update restart costs at most 250 updates per seed (or the search wave in
# progress). It reads EXP-087's arm D (with its laptop-only target network, optimizer and
# snapshots) in this checkout and never writes it. Launch it from the VPS with launch088.ps1
# (Win32_Process.Create).
# NO BACKTICKS IN DOUBLE-QUOTED OUTPUT STRINGS, and NO COMMA-SEPARATED ARGUMENTS across ssh.
param([ValidateSet("check","gatec","gater","sets","preflight","gaters","train","gatev","search","gateha","gatehb","aggregate")][string]$From = "check")
$repo = "C:\Users\mlgbr\Desktop\Projects\neuromorphic-nn-snn-research-project"
$py = Join-Path $repo ".venv\Scripts\python.exe"
$exp = "experiments\088_two_move_40k"
$out = Join-Path $repo "$exp\outputs"
$e87 = Join-Path $repo "experiments\087_two_move_longer\outputs"
$log = "C:\Users\mlgbr\chain088.log"
$verdictFile = "C:\Users\mlgbr\verdict088.txt"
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
$order = @("check","gatec","gater","sets","preflight","gaters","train","gatev","search","gateha","gatehb","aggregate")
$go = $false
foreach ($s in $order) {
    if ($s -eq $From) { $go = $true }
    if (-not $go) { continue }
    switch ($s) {
        "check" {
            $where = & $py -c "import neuromorphic, sys; sys.stdout.write(neuromorphic.__file__)"
            if (-not $where -or -not $where.StartsWith($src, [System.StringComparison]::OrdinalIgnoreCase)) { Say "STOP: neuromorphic resolved to $where, expected under $src"; exit 1 }
            $have = & $py -c "import sys; from pathlib import Path; e = Path(r'$e87'); d = e / 'arm_D'; ok = all(all((d / f'judge_X_s{s}' / f).exists() for f in ('judge.pt', 'jt.pt', 'opt.pt', 'state.json')) and (d / f'judge_X_s{s}' / 'snap_u31751' / 'state.json').exists() and (e / f'exp087_randset_s{s}.json').exists() for s in range(12)) and (e / 'exp087_J4V-D32k_d11_s0.json').exists(); sys.stdout.write(str(ok))"
            if ($have -ne "True") { Say "STOP: EXP-087 arm D files, snapshots, random sets or records missing in this checkout"; exit 1 }
            # Gate R (search) compares torch_version with EXP-087's records, so a changed torch would void it.
            $tv = & $py -c "import json, sys, torch; from pathlib import Path; r = json.loads((Path(r'$e87') / 'exp087_J4V-D32k_d11_s0.json').read_text()); sys.stdout.write(str(torch.__version__ == r['torch_version']) + ' ' + torch.__version__ + ' ' + r['torch_version'])"
            if (("$tv" -split " ")[0] -ne "True") { Say "STOP: torch differs from EXP-087's ($tv); Gate R (search) would void"; exit 1 }
            $t = & $py -m pytest tests/experiments/test_exp088.py tests/training/test_value_iteration.py -q -m "not slow" 2>&1 | Out-String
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
            $eq = & $py -c "import json, sys; from pathlib import Path; rs = [json.loads(p.read_text()) for p in sorted(Path(r'$out').glob('exp088_R_D_s*.json'))]; sys.stdout.write(str(len(rs) == 2 and all(r.get('equal') is True for r in rs)))"
            Say ("gate R (train) equal " + $eq)
            if ($eq -ne "True") { Say "STOP: Gate R (train) failed, reference not reproduced; the experiment would be VOID"; exit 1 }
        }
        "sets" {
            $code = Inline "sets" "sets.py" @("--workers", "4", "--out-dir", $out)
            if ($code -ne 0) { Say "STOP: Gate V or Gate S failed (exit $code), the sets are not usable; see stage_sets.log"; exit 1 }
        }
        "preflight" {
            Stage "preflight" "preflight.py" @("--device", "cpu")
            $ok = & $py -c "import json, sys; from pathlib import Path; r = json.loads((Path(r'$out') / 'exp088_preflight.json').read_text()); sys.stdout.write(str(r['launch_ok']))"
            Say ("pre-flight launch_ok " + $ok)
            if ($ok -ne "True") { Say "STOP: set builder not deterministic, a fresh process drew other sets; see exp088_preflight.json"; exit 1 }
        }
        # Gate R (search) runs before training: D32k never changes, so a reference that does
        # not reproduce voids in hours instead of after three days.
        "gaters" { Stage "gaters" "gater.py" @("--part", "search", "--device", "cpu") }
        "train" { Stage "train" "train.py" @("--device", "cpu", "--workers", "4") }
        "gatev" {
            $code = Inline "gatev" "gatev.py" @("--out-dir", $out)
            if ($code -ne 0) { Say "STOP: Gate V failed at 40,000, training is not the replayed stream; see stage_gatev.log"; exit 1 }
        }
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
