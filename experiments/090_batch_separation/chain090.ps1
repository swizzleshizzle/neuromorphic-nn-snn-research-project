# EXP-090 chain for the laptop (SwizzlesDuo, CPU): check -> Gate C (copy EXP-087's arm D at
# 32,000) -> Gate R (train) replay of EXP-089's D3 39,751 to 40,000 at depth 3, batch 50 -> Gate V
# before training (D2s's batches end where D3's did; 4 workers) -> timing pre-flight (stops and
# asks above 2.5 s per update) -> Gate R (search: one D3-40k and one D40k depth-9 cell) and its
# comparison -> train (12 seeds, 4 workers, 32,000 to 40,000, two-move targets at batch 50) ->
# Gate V at 40,000 -> search (36 cells, 12 workers) -> Gate H (a) search replay -> Gate H (b)
# training replay -> aggregate into C:\Users\mlgbr\verdict090.txt.
# Re-runnable from the top: every stage skips finished work and training resumes its checkpoints,
# so a Windows Update restart costs at most 250 updates per seed (or the search wave in
# progress). It reads EXP-087's arm D, EXP-088's D40k and EXP-089's D3 (with EXP-089's
# laptop-only snapshots) in this checkout and never writes them. Launch it from the VPS with
# launch090.ps1 (Win32_Process.Create).
# NO BACKTICKS IN DOUBLE-QUOTED OUTPUT STRINGS, and NO COMMA-SEPARATED ARGUMENTS across ssh.
param([ValidateSet("check","gatec","gater","gatev","preflight","gaters","gaterchk","train","gatev40","search","gateha","gatehb","aggregate")][string]$From = "check")
$repo = "C:\Users\mlgbr\Desktop\Projects\neuromorphic-nn-snn-research-project"
$py = Join-Path $repo ".venv\Scripts\python.exe"
$exp = "experiments\090_batch_separation"
$out = Join-Path $repo "$exp\outputs"
$e87 = Join-Path $repo "experiments\087_two_move_longer\outputs"
$e88 = Join-Path $repo "experiments\088_two_move_40k\outputs"
$e89 = Join-Path $repo "experiments\089_three_move_targets\outputs"
$log = "C:\Users\mlgbr\chain090.log"
$verdictFile = "C:\Users\mlgbr\verdict090.txt"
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
$order = @("check","gatec","gater","gatev","preflight","gaters","gaterchk","train","gatev40","search","gateha","gatehb","aggregate")
$go = $false
foreach ($s in $order) {
    if ($s -eq $From) { $go = $true }
    if (-not $go) { continue }
    switch ($s) {
        "check" {
            $where = & $py -c "import neuromorphic, sys; sys.stdout.write(neuromorphic.__file__)"
            if (-not $where -or -not $where.StartsWith($src, [System.StringComparison]::OrdinalIgnoreCase)) { Say "STOP: neuromorphic resolved to $where, expected under $src"; exit 1 }
            # EXP-087's arm D (all four files, Gate C) and random sets; EXP-089's D3 snapshot at 39,751, judge, state and records (Gate R, Gate V); EXP-088's D40k judge and records.
            $have = & $py -c "import sys; from pathlib import Path; e = Path(r'$e87'); f = Path(r'$e88'); g = Path(r'$e89'); ok = all(all((e / 'arm_D' / f'judge_X_s{s}' / n).exists() for n in ('judge.pt', 'jt.pt', 'opt.pt', 'state.json')) and (e / f'exp087_randset_s{s}.json').exists() and (g / 'arm_D3' / f'judge_X_s{s}' / 'snap_u39751' / 'state.json').exists() and (g / 'arm_D3' / f'judge_X_s{s}' / 'judge.pt').exists() and (g / 'arm_D3' / f'judge_X_s{s}' / 'state.json').exists() and (g / f'exp089_J4V-D3-40k_d9_s{s}.json').exists() and (f / 'arm_D' / f'judge_X_s{s}' / 'judge.pt').exists() and (f / f'exp088_J4V-D40k_d9_s{s}.json').exists() for s in range(12)) and (f / 'exp088_J4V-D40k_d11_s0.json').exists(); sys.stdout.write(str(ok))"
            if ($have -ne "True") { Say "STOP: inputs missing in this checkout (EXP-087 arm D files or random sets, EXP-089 D3 snapshots, judges, states or records, or EXP-088 judges or records under 087_two_move_longer, 088_two_move_40k and 089_three_move_targets)"; exit 1 }
            # Gate R (search) compares with EXP-088's records, so a changed torch would void it.
            $tv = & $py -c "import json, sys, torch; from pathlib import Path; r = json.loads((Path(r'$e88') / 'exp088_J4V-D40k_d11_s0.json').read_text()); sys.stdout.write(str(torch.__version__ == r['torch_version']) + ' ' + torch.__version__ + ' ' + r['torch_version'])"
            if (("$tv" -split " ")[0] -ne "True") { Say "STOP: torch differs from EXP-088's ($tv); Gate R (search) would void"; exit 1 }
            $t = & $py -m pytest tests/experiments/test_exp090.py tests/training/test_value_iteration.py -q -m "not slow" 2>&1 | Out-String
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
            $eq = & $py -c "import json, sys; from pathlib import Path; rs = [json.loads(p.read_text()) for p in sorted(Path(r'$out').glob('exp090_R_D3_s*.json'))]; sys.stdout.write(str(len(rs) == 2 and all(r.get('equal') is True for r in rs)))"
            Say ("gate R (train) equal " + $eq)
            if ($eq -ne "True") { Say "STOP: Gate R (train) failed, reference not reproduced; the experiment would be VOID"; exit 1 }
        }
        "gatev" {
            $code = Inline "gatev" "gatev.py" @("--stage", "pre", "--workers", "4", "--out-dir", $out)
            if ($code -ne 0) { Say "STOP: Gate V failed before training (exit $code), D2s's batches do not end where D3's did; see stage_gatev.log"; exit 1 }
        }
        "preflight" {
            Stage "preflight" "preflight.py" @("--device", "cpu")
            $ok = & $py -c "import json, sys; from pathlib import Path; r = json.loads((Path(r'$out') / 'exp090_preflight.json').read_text()); sys.stdout.write(str(r['launch_ok']) + ' ' + str(round(r['s_per_update'], 2)))"
            Say ("pre-flight launch_ok " + $ok)
            # The record is measured once and kept. An approved slow run passes through an override file Michael asks for, never by rewriting the record.
            $approved = Test-Path (Join-Path $out "exp090_preflight_approved.txt")
            if ((("$ok" -split " ")[0] -ne "True") -and -not $approved) { Say "STOP: pre-flight above 2.5 s per update ($ok), ask Michael; see exp090_preflight.json"; exit 1 }
        }
        # Gate R (search) runs before training: D40k never changes, so a reference that does
        # not reproduce voids in hours instead of after days.
        "gaters" { Stage "gaters" "gater.py" @("--part", "search", "--device", "cpu") }
        "gaterchk" {
            $code = Inline "gaterchk" "aggregate.py" @("--gate-r", "--out-dir", $out)
            if ($code -ne 0) { Say "STOP: Gate R (search) failed (exit $code), reference not reproduced; the experiment would be VOID; see stage_gaterchk.log"; exit 1 }
        }
        "train" { Stage "train" "train.py" @("--device", "cpu", "--workers", "4") }
        "gatev40" {
            $code = Inline "gatev40" "gatev.py" @("--stage", "post", "--out-dir", $out)
            if ($code -ne 0) { Say "STOP: Gate V failed at 40,000, D2s did not train on D3's batches; see stage_gatev40.log"; exit 1 }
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
