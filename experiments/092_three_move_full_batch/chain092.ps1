# EXP-092 chain for the desktop (desktop-ma4deik, RX 9070 XT). Stages, in spec order: check ->
# inputs (every file against the manifest) -> gatem (Michael's memory test, recorded) -> gateb (10 cube-table builds) -> tests -> gatee ->
# gatec (handover) -> gated (repeatability) -> preflight -> train (every leg twice) -> search.
# Re-runnable from the top: finished records are skipped and training continues from the last
# matched leg. The verdict is computed on the VPS (finish092.sh), never here.
# Launch it only with launch092.ps1, which refuses without the go file.
# Exit codes come from proc.py: 3 paused, 5 mismatch, 6 gate failed, 7 ask, else a crash. Every
# stop writes a line starting "STOP:" and nothing relaunches after one.
# NO BACKTICKS IN DOUBLE-QUOTED OUTPUT STRINGS, and NO COMMA-SEPARATED ARGUMENTS across ssh.
$base = "D:\gpu083"
$repo = "$base\repo"
$py = "$base\venv\Scripts\python.exe"
$exp = "experiments\092_three_move_full_batch"
$log = "$base\chain092.log"
$pause = "$base\pause092.txt"
$bootFile = "$base\chain092.boot"
Set-Location $repo
$src = Join-Path $repo "src"
$env:PYTHONPATH = $src
$env:PYTHONFAULTHANDLER = "1"
$env:EXP092_PAUSE_FILE = $pause
# Before torch loads: rocBLAS atomics are documented as non-deterministic.
$env:ROCBLAS_DEFAULT_ATOMICS_MODE = "0"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
function Say($m) { $line = (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + " " + $m; Add-Content -Path $log -Value $line; $line }
$boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString("yyyy-MM-dd HH:mm:ss")
Set-Content -Path $bootFile -Value $boot
Say "chain start at $(git rev-parse --short HEAD), boot $boot"
if (-not (Test-Path "$base\go092.txt")) { Say "STOP: no go file; Michael has not said go"; exit 1 }
foreach ($s in @("check","inputs","gatem","gateb","tests","gatee","gatec","gated","preflight","train","search")) {
    if (Test-Path $pause) { Say "PAUSED before stage $s"; exit 0 }
    Say "stage $s"
    $stageLog = Join-Path $repo ("$exp\stage_" + $s + ".log")
    if ($s -eq "check") {
        $where = & $py -c "import neuromorphic, sys; sys.stdout.write(neuromorphic.__file__)"
        if (-not $where -or -not $where.StartsWith($src, [System.StringComparison]::OrdinalIgnoreCase)) { Say "STOP: neuromorphic resolved to $where, expected under $src"; exit 1 }
        $gpu = & $py -c "import torch, sys; sys.stdout.write(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
        if ($gpu -notmatch "9070") { Say "STOP: the GPU is $gpu, expected the RX 9070 XT"; exit 1 }
        $dirty = git status --porcelain --untracked-files=no
        if ($LASTEXITCODE -ne 0) { Say "STOP: git status failed (exit $LASTEXITCODE)"; exit 1 }
        if ($dirty) { Say "STOP: tracked files differ from the commit: $dirty"; exit 1 }
        $dimms = @(Get-CimInstance Win32_PhysicalMemory)
        foreach ($d in $dimms) { Say ("memory " + $d.DeviceLocator + " " + $d.BankLabel + " " + $d.ConfiguredClockSpeed + " SN " + $d.SerialNumber) }
        if ($dimms.Count -ne 2) { Say "STOP: $($dimms.Count) memory sticks installed, expected the tested pair only"; exit 1 }
        $m = "$repo\$exp\gatem.json"
        if (-not (Test-Path $m)) { Say "STOP: no memory test recorded (gatem.json)"; exit 1 }
        $tested = (@((Get-Content $m -Raw | ConvertFrom-Json).sticks) | Sort-Object) -join "; "
        $here = (@($dimms | ForEach-Object { $_.DeviceLocator.Trim() + " " + $_.SerialNumber.Trim() }) | Sort-Object) -join "; "
        if ($tested -ne $here) { Say "STOP: installed sticks ($here) are not the tested pair ($tested)"; exit 1 }
        if (@($dimms | Where-Object { $_.ConfiguredClockSpeed -ne 2133 }).Count -gt 0) { Say "STOP: memory is not at 2133, the tested speed"; exit 1 }
        continue
    }
    if ($s -eq "tests") {
        # The CPU golden pins are bit-exact for the VPS only (EXP-084), and the search
        # test compares with laptop CPU outcomes; Gate E covers that here with its tolerance.
        & $py -m pytest tests/training/test_device_port.py tests/experiments/test_exp092.py tests/experiments/test_exp092_verdict.py -q -m "not slow" -k "not cpu_matches_golden and not exp088s_own_code" *>&1 | Tee-Object -FilePath $stageLog -Append | Out-Null
        $code = $LASTEXITCODE
        if ($code -ne 0) { Say "STOP: tests failed on the desktop (exit $code)"; exit 1 }
        continue
    }
    & $py -u (Join-Path $exp "run.py") --stage $s *>&1 | Tee-Object -FilePath $stageLog -Append | Out-Null
    $code = $LASTEXITCODE
    $why = "$(Get-Content $stageLog -Tail 40 | Where-Object { $_ -match '^STOP ' } | Select-Object -Last 1)"
    if ($code -eq 0) { Say "stage $s done"; continue }
    if ($code -eq 3) { Say "PAUSED during stage $s"; exit 0 }
    if ($code -eq 5) { Say "STOP: MISMATCH in stage $s, every desktop result is discarded. $why"; exit 1 }
    if ($code -eq 6) { Say "STOP: GATE FAILED in stage $s, the desktop is out. $why"; exit 1 }
    if ($code -eq 7) { Say "STOP: ASK MICHAEL, stage $s. $why"; exit 1 }
    Say "STOP: CRASH in stage $s (exit $code). $why"; exit 1
}
Set-Content -Path "$base\done092.txt" -Value (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
Say "chain done"
