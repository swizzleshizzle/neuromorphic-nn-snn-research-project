# Start chain092.ps1 detached from the ssh session (Win32_Process.Create). Refuses without the go
# file (created only on Michael's own word), while paused, while a chain runs, or while Blender
# runs (BAP renders and this run must not overlap). Also refuses after a blue screen, power loss or
# unexplained restart, until crash_ok092.txt says Michael has decided; that file works once.
$base = "D:\gpu083"
$repo = "$base\repo"
if (-not (Test-Path "$base\go092.txt")) { "REFUSED: no go file; Michael has not said go"; exit 1 }
if (Test-Path "$base\pause092.txt") { "REFUSED: paused; use resume092.ps1"; exit 1 }
$procs = @(Get-CimInstance Win32_Process)
if (-not $procs) { "REFUSED: could not list processes"; exit 1 }
if (@($procs | Where-Object { $_.Name -match "powershell" -and $_.CommandLine -match "chain092" }).Count -gt 0) { "REFUSED: chain092 already running"; exit 1 }
if (@($procs | Where-Object { $_.Name -match "^python" -and $_.CommandLine -match "092_three_move" }).Count -gt 0) { "REFUSED: a python process of this run is still going"; exit 1 }
if (@($procs | Where-Object { $_.Name -eq "blender.exe" }).Count -gt 0) { "REFUSED: Blender is running"; exit 1 }
$status = & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "status092.ps1")
if ("$status" -match "\|restart (dirty|unknown)\|") {
    if (-not (Test-Path "$base\crash_ok092.txt")) { "REFUSED: the PC did not shut down cleanly since the last launch; Michael decides"; exit 1 }
    Remove-Item "$base\crash_ok092.txt"
}
$cmd = 'cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File ' + $repo + '\experiments\092_three_move_full_batch\chain092.ps1 >> ' + $base + '\chain092.out 2>&1"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=$repo}
"LAUNCHED rv=$($r.ReturnValue) pid=$($r.ProcessId)"
