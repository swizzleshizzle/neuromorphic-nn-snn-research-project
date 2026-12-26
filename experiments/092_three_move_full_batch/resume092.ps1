# Continue EXP-092 after a pause. Refuses while the run is still stopping, since removing the
# pause file then would leave it half stopped.
$f = "D:\gpu083\pause092.txt"
$n = @(Get-CimInstance Win32_Process | Where-Object { ($_.Name -match "powershell" -and $_.CommandLine -match "chain092") -or ($_.Name -match "^python" -and $_.CommandLine -match "092_three_move") }).Count
if ($n -gt 0) { "still running or still stopping ($n processes); nothing changed, try again shortly"; exit 1 }
if (@(Get-Process -Name "blender" -ErrorAction SilentlyContinue).Count -gt 0) { "REFUSED: Blender is running; still paused"; exit 1 }
if (Test-Path $f) { Remove-Item $f }
$r = "$(& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "launch092.ps1"))"
$r
# Not started: stay paused, so the watcher does not take the idle PC for a dead run.
if ($r -notmatch "LAUNCHED rv=0") { Set-Content -Path $f -Value "still paused: $r"; exit 1 }
