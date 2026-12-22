# Resume EXP-091 after a pause (spec section 4): remove the stop file and relaunch the chain,
# unless one is still running. While the run is still stopping the file stays: removing it then
# would strand the seeds that already paused. Every stage resumes where it stopped. Run it with
#   powershell -NoProfile -ExecutionPolicy Bypass -File <this file>
$f = "C:\Users\mlgbr\pause091.txt"
$c = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "chain091" -and $_.Name -match "powershell" }).Count
$n = @(Get-Process | Where-Object { $_.ProcessName -match "^python" }).Count
if (($c -gt 0) -or ($n -gt 0)) { "still running or still stopping (chain $c, python $n); nothing changed. If you paused it, try again when status091.ps1 shows py 0|ch 0"; exit 1 }
if (Test-Path $f) { Remove-Item $f }
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "launch091.ps1")
