# Resume EXP-091 after a pause (spec section 4): remove the stop file and relaunch the chain,
# unless one is still running. Every stage resumes where it stopped.
$f = "C:\Users\mlgbr\pause091.txt"
if (Test-Path $f) { Remove-Item $f }
$c = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "chain091" -and $_.Name -match "powershell" }).Count
if ($c -gt 0) { "chain091 still running ($c); not relaunching"; exit 0 }
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "launch091.ps1")
