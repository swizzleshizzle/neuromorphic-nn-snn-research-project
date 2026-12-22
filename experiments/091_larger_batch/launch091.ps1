# Start chain091.ps1 detached from the ssh session (Win32_Process.Create), so a dropped
# connection never takes the run with it. Output goes to C:\Users\mlgbr\chain091.out.
$repo = "C:\Users\mlgbr\Desktop\Projects\neuromorphic-nn-snn-research-project"
$cmd = 'cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File ' + $repo + '\experiments\091_larger_batch\chain091.ps1 >> C:\Users\mlgbr\chain091.out 2>&1"'
$c = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "chain091" -and $_.Name -match "powershell" }).Count
if ($c -gt 0) { "chain091 already running ($c); not launching a second"; exit 0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd; CurrentDirectory=$repo}
"rv=$($r.ReturnValue) pid=$($r.ProcessId)"
