# One status line for the VPS watcher: done file present | this run's python processes | chain
# processes | matched legs | search records | pause file present | what the last restart was |
# last chain log line. The restart field compares the boot time with the one the chain started
# under: same (no restart), clean (Windows recorded a planned one, such as an update), dirty (blue
# screen, power loss or unexpected shutdown) or unknown.
$base = "D:\gpu083"
$o = "$base\repo\experiments\092_three_move_full_batch\outputs"
$done = Test-Path "$base\done092.txt"
$x = @(Get-ChildItem $o -Filter "exp092_X_*.json" -ErrorAction SilentlyContinue).Count
$s = @(Get-ChildItem $o -Filter "exp092_*J4V-*.json" -ErrorAction SilentlyContinue).Count
$procs = @(Get-CimInstance Win32_Process)
$n = @($procs | Where-Object { $_.Name -match "^python" -and $_.CommandLine -match "092_three_move" }).Count
$c = @($procs | Where-Object { $_.Name -match "powershell" -and $_.CommandLine -match "chain092" }).Count
$p = Test-Path "$base\pause092.txt"
$why = "none"
$last = ""
if (Test-Path "$base\chain092.log") {
    $last = (Get-Content "$base\chain092.log" -Tail 1)
    $now = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime
    $then = [datetime]::ParseExact((Get-Content "$base\chain092.boot" -Tail 1).Trim(), "yyyy-MM-dd HH:mm:ss", $null)
    if ([Math]::Abs(($now - $then).TotalSeconds) -lt 120) { $why = "same" } else {
        $since = (Get-Item "$base\chain092.log").LastWriteTime.AddMinutes(-2)
        $ev = @(Get-WinEvent -FilterHashtable @{LogName="System"; Id=41,1001,6008,1074; StartTime=$since} -ErrorAction SilentlyContinue)
        $bad = @($ev | Where-Object { $_.ProviderName -in @("Microsoft-Windows-Kernel-Power","Microsoft-Windows-WER-SystemErrorReporting","EventLog") -and $_.Id -in @(41,1001,6008) }).Count
        $ok = @($ev | Where-Object { $_.ProviderName -eq "User32" -and $_.Id -eq 1074 }).Count
        if ($bad -gt 0) { $why = "dirty" } elseif ($ok -gt 0) { $why = "clean" } else { $why = "unknown" }
    }
}
"$done|py $n|ch $c|X $x|S $s|pause $p|restart $why|$last"
