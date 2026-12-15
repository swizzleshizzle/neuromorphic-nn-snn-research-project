# One status line for the VPS watcher: verdict present | python processes | chain processes |
# training records | search records | Gate H and R records | last boot | last chain log line.
$o = "C:\Users\mlgbr\Desktop\Projects\neuromorphic-nn-snn-research-project\experiments\089_three_move_targets\outputs"
$v = Test-Path "C:\Users\mlgbr\verdict089.txt"
$t = @(Get-ChildItem $o -Filter "exp089_D3_u40000_s*.json" -ErrorAction SilentlyContinue).Count
$s = @(Get-ChildItem $o -Filter "exp089_J4V-*.json" -ErrorAction SilentlyContinue).Count
$h = @(Get-ChildItem $o -Filter "exp089_[HR]_*.json" -ErrorAction SilentlyContinue).Count + @(Get-ChildItem $o -Filter "exp089_Hb_*.json" -ErrorAction SilentlyContinue).Count
$n = @(Get-Process | Where-Object { $_.ProcessName -match "^python" }).Count
$c = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "chain089" -and $_.Name -match "powershell" }).Count
$b = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString("yyyy-MM-dd HH:mm:ss")
$last = ""
if (Test-Path "C:\Users\mlgbr\chain089.log") { $last = (Get-Content "C:\Users\mlgbr\chain089.log" -Tail 1) }
"$v|py $n|ch $c|T $t|S $s|H $h|boot $b|$last"
