# Free the GPU for games or renders. Training stops at its next checkpoint (about 2 minutes); a
# search cell runs to its end first (up to about 30 minutes). resume092.ps1 continues the run.
$f = "D:\gpu083\pause092.txt"
Set-Content -Path $f -Value ("pause requested " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
"pause file written: $f"
