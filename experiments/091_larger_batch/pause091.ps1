# Pause EXP-091 for travel (spec section 4). Creates the stop file: the chain stops before its
# next stage, and each training seed stops right after its next checkpoint (up to 250 updates,
# about 40 minutes at batch 444). A search stage runs to its end; hibernate instead if it is
# searching. Run status091.ps1 until "py 0|ch 0" before shutting down. resume091.ps1 continues.
$f = "C:\Users\mlgbr\pause091.txt"
Set-Content -Path $f -Value ("pause requested " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
"pause file written: $f"
