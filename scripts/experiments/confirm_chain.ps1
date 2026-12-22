# 2026-12-14 (the user's faster plan): when round 1 of days3 is measured, stop the rounds (2 and 3 are not run) and
# measure round 1's adapter against the plain model with 300 tries a side (scripts/experiments/confirm_gain.py).
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/confirm-chain.log'
$env:SOMNI_TOOL_LOOKUP = 'meaning'
function Note($m) { "{0:HH:mm:ss} $m" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log }
Note "waiting for round 1's held-back result"
while (-not (Select-String -Path <train-work>/simdays\days3-1.log -Pattern 'round 1: held back' -Quiet)) { Start-Sleep 20 }
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'meaning_rounds_chain.ps1' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
foreach ($pat in 'sim_days.py --name days3','own_practice.py','train_lora.py','llama-finetune','llama-server') {
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match [regex]::Escape($pat) -and $_.CommandLine -match 'days3|first-sleep-home|simdays|Qwen3.5-9B' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
Start-Sleep 5
$r = Get-Content "$Studio\data\home\teach\simdays\results-days3.json" -Raw | ConvertFrom-Json
$adapter = $r.rounds.'1'.adapter
Note "rounds stopped after round 1; adapter $adapter"
$quiet = 0
while ($quiet -lt 5) {
    $busy = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'DeadByDaylight|Fortnite|SlayTheSpire|blender|League of Legends|LeagueClient' }
    if ($busy -or (Test-Path "$Studio\data\PAUSE.user")) { $quiet = 0 } else { $quiet++ }
    Start-Sleep 60
}
Note "confirm starts"
$job = Start-Process -FilePath $Py -ArgumentList '-u','scripts\experiments\confirm_gain.py','--adapter',$adapter -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput <train-work>/confirm.log -RedirectStandardError <train-work>/confirm.err
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log','<train-work>/confirm-watchdog.log','-LimitGB','15.3' -WindowStyle Hidden
$job.WaitForExit()
Note "confirm exit $($job.ExitCode)"
