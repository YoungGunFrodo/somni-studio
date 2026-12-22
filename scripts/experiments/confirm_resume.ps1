# Resume confirm_gain.py (it keeps its tries) whenever the card is free; up to 8 tries; stops on driver trouble.
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/confirm-chain.log'
$env:SOMNI_TOOL_LOOKUP = 'meaning'
$adapter = '<train-work>/simdays\days3\r1\dpo\lora.gguf'
function Note($m) { "{0:HH:mm:ss} $m" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log }
for ($try = 2; $try -le 9; $try++) {
    Note "waiting for a free card"
    $quiet = 0
    while ($quiet -lt 5) {
        $busy = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'DeadByDaylight|Fortnite|SlayTheSpire|blender|League of Legends|LeagueClient' }
        if ($busy -or (Test-Path "$Studio\data\PAUSE.user")) { $quiet = 0 } else { $quiet++ }
        Start-Sleep 60
    }
    Note "confirm resumes (try $try)"
    $job = Start-Process -FilePath $Py -ArgumentList '-u','scripts\experiments\confirm_gain.py','--adapter',$adapter -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput "<train-work>/confirm-$try.log" -RedirectStandardError "<train-work>/confirm-$try.err"
    Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"<train-work>/confirm-$try-watchdog.log",'-LimitGB','15.3' -WindowStyle Hidden
    $job.WaitForExit()
    $done = Select-String -Path "<train-work>/confirm-$try.log" -Pattern 'verdict' -Quiet
    Note "confirm exit $($job.ExitCode); verdict: $done"
    if ($done) { break }
    if (Select-String -Path "<train-work>/confirm-$try-watchdog.log" -Pattern 'driver|device' -Quiet) { Note "driver trouble: stopping"; exit 1 }
    if (Select-String -Path "<train-work>/confirm-$try.err","<train-work>/confirm-$try.log" -Pattern 'Traceback' -Quiet) { Note "a crash in the code: stopping"; exit 1 }
}
