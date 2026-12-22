# 2026-12-14: the skills rounds on top of meaning lookup (simulation only: SOMNI_TOOL_LOOKUP is set for this process
# tree; live Somni stays on words). Baseline = plain model with meaning lookup (measured again as days3's d0).
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/meaning-chain.log'
$env:SOMNI_TOOL_LOOKUP = 'meaning'
function Note($m) { "{0:HH:mm:ss} $m" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log }
function Wait-Free {
    $quiet = 0
    while ($quiet -lt 5) {
        $busy = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'DeadByDaylight|Fortnite|SlayTheSpire|blender|League of Legends|LeagueClient' }
        if ($busy -or (Test-Path "$Studio\data\PAUSE.user")) { $quiet = 0 } else { $quiet++ }
        Start-Sleep 60
    }
}
for ($try = 1; $try -le 8; $try++) {
    Note "waiting for a free card"
    Wait-Free
    Note "rounds start (try $try)"
    $out = "<train-work>/simdays\days3-$try.log"
    $job = Start-Process -FilePath $Py -ArgumentList '-u','scripts\sim_days.py','--name','days3','--rounds','3','--method','wins','--skip-pad','--fwd-prompt','--model',"$Studio\data\models\gguf\Qwen3.5-9B-Q8_0.gguf" -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"<train-work>/simdays\days3-$try-watchdog.log",'-LimitGB','15.3' -WindowStyle Hidden
    $job.WaitForExit()
    $done = Select-String -Path $out -Pattern 'round 3: held back' -Quiet
    Note "rounds exit $($job.ExitCode); round 3 measured: $done"
    if ($done) { break }
    if (Select-String -Path "<train-work>/simdays\days3-$try-watchdog.log" -Pattern 'driver|device' -Quiet) { Note "driver trouble: stopping"; exit 1 }
    if (Select-String -Path "$out.err","$out" -Pattern 'Traceback' -Quiet) { Note "a crash in the code: stopping for a look"; exit 1 }
}
