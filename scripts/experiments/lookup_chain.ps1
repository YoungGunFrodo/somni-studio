# 2026-12-13: resume the skills rounds when the card is free (no game, no Blender, no PAUSE.user), then the lookup
# comparison once the rounds have really finished ("all done" in their log). Both under the watchdog.
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/lookup-chain.log'
function Note($m) { "{0:HH:mm:ss} $m" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log }
function Wait-Free {
    $quiet = 0
    while ($quiet -lt 5) {
        $busy = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'DeadByDaylight|Fortnite|SlayTheSpire|blender|League of Legends|LeagueClient' }
        if ($busy -or (Test-Path "$Studio\data\PAUSE.user")) { $quiet = 0 } else { $quiet++ }
        Start-Sleep 60
    }
}
function Run-Watched($argList, $out, $wlog) {
    $job = Start-Process -FilePath $Py -ArgumentList $argList -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',$wlog,'-LimitGB','15.3' -WindowStyle Hidden
    $job.WaitForExit()
    return $job.ExitCode
}
for ($try = 2; $try -le 7; $try++) {
    Note "waiting for a free card (no game, no Blender, no PAUSE.user, 5 minutes)"
    Wait-Free
    Note "rounds resume (try $try)"
    $rc = Run-Watched @('-u','scripts\sim_days.py','--name','days2','--rounds','3','--method','wins','--skip-pad','--fwd-prompt','--model',"$Studio\data\models\gguf\Qwen3.5-9B-Q8_0.gguf") "<train-work>/simdays\chain-rounds5-$try.log" "<train-work>/simdays\chain-rounds5-$try-watchdog.log"
    $done = Select-String -Path "<train-work>/simdays\chain-rounds5-$try.log" -Pattern 'round 3: held back' -Quiet
    Note "rounds exit $rc; round 3 measured: $done"
    if ($done) { break }
    if (Select-String -Path "<train-work>/simdays\chain-rounds5-$try-watchdog.log" -Pattern 'driver|device' -Quiet) { Note "driver trouble: stopping"; exit 1 }
}
if (-not $done) { Note "round 3 not finished after 6 tries: stopping"; exit 1 }
Wait-Free
& $Py "$Studio\scripts\experiments\fix_file_descriptions.py" | Out-File -Append -Encoding utf8 $Log
Note "lookup comparison starts"
$rc = Run-Watched @('-u','scripts\experiments\compare_lookup.py') '<train-work>/lookup-compare.log' '<train-work>/lookup-watchdog.log'
Note "lookup comparison exit $rc"


