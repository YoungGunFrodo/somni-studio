# 2026-12-14: skill set 2, "find out about yourself" (scripts/lessons/skills/make_self_look.py), the same test as the
# find-the-note set: one round of the night loop (8 tries per practice request, retries with the model's own note,
# wins + learning from failures), the 12 held-back requests with 25 tries each before and after (300 a side), live
# lookup (words). Starts once the find-the-note chain has written "all done" (or stopped: then it does not start).
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/self-chain.log'
Remove-Item Env:SOMNI_TOOL_LOOKUP -ErrorAction SilentlyContinue
function Note($m) { "{0:HH:mm:ss} $m" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log }
function Wait-Free {
    $quiet = 0
    while ($quiet -lt 5) {
        $busy = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'DeadByDaylight|Fortnite|SlayTheSpire|blender|League of Legends|LeagueClient' }
        if ($busy -or (Test-Path "$Studio\data\PAUSE.user")) { $quiet = 0 } else { $quiet++ }
        Start-Sleep 60
    }
}
Note "waiting for the find-the-note chain to finish"
while ($true) {
    # only the lines of the current run (after its last start): an earlier, fixed false alarm is also in the log
    $lines = Get-Content '<train-work>/skill-chain.log'
    $start = ($lines | Select-String -Pattern 'skill round starts' | Select-Object -Last 1).LineNumber
    $now = $lines[($start - 1)..($lines.Count - 1)]
    if ($now -match 'all done') { break }
    if ($now -match 'driver trouble|a crash in the code') { Note "the find-the-note chain stopped: not starting"; exit 1 }
    Start-Sleep 120
}
Note "waiting for a free card"; Wait-Free; Note "self-look round starts"
$out = '<train-work>/simdays\me1-1.log'
$job = Start-Process -FilePath $Py -ArgumentList @('-u','scripts\sim_days.py','--name','me1','--rounds','1','--round-tries','8','--test-tries','25','--method','wins','--skip-pad','--fwd-prompt','--train-problems','scripts\lessons\skills\self_look.json','--test-problems','scripts\lessons\skills\self_look_test.json','--model',"$Studio\data\models\gguf\Qwen3.5-9B-Q8_0.gguf") -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"$out.watchdog",'-LimitGB','15.3' -WindowStyle Hidden
$job.WaitForExit()
if (Select-String -Path "$out.watchdog","$out","$out.err","$Studio\data\home\teach\simdays\me1-*.log" -Pattern 'display driver event|device lost|DeviceLost|DRIVER: ' -CaseSensitive -Quiet) { Note "driver trouble: stopping all GPU work"; New-Item -ItemType File -Force "$Studio\data\PAUSE.user" | Out-Null; exit 1 }
if (Select-String -Path "$out.err","$out" -Pattern 'Traceback' -Quiet) { Note "a crash in the code: stopping"; exit 1 }
Note "all done (exit $($job.ExitCode))"
