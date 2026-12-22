# 2026-12-15: skill set 2 rerun with the fixed self-tool descriptions (fix_self_descriptions.py); was skill set 3, "put facts together (several steps)" (scripts/lessons/skills/make_combine.py), the same test as the
# find-the-note set: one round of the night loop (8 tries per practice request, retries with the model's own note,
# wins + learning from failures), the 12 held-back requests with 25 tries each before and after (300 a side), live
# lookup (words). Starts once the find-the-note chain has written "all done" (or stopped: then it does not start).
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/self2-chain.log'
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
Note "waiting for the combine chain to finish"
while (-not (Select-String -Path '<train-work>/combine-chain.log' -Pattern 'all done' -SimpleMatch -Quiet)) {
    if (Select-String -Path '<train-work>/combine-chain.log' -Pattern 'driver trouble|a crash in the code' -Quiet) { Note "the combine chain stopped: not starting"; exit 1 }
    Start-Sleep 120
}
Note "waiting for a free card"; Wait-Free; Note "self-look rerun starts"
$out = '<train-work>/simdays\me2-1.log'
$job = Start-Process -FilePath $Py -ArgumentList @('-u','scripts\sim_days.py','--name','me2','--rounds','1','--round-tries','8','--test-tries','25','--method','wins','--skip-pad','--fwd-prompt','--train-problems','scripts\lessons\skills\self_look.json','--test-problems','scripts\lessons\skills\self_look_test.json','--model',"$Studio\data\models\gguf\Qwen3.5-9B-Q8_0.gguf") -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"$out.watchdog",'-LimitGB','15.3' -WindowStyle Hidden
$job.WaitForExit()
if (Select-String -Path "$out.watchdog","$out","$out.err","$Studio\data\home\teach\simdays\me2-*.log" -Pattern 'display driver event|device lost|DeviceLost|DRIVER: ' -CaseSensitive -Quiet) { Note "driver trouble: stopping all GPU work"; New-Item -ItemType File -Force "$Studio\data\PAUSE.user" | Out-Null; exit 1 }
if (Select-String -Path "$out.err","$out" -Pattern 'Traceback' -Quiet) { Note "a crash in the code: stopping"; exit 1 }
Note "all done (exit $($job.ExitCode))"
