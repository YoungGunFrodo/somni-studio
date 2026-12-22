# 2026-12-15: multi-step again, with the matched and graded set (combine2.json): every practice request has a
# held-back twin, three levels. Same setup as cb2 (on top of find-the-note, its wins replayed). The coverage gate
# (sim_days.MIN_COVERAGE) stops it before training if its wins are too few and narrow.
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/cb3-chain.log'
$Model = "$Studio\data\models\gguf\Qwen3.5-9B-Q8_0.gguf"
$Fn2 = '<train-work>/simdays\fn2\r1\dpo\lora.gguf'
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
function Run-Watched($argList, $out, $glob) {
    Wait-Free
    $job = Start-Process -FilePath $Py -ArgumentList $argList -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"$out.watchdog",'-LimitGB','15.3' -WindowStyle Hidden
    $job.WaitForExit()
    if (Select-String -Path "$out.watchdog","$out","$out.err","$Studio\data\home\teach\simdays\$glob" -Pattern 'display driver event|device lost|DeviceLost|DRIVER: ' -CaseSensitive -Quiet) { Note "driver trouble: stopping all GPU work"; New-Item -ItemType File -Force "$Studio\data\PAUSE.user" | Out-Null; exit 1 }
    if (Select-String -Path "$out.err","$out" -Pattern 'Traceback' -Quiet) { Note "a crash in the code: stopping ($out)"; exit 1 }
}
# Wait for the curriculum chain (me2) to finish
while (-not (Select-String -Path '<train-work>/curriculum-chain.log' -Pattern 'all done|stopping' -Quiet)) { Start-Sleep 120 }
if (Select-String -Path '<train-work>/curriculum-chain.log' -Pattern 'stopping' -Quiet) { Note "curriculum chain stopped: not starting"; exit 1 }
Note "cb3 starts: matched, graded multi-step on top of find-the-note"
Run-Watched @('-u','scripts\sim_days.py','--name','cb3','--rounds','1','--round-tries','8','--test-tries','25','--method','wins','--skip-pad','--fwd-prompt','--train-problems','scripts\lessons\skills\combine2.json','--test-problems','scripts\lessons\skills\combine2_test.json','--model',$Model,'--start-adapter',$Fn2,'--replay-tries',"$Studio\data\sim\practice\own-fn2-r1.partial.jsonl","$Studio\data\sim\practice\own-fn2-r1-retry.partial.jsonl",'--replay-problems','scripts\lessons\skills\find_notes.json') '<train-work>/simdays\cb3-1.log' 'cb3-*.log'
Note "cb3 done"
