# 2026-12-15: skills build on skills (a curriculum). Multi-step (skill set 3) failed from scratch because the untrained
# model does not look in files at all ("I don't have access to your savings data"): the find-the-note skill. So:
#  1. cb2: practise multi-step WITH the find-the-note adapter (the model as it is after skill 1); its 'before' test
#     with that adapter too; wins training from the original model on multi-step wins + find-the-note's wins
#     replayed (one skills adapter that holds both: the skill replay of real nights); the probe; DPO; the test.
#  2. find-the-note retained: its 12 held-back requests, 10 tries each, with the new adapter (it was 147/300 = 49%).
#  3. me2: the self-look rerun under the fixed self-tool descriptions, from scratch (its own baseline).
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/curriculum-chain.log'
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
Note "curriculum starts: multi-step on top of find-the-note"
Run-Watched @('-u','scripts\sim_days.py','--name','cb2','--rounds','1','--round-tries','8','--test-tries','25','--method','wins','--skip-pad','--fwd-prompt','--train-problems','scripts\lessons\skills\combine.json','--test-problems','scripts\lessons\skills\combine_test.json','--model',$Model,'--start-adapter',$Fn2,'--replay-tries',"$Studio\data\sim\practice\own-fn2-r1.partial.jsonl","$Studio\data\sim\practice\own-fn2-r1-retry.partial.jsonl",'--replay-problems','scripts\lessons\skills\find_notes.json') '<train-work>/simdays\cb2-1.log' 'cb2-*.log'
$r = Get-Content "$Studio\data\home\teach\simdays\results-cb2.json" -Raw | ConvertFrom-Json
$adapter = $r.rounds.'1'.adapter
Note "multi-step done; adapter $adapter; find-the-note retained?"
for ($try = 1; $try -le 4; $try++) {
    Run-Watched @('-u','scripts\own_practice.py','--name','cb2-keep-fn','--temps','0.7','0.7','0.7','0.7','0.7','0.7','0.7','0.7','0.7','0.7','--chunk','40','--rounds','8','--minutes','4','--home',"$Studio\data\sim\first-sleep-home",'--problems','scripts\lessons\skills\find_notes_test.json','--all-tries','--lora',$adapter) "<train-work>/simdays\cb2-keep-$try.log" 'cb2-*.log'
    $n = (Get-Content "$Studio\data\sim\practice\own-cb2-keep-fn.partial.jsonl" -ErrorAction SilentlyContinue | Measure-Object -Line).Lines
    if ($n -ge 120) { break }
}
Note "find-the-note check done; self-look rerun"
Run-Watched @('-u','scripts\sim_days.py','--name','me2','--rounds','1','--round-tries','8','--test-tries','25','--method','wins','--skip-pad','--fwd-prompt','--train-problems','scripts\lessons\skills\self_look.json','--test-problems','scripts\lessons\skills\self_look_test.json','--model',$Model) '<train-work>/simdays\me2-1.log' 'me2-*.log'
Note "all done"
