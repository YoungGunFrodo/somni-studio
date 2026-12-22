# 2026-12-14: one skill, many problems ("find the note": scripts/lessons/skills/make_find_notes.py). One round of the
# night loop (8 tries per practice request, retries with the model's own note, wins + learning from failures), the
# 12 held-back requests measured with 25 tries each before and after (300 a side), live lookup (words). Then the old
# held-back set with the trained model, to check nothing else got worse.
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/skill-chain.log'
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
function Run-Watched($argList, $out) {
    $job = Start-Process -FilePath $Py -ArgumentList $argList -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"$out.watchdog",'-LimitGB','15.3' -WindowStyle Hidden
    $job.WaitForExit()
    if (Select-String -Path "$out.watchdog","$out","$out.err" -Pattern 'display driver event|device lost|DeviceLost|DRIVER: ' -CaseSensitive -Quiet) { Note "driver trouble: stopping all GPU work"; New-Item -ItemType File -Force "$Studio\data\PAUSE.user" | Out-Null; exit 1 }
    if (Select-String -Path "$Studio\data\home\teach\simdays\fn2-*.log" -Pattern 'DRIVER: ' -CaseSensitive -Quiet) { Note "driver trouble (practice log): stopping all GPU work"; New-Item -ItemType File -Force "$Studio\data\PAUSE.user" | Out-Null; exit 1 }
    if (Select-String -Path "$out.err","$out" -Pattern 'Traceback' -Quiet) { Note "a crash in the code: stopping"; exit 1 }
}
for ($try = 2; $try -le 2; $try++) {
    Note "waiting for a free card"; Wait-Free; Note "skill round starts (try $try)"
    $out = "<train-work>/simdays\fn2-$try.log"
    Run-Watched @('-u','scripts\sim_days.py','--name','fn2','--rounds','1','--round-tries','8','--test-tries','25','--method','wins','--skip-pad','--fwd-prompt','--train-problems','scripts\lessons\skills\find_notes.json','--test-problems','scripts\lessons\skills\find_notes_test.json','--model',"$Studio\data\models\gguf\Qwen3.5-9B-Q8_0.gguf") $out
    if (Select-String -Path $out -Pattern 'round 1: held back' -Quiet) { break }
}
$r = Get-Content "$Studio\data\home\teach\simdays\results-fn2.json" -Raw | ConvertFrom-Json
$adapter = $r.rounds.'1'.adapter
Note "skill round done; adapter $adapter; regression check on the old held-back set"
# the old held-back set, plain and trained, both with the new prompt (the 75/100 before was the old prompt)
foreach ($pair in @(@('fn2-oldbase', ''), @('fn2-regress', $adapter))) {
    for ($try = 1; $try -le 8; $try++) {
        Wait-Free
        $out = "<train-work>/simdays\$($pair[0])-$try.log"
        $args2 = @('-u','scripts\own_practice.py','--name',$pair[0],'--temps','0.7','0.7','0.7','0.7','0.7','--chunk','40','--rounds','8','--minutes','4','--home',"$Studio\data\sim\first-sleep-home",'--problems','scripts\lessons\focus\tools_first_test.json','--all-tries')
        if ($pair[1]) { $args2 += @('--lora', $pair[1]) }
        Run-Watched $args2 $out
        $n = (Get-Content "$Studio\data\sim\practice\own-$($pair[0]).partial.jsonl" -ErrorAction SilentlyContinue | Measure-Object -Line).Lines
        if ($n -ge 100) { break }
    }
}
Note "all done"
