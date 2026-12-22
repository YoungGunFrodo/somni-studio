# 2026-12-12: the steps before the skills rounds (practise, retry failures, wins, then failure/success pairs), in order, each a gate: stops at the first failure.
# Waits until no game has run for 5 minutes and RAM has room. Every GPU step runs under the watchdog.
$ErrorActionPreference = 'Stop'
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Log = '<train-work>/simdays\wins-chain.log'
$Games = 'DeadByDaylight|Fortnite|SlayTheSpire|FortniteClient'
function Say($m) { "{0:HH:mm:ss} $m" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log }
function FreeGB { (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB }

function Wait-Quiet {
    $quiet = 0
    while ($quiet -lt 10) {          # 10 checks 30 s apart: 5 minutes with no game and RAM to spare
        $game = Get-Process | Where-Object { $_.ProcessName -match $Games }
        if ($game -or (Test-Path "$Studio\data\PAUSE.user") -or (FreeGB) -lt 10) { $quiet = 0 } else { $quiet++ }
        Start-Sleep 30
    }
}

function Run-Gpu($name, $argList) {
    Say "start $name"
    $env:PYTHONPATH = 'scripts;framework;.'
    $job = Start-Process -FilePath $Py -ArgumentList $argList -WorkingDirectory $Studio -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "<train-work>/simdays\chain-$name.log" -RedirectStandardError "<train-work>/simdays\chain-$name.err"
    $null = $job.Handle           # keeps the exit code readable
    Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"<train-work>/simdays\chain-$name-watchdog.log",'-LimitGB','14.5' -WindowStyle Hidden
    $job.WaitForExit()
    Say "end ${name}: exit $($job.ExitCode)"
    if ($job.ExitCode -ne 0) { Say "STOPPED at $name"; exit 1 }
}

Say "waiting for no game (5 minutes) and 10 GB free RAM"
Wait-Quiet
Remove-Item "$Studio\data\PAUSE" -ErrorAction SilentlyContinue

# 1. Rebuild the trainer with SOMNI_ACCUM (CPU, low priority).
Say "start rebuild"
$b = Start-Process -FilePath 'C:\Program Files\CMake\bin\cmake.exe' -ArgumentList '--build','build-w','--config','Release','--target','llama-finetune-lora','llama-somni-logprob' -WorkingDirectory <train-work>/fabric -PassThru -WindowStyle Hidden -RedirectStandardOutput <train-work>/simdays\chain-build.log -RedirectStandardError <train-work>/simdays\chain-build.err
$null = $b.Handle
try { $b.PriorityClass = 'BelowNormal' } catch {}
$b.WaitForExit()
Say "end rebuild: exit $($b.ExitCode)"
if ($b.ExitCode -ne 0) { Say "STOPPED at rebuild"; exit 1 }

# 2. The probe must flag round 1's collapsed adapter before anything trusts it.
$broken = '<train-work>/simdays\days2\r1\train-reward-collapsed\lora.gguf'
if (-not (Test-Path $broken)) {
    Move-Item '<train-work>/simdays\days2\r1\train' '<train-work>/simdays\days2\r1\train-reward-collapsed'
}
if (-not (Test-Path '<train-work>/simdays\probe-validated.json')) { Run-Gpu 'probe-validate' @('-u','scripts\vulkan\probe_actions.py','--lora',$broken,'--validate-out','<train-work>/simdays\probe-validated.json') }

# 3. The speed-ups stay exact with several tries per step (4B, 6 examples, 3 per step).
if (-not (Test-Path '<train-work>/simdays\speed-accum-passed.txt')) {
    Remove-Item -Recurse -Force <train-work>/checks -ErrorAction SilentlyContinue
    Run-Gpu 'speed-accum' @('-u','scripts\vulkan\check_speed.py','--data','<train-work>/simdays/days2/r1/reward.jsonl','--ub','256','--accum','3')
    Set-Content '<train-work>/simdays\speed-accum-passed.txt' (Get-Date)
}

# 3b. (2026-12-13) One piece per example does not fit the 9B at 3,072 (check_exact.py asked 33 GB): training stays
#     in pieces (Transformer-XL-style), with answers weighted per token across pieces (reward_dataset --piece-ub).

# 4. Learning from failures moves the preference the right way (4B, 5 real pairs from round 1's tries): the
#    margin must rise and the winning answers must not become less likely (dpo_train.py's own gates).
Remove-Item -Recurse -Force <train-work>/dpo-check\run -ErrorAction SilentlyContinue
Run-Gpu 'dpo-check' @('-u','scripts\dpo_train.py','--pairs','<train-work>/dpo-check/pairs.jsonl','--model',"$Studio\data\models\gguf\Qwen3.5-4B-Q8_0.gguf",'--out','<train-work>/dpo-check/run')

# 5. Round 1 again, wins only, from the saved practice tries; then rounds 2-3.
& $Py -c "import json; p=r'$Studio\data\home\teach\simdays\results-days2.json'; r=json.load(open(p)); rd=r['rounds']['1']; [rd.pop(k,None) for k in ('adapter','examples','skipped_too_long','probe','measured','test','recipe','retry','pairs','stage2','dpo')]; r['rounds']={'1':rd}; json.dump(r,open(p,'w'),indent=1)"
Run-Gpu 'rounds' @('-u','scripts\sim_days.py','--name','days2','--rounds','3','--method','wins','--skip-pad','--fwd-prompt','--model',"$Studio\data\models\gguf\Qwen3.5-9B-Q8_0.gguf")
Say "all done"
