# 2026-12-22: the skills part of sleep 15, run on its own (it never started after the sleep: the skills_night
# UnboundLocalError, fixed in 19a8354; the first rerun was stopped by the watchdog at 15.4 GB with other programs
# holding 2.3 GB). Waits for a free card, runs, and if the watchdog stops it, waits and goes on from the trainer's
# last checkpoint (same --day keeps the same folder after midnight).
#
# Limit 15.6 GB (was 15.3): the trainer itself needs 13.1 GB and Windows + the user's apps hold ~2.3 GB tonight.
# The card has 16.0 GB; the one broken adapter (12-18) trained with the card full and spilling at 15.9 GB.
# 15.6 keeps ~0.4 GB clear of that. The start condition below keeps other programs at or under 2.5 GB.
param([string]$Day = '2026-12-22')
$Studio = 'C:/Users/you/somni-studio-sentient'
$Py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$Dir = '<train-work>/skills-s15'
$Log = "$Dir\chain.log"
$Limit = '15.6'
New-Item -ItemType Directory -Force $Dir | Out-Null
function Note($m) { "{0:HH:mm:ss} $m" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log }
function Card-GB { ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum).Maximum / 1GB }
function Hotspot {
    $t = & python "$Studio\scripts\experiments\gpu_temps.py" 2>$null
    if ("$t" -match 'hotspot (\d+)') { [int]$matches[1] } else { 0 }
}
function Wait-Free {
    $quiet = 0
    while ($quiet -lt 5) {
        $busy = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'DeadByDaylight|Fortnite|SlayTheSpire|blender|League of Legends|LeagueClient' }
        $ram = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        $card = Card-GB; $hot = Hotspot
        $ok = (-not $busy) -and (-not (Test-Path "$Studio\data\PAUSE.user")) -and ($ram -ge 6) -and ($card -le 2.5) -and ($hot -lt 80)
        if ($ok) { $quiet++ } else { $quiet = 0 }
        if (-not $ok -and ((Get-Date).Minute % 15 -eq 0)) { Note ("waiting: game={0} ram={1:N1} card={2:N2} hotspot={3}" -f [bool]$busy, $ram, $card, $hot) }
        Start-Sleep 60
    }
}
for ($try = 1; $try -le 12; $try++) {
    Note "waiting for a free card (try $try)"; Wait-Free
    try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8765/api/engine/unload' -TimeoutSec 60 | Out-Null } catch { Note "engine unload: $_" }
    Start-Sleep 10
    $out = "$Dir\run-$try.log"
    $env:PYTHONIOENCODING = 'utf-8'
    $job = Start-Process -FilePath $Py -ArgumentList @('-u','scripts\skills_night.py','--home','<somni-data>/home','--day',$Day) -WorkingDirectory $Studio -PassThru -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Note "started pid $($job.Id)"
    Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$Studio\scripts\experiments\gpu_watchdog.ps1",'-Pid1',$job.Id,'-Log',"$out.watchdog",'-LimitGB',$Limit -WindowStyle Hidden
    $job.WaitForExit()
    Note "pid $($job.Id) ended, exit $($job.ExitCode)"
    if (Select-String -Path "$out.watchdog","$out","$out.err" -Pattern 'display driver event|device lost|DeviceLost|DRIVER: ' -CaseSensitive -Quiet -ErrorAction SilentlyContinue) {
        Note "driver trouble: holding all GPU work"; New-Item -ItemType File -Force "$Studio\data\PAUSE.user" | Out-Null; exit 1 }
    if (Select-String -Path "$out.watchdog" -Pattern 'STOP:' -Quiet -ErrorAction SilentlyContinue) { Note "watchdog stopped it; cooling 10 min then going on"; Start-Sleep 600; continue }
    if (Select-String -Path "$out.err","$out" -Pattern 'Traceback' -Quiet -ErrorAction SilentlyContinue) { Note "a crash in the code: stopping for a look"; exit 1 }
    Note "finished"; exit 0
}
Note "gave up after 12 tries"
