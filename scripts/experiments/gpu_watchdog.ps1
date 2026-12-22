# Stops a GPU job at the first sign of trouble (2026-12-06: training froze this PC twice on the old driver).
#   powershell -File gpu_watchdog.ps1 -Pid1 <job pid> -Log <file> [-LimitGB 12]
# Every 10 s: the card's dedicated memory in use, and the System log for display-driver warnings or errors
# (4101 = the driver stopped responding and recovered; amdkmdag / dxgkrnl / Display errors). On either, the job
# and its children are killed before the driver gets worse, and the reason is written to the log.
# 2026-12-10: also the hotspot (gpu_temps.py, the driver's own sensors): at -HotC the job is paused (data\PAUSE: a
# training step finishes and saves), and at -CoolC it goes on (the user: let it cool down, then keep working safely).
param([int]$Pid1, [string]$Log, [double]$LimitGB = 12.0, [int]$HotC = 97, [int]$CoolC = 80)
$Temps = Join-Path $PSScriptRoot 'gpu_temps.py'
$Pause = Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'data\PAUSE'
$PausedByMe = $false
$start = Get-Date
"{0:HH:mm:ss} watching pid {1}, limit {2} GB" -f (Get-Date), $Pid1, $LimitGB | Out-File -Append -Encoding utf8 $Log
while ($true) {
    if (-not (Get-Process -Id $Pid1 -ErrorAction SilentlyContinue)) {
        "{0:HH:mm:ss} job ended" -f (Get-Date) | Out-File -Append -Encoding utf8 $Log
        if ($PausedByMe) { Remove-Item -Force $Pause -ErrorAction SilentlyContinue }
        break
    }
    $gb = 0
    try {
        $gb = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples |
            Measure-Object CookedValue -Maximum).Maximum / 1GB
    } catch {}
    $bad = Get-WinEvent -FilterHashtable @{LogName = 'System'; StartTime = $start} -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -eq 4101 -or (($_.ProviderName -match 'amdkmdag|dxgkrnl|Display') -and $_.Level -le 3) }
    $why = ""
    if ($bad) { $why = "display driver event {0} ({1})" -f $bad[0].Id, $bad[0].ProviderName }
    elseif ($gb -gt $LimitGB) { $why = "card memory {0:N1} GB over {1} GB" -f $gb, $LimitGB }
    $hot = -1
    try { $line = & python $Temps 2>$null; if ($line -match 'hotspot (\d+)') { $hot = [int]$Matches[1] } } catch {}
    if ($hot -ge $HotC -and -not $PausedByMe) {
        New-Item -ItemType File -Force $Pause | Out-Null; $PausedByMe = $true
        "{0:HH:mm:ss} PAUSE: hotspot {1} C" -f (Get-Date), $hot | Out-File -Append -Encoding utf8 $Log
    } elseif ($PausedByMe -and $hot -ge 0 -and $hot -le $CoolC) {
        Remove-Item -Force $Pause -ErrorAction SilentlyContinue; $PausedByMe = $false
        "{0:HH:mm:ss} RESUME: hotspot {1} C" -f (Get-Date), $hot | Out-File -Append -Encoding utf8 $Log
    }
    "{0:HH:mm:ss} {1:N2} GB, hotspot {2} C" -f (Get-Date), $gb, $hot | Out-File -Append -Encoding utf8 $Log
    if ($why) {
        "{0:HH:mm:ss} STOP: {1}" -f (Get-Date), $why | Out-File -Append -Encoding utf8 $Log
        taskkill /F /T /PID $Pid1 | Out-Null
        if ($PausedByMe) { Remove-Item -Force $Pause -ErrorAction SilentlyContinue }
        break
    }
    Start-Sleep 10
}
