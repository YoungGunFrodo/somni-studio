# Long practice/teacher training as its own process (not a Claude Code background shell, which its low-memory
# safeguard may stop mid-run, as it did k2 on 2026-11-28). Writes <log> (UTF-8) and <log>.done with the exit code.
#   powershell -File scripts/train_detached.ps1 -Log data/sim/practice/train-k2.log train --turns teach-k2 ...
param([Parameter(Mandatory)][string]$Log, [Parameter(ValueFromRemainingArguments)][string[]]$Rest)
$studio = Split-Path -Parent $PSScriptRoot
$py = (Resolve-Path (Join-Path $studio "..\sleep-learning-ai\.venv-gpu\Scripts\python.exe")).Path
Remove-Item "$Log.done" -ErrorAction SilentlyContinue
$line = "set PYTHONIOENCODING=utf-8&& `"$py`" -u scripts\practice.py $($Rest -join ' ') > `"$Log`" 2>&1 & call echo %errorlevel% > `"$Log.done`""
Start-Process -FilePath cmd.exe -ArgumentList "/c", $line -WorkingDirectory $studio -WindowStyle Hidden
