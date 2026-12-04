# Starts scripts/overnight.py (or, with "2", scripts/overnight2.py) as its own process (not a Claude Code background
# shell, whose low-memory safeguard may stop a long run). Output: data/home/teach/overnight[2]/overnight.log, .done
# with the exit code; results.json and summary.txt in the same folder.
param([string]$which = "")
$studio = Split-Path -Parent $PSScriptRoot
$py = (Resolve-Path (Join-Path $studio "..\sleep-learning-ai\.venv-gpu\Scripts\python.exe")).Path
$dir = Join-Path $studio "data\home\teach\overnight$which"
New-Item -ItemType Directory -Force $dir | Out-Null
$log = Join-Path $dir "overnight.log"
Remove-Item "$log.done" -ErrorAction SilentlyContinue
$line = "set PYTHONIOENCODING=utf-8&& `"$py`" -u scripts\overnight$which.py > `"$log`" 2>&1 & call echo %errorlevel% > `"$log.done`""
Start-Process -FilePath cmd.exe -ArgumentList "/c", $line -WorkingDirectory $studio -WindowStyle Hidden
