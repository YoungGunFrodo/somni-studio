# The proof's runs one after another on the GPU, each under gpu_watchdog.ps1 (2026-12-06).
#   proof_chain.ps1 -After <pid> -Steps "name|script.py|arg,arg;name2|script2.py|args"  (commas: Start-Process splits spaces)
# Waits for the running job (-After pid), then runs each step; any watchdog STOP (driver warning, memory) ends the
# chain: nothing is started again after a sign of trouble.
param([int]$After = 0, [string]$Steps = "")
$root = 'C:/Users/you/somni-studio-sentient'
$py = 'C:/Users/you/sleep-learning-ai\.venv-gpu\Scripts\python.exe'
$log = "$root\data\proof\chain.log"
function Note($t) { "{0:HH:mm:ss} {1}" -f (Get-Date), $t | Out-File -Append -Encoding utf8 $log }
if ($After) { while (Get-Process -Id $After -ErrorAction SilentlyContinue) { Start-Sleep 20 } }
foreach ($spec in ($Steps -split ';' | Where-Object { $_.Trim() })) {
    $name, $script, $rest = $spec.Split('|')
    if (Select-String -Path "$root\data\proof\*-watch.log" -Pattern 'STOP' -Quiet) { Note 'a watchdog stopped a job: chain ends'; exit }
    Note "start $name"
    $argv = @('-u', "scripts\experiments\$script") + @($rest -split ',' | Where-Object { $_ })
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$root\data\proof\$name.log" -RedirectStandardError "$root\data\proof\$name.err"
    Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        "$root\scripts\experiments\gpu_watchdog.ps1", '-Pid1', $p.Id, '-Log', "$root\data\proof\$name-watch.log",
        '-LimitGB', '13' -WindowStyle Hidden
    $p.WaitForExit()
    Note "end $name"
    Start-Sleep 15
}
Note 'chain done'
