<#
.SYNOPSIS
  Set up Somni Studio on this Windows PC: one command, run again any time to repair or update.
.DESCRIPTION
  1. Python: a .venv in this folder, from Python 3.10-3.12.
  2. The graphics card: which one, and how much memory it has (NVIDIA, AMD or Intel).
  3. Packages: Studio and its model, voice and listening parts; PyTorch for the processor (the model runs and
     trains on the graphics card through llama.cpp's Vulkan backend, the same on every make of card).
  4. llama.cpp: the release Somni is tested with, into tools/llama.cpp-bin (programs) and tools/llama.cpp-src
     (its model converter).
  5. Somni's trainer (llama.cpp's LoRA trainer with Somni's changes, tools/vulkan-trainer): downloaded ready-built.
     Without it Somni still chats and remembers; sleep then has no way to train on this machine.
  6. The model: the largest Qwen3.5 that this card can also train, from Hugging Face (several GB, once).
  7. Settings (studio.json) and Somni's home (data/home), if this is a new install.
  8. Voice and listening models (on the processor; skip with -NoVoice).
  9. ffmpeg (tools/ffmpeg), which Somni's senses read the camera and microphone with.
  Then: .\run.ps1
.EXAMPLE
  .\setup.ps1
  .\setup.ps1 -Model Qwen/Qwen3.5-4B
  .\setup.ps1 -NoVoice
#>
param(
  [string]$Model = "",          # a Hugging Face model id; default: chosen from the card's memory
  [switch]$NoVoice,
  [switch]$NoModel              # everything but the model download
)
# Programs (pip, python, llama.cpp) are judged by their exit codes: Windows PowerShell 5.1 turns their warnings on
# stderr into errors, which "Stop" would make fatal. PowerShell's own steps below say -ErrorAction Stop themselves.
$ErrorActionPreference = "Continue"
$PSDefaultParameterValues = @{ "Invoke-WebRequest:ErrorAction" = "Stop"; "Expand-Archive:ErrorAction" = "Stop";
  "Move-Item:ErrorAction" = "Stop"; "Copy-Item:ErrorAction" = "Stop"; "Remove-Item:ErrorAction" = "Stop";
  "Set-Content:ErrorAction" = "Stop"; "New-Item:ErrorAction" = "Stop" }
$ProgressPreference = "SilentlyContinue"      # Invoke-WebRequest is many times slower with its progress bar
$root = $PSScriptRoot
$tools = Join-Path $root "tools"

# The llama.cpp release Somni is tested with, and where Somni's trainer is published.
$LlamaBuild = "b12230"
$TrainerUrl = "https://github.com/YoungGunFrodo/somni-studio/releases/latest/download/somni-vulkan-trainer-win-x64.zip"
# ffmpeg for the senses: the widely used Windows builds published on GitHub by BtbN (FFmpeg-Builds).
$FfmpegUrl = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Note($text) { Write-Host "   $text" }
function Warn($text) { Write-Host "   $text" -ForegroundColor Yellow }

# A native program's error output must not stop the script (Windows PowerShell 5.1 turns redirected stderr into
# terminating errors under ErrorActionPreference Stop): run it with Continue, judge it by its exit code.
function Invoke-Quiet([scriptblock]$block) {
  $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  try { $out = & $block 2>&1; return @{ ok = ($LASTEXITCODE -eq 0); out = $out } }
  catch { return @{ ok = $false; out = @() } }
  finally { $ErrorActionPreference = $old }
}

function Get-Zip($url, $dest) {
  $zip = Join-Path $env:TEMP ("somni-" + [IO.Path]::GetFileName($url))
  Note "downloading $url"
  Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
  if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
  Expand-Archive -Path $zip -DestinationPath $dest -Force
  Remove-Item $zip -Force
}

# ---------------------------------------------------------------- 1. Python
Step "Python"
$venvPy = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
  $exe = $null; $pre = @()
  foreach ($v in @("3.12", "3.11", "3.10")) {
    if ((Invoke-Quiet { & py "-$v" -c "import sys" }).ok) { $exe = "py"; $pre = @("-$v"); break }
  }
  if (-not $exe) {
    $r = Invoke-Quiet { & python -c "import sys; print('%d.%d' % sys.version_info[:2])" }
    if ($r.ok -and ("$($r.out)".Trim() -in @("3.10", "3.11", "3.12"))) { $exe = "python" }
  }
  if (-not $exe) {
    throw "Python 3.10, 3.11 or 3.12 is needed: install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this again."
  }
  Note "making .venv with $exe $($pre -join ' ')"
  & $exe @pre -m venv (Join-Path $root ".venv")
  if ($LASTEXITCODE -ne 0) { throw "could not make the Python environment" }
}
Note (& $venvPy --version)

# ---------------------------------------------------------------- 2. the graphics card
Step "Graphics card"
$cards = @()
foreach ($c in Get-CimInstance Win32_VideoController) {
  if ($c.Name -match "Microsoft Basic|Remote Display|Virtual") { continue }
  $cards += [pscustomobject]@{ Name = $c.Name; GB = 0.0 }
}
# Real memory: nvidia-smi for NVIDIA; the driver's registry value for the others (Win32 caps AdapterRAM at 4 GB).
$smi = Invoke-Quiet { & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits }
if ($smi.ok) {
  foreach ($line in @($smi.out)) {
    $name, $mib = $line -split ",\s*"
    foreach ($c in $cards) { if ($c.Name -eq "$name".Trim()) { $c.GB = [math]::Round([double]$mib / 1024, 1) } }
  }
}
$class = "HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
foreach ($key in Get-ChildItem $class -ErrorAction SilentlyContinue) {
  $p = Get-ItemProperty $key.PSPath -ErrorAction SilentlyContinue
  if (-not $p -or -not $p.DriverDesc -or -not $p."HardwareInformation.qwMemorySize") { continue }
  foreach ($c in $cards) {
    if ($c.Name -eq $p.DriverDesc -and $c.GB -eq 0) {
      $c.GB = [math]::Round([double]$p."HardwareInformation.qwMemorySize" / 1GB, 1)
    }
  }
}
# The processor's own graphics share system memory; they are not the card to use (engine/llama.py INTEGRATED).
$integrated = "\(TM\) Graphics|Radeon Graphics|Vega \d+ Graphics|UHD|Iris|Intel\(R\) (HD )?Graphics"
$real = @($cards | Where-Object { $_.Name -notmatch $integrated })
$pool = if ($real.Count) { $real } else { $cards }
$card = $pool | Sort-Object GB -Descending | Select-Object -First 1
foreach ($c in $cards) { Note ("{0}: {1} GB{2}" -f $c.Name, $c.GB, $(if ($c -eq $card) { "  <- Somni uses this one" } else { "" })) }
if (-not $card) { Warn "no graphics card found: Somni needs one with at least 6 GB to run and sleep." }
$gb = if ($card) { $card.GB } else { 0 }

# ---------------------------------------------------------------- 3. packages
Step "Packages (a few minutes the first time)"
& $venvPy -m pip install --quiet --upgrade pip
# PyTorch for the processor: the model converter and tokenizers need it; the card is used through llama.cpp.
if (-not (Invoke-Quiet { & $venvPy -c "import torch" }).ok) {
  & $venvPy -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
  if ($LASTEXITCODE -ne 0) { throw "pip could not install PyTorch" }
}
$extras = if ($NoVoice) { "model" } else { "model,voice,listen" }
& $venvPy -m pip install --quiet -e "$root[$extras]" huggingface_hub gguf sentencepiece protobuf
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
& $venvPy (Join-Path $root "scripts\vendor.py")
if ($LASTEXITCODE -ne 0) { throw "could not fetch three.js for the 3D view" }

# ---------------------------------------------------------------- 4. llama.cpp
Step "llama.cpp ($LlamaBuild)"
$bin = Join-Path $tools "llama.cpp-bin"
$src = Join-Path $tools "llama.cpp-src"
$stamp = Join-Path $tools "llama.cpp.version"
if (-not (Test-Path (Join-Path $bin "llama-server.exe")) -or -not (Test-Path $stamp) -or (Get-Content $stamp) -ne $LlamaBuild) {
  Get-Zip "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaBuild/llama-$LlamaBuild-bin-win-vulkan-x64.zip" $bin
  # Only the model converter is needed from the source (Expand-Archive also fails on its deepest paths).
  $zip = Join-Path $env:TEMP "somni-llama.cpp-$LlamaBuild-src.zip"
  Note "downloading llama.cpp's model converter"
  Invoke-WebRequest -Uri "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LlamaBuild.zip" -OutFile $zip -UseBasicParsing
  if (Test-Path $src) { Remove-Item -Recurse -Force $src }
  & $venvPy -I -c @"
import sys, zipfile
from pathlib import Path
zip_path, dest = sys.argv[1], Path(sys.argv[2])
keep = ('convert_hf_to_gguf.py', 'convert_lora_to_gguf.py', 'conversion/', 'gguf-py/', 'LICENSE')
with zipfile.ZipFile(zip_path) as z:
    for item in z.infolist():
        rel = item.filename.split('/', 1)[1] if '/' in item.filename else ''
        if rel and not item.is_dir() and rel.startswith(keep):
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(item))
"@ $zip $src
  Remove-Item $zip -Force
  if (-not (Test-Path (Join-Path $src "convert_hf_to_gguf.py"))) { throw "could not unpack llama.cpp's converter" }
  Set-Content -Path $stamp -Value $LlamaBuild -Encoding ascii
} else { Note "already installed" }
& $venvPy -m pip install --quiet -e (Join-Path $src "gguf-py")
(Invoke-Quiet { & (Join-Path $bin "llama-server.exe") --list-devices }).out | ForEach-Object { "$_" } |
  Where-Object { $_ -match "^\s*\w+\d+:" } | ForEach-Object { Note $_.Trim() }

# ---------------------------------------------------------------- 5. Somni's trainer
Step "Somni's trainer"
$trainer = Join-Path $tools "vulkan-trainer\bin"
if (-not (Test-Path (Join-Path $trainer "llama-finetune-lora.exe"))) {
  try {
    Get-Zip $TrainerUrl $trainer
    if (-not (Test-Path (Join-Path $trainer "llama-finetune-lora.exe"))) {
      $inner = Get-ChildItem $trainer -Recurse -Filter "llama-finetune-lora.exe" | Select-Object -First 1
      if ($inner) { Get-ChildItem $inner.DirectoryName | Move-Item -Destination $trainer -Force }
    }
  } catch {
    Warn "could not download the trainer ($($_.Exception.Message))."
    Warn "Somni will chat and remember, but cannot learn in its sleep until it is there."
    Warn "To build it yourself: tools\vulkan-trainer\README.md"
  }
} else { Note "already installed" }

# ---------------------------------------------------------------- 6. the model
Step "Model"
if (-not $Model) {
  # The model must fit the card for training as well as chat (the 9B trains in about 13.6 GB, 2026-12-19).
  $Model = if ($gb -ge 15) { "Qwen/Qwen3.5-9B" } elseif ($gb -ge 10) { "Qwen/Qwen3.5-4B" } `
           elseif ($gb -ge 6) { "Qwen/Qwen3.5-2B" } else { "Qwen/Qwen3.5-0.8B" }
  Note "$Model (for $gb GB; choose another with -Model)"
}
if (-not $NoModel) {
  & $venvPy -c "from huggingface_hub import snapshot_download as d; print('   ' + d('$Model'))"
  if ($LASTEXITCODE -ne 0) { throw "could not download $Model" }
}

# ---------------------------------------------------------------- 7. settings and home
Step "Settings and Somni's home"
$settings = Join-Path $root "studio.json"
if (-not (Test-Path $settings)) {
  Copy-Item (Join-Path $root "studio.example.json") $settings
  Note "studio.json made from studio.example.json"
} else { Note "studio.json kept" }
$homeDir = Join-Path $root "data\home"
& $venvPy -c @"
import sys; sys.path[:0] = [r'$root', r'$root\framework']
from pathlib import Path
from somni_studio.somni.bootstrap import init_home
from somni_studio.somni.home import HomePaths
made = init_home(HomePaths(Path(r'$homeDir')), model='$Model')
print('   a new, empty Somni home for $Model' if made else '   the existing home is kept (its model: change it in the Model tab)')
"@
if ($LASTEXITCODE -ne 0) { throw "could not make Somni's home" }

# ---------------------------------------------------------------- 8. voice and listening
if (-not $NoVoice) {
  Step "Voice and listening models"
  & $venvPy (Join-Path $root "scripts\fetch_voice.py")
  & $venvPy (Join-Path $root "scripts\fetch_listen.py")
}

# ---------------------------------------------------------------- 9. ffmpeg (the senses)
Step "ffmpeg (the camera and microphone)"
$ffBin = Join-Path $tools "ffmpeg\bin"
if (Test-Path (Join-Path $ffBin "ffmpeg.exe")) { Note "already installed" }
elseif (Get-Command ffmpeg -ErrorAction SilentlyContinue) { Note "using the ffmpeg on PATH" }
else {
  try {
    $ffDir = Join-Path $tools "ffmpeg"
    Get-Zip $FfmpegUrl $ffDir
    $inner = Get-ChildItem $ffDir -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
    if (-not $inner) { throw "ffmpeg.exe was not in the download" }
    if ($inner.DirectoryName -ne $ffBin) {
      New-Item -ItemType Directory -Force $ffBin | Out-Null
      Get-ChildItem $inner.DirectoryName | Move-Item -Destination $ffBin -Force
    }
    Note "installed"
  } catch {
    Warn "could not download ffmpeg ($($_.Exception.Message))."
    Warn "Somni works without it, but cannot use a camera or microphone until it is there (run setup again)."
  }
}

Step "Done"
Note "Start Somni Studio with:  .\run.ps1"
Note "The first start turns the model into llama.cpp's format once (a few minutes)."
