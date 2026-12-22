<#
.SYNOPSIS
  Zip a built Somni trainer for a GitHub release (setup.ps1 downloads somni-vulkan-trainer-win-x64.zip).
.EXAMPLE
  .\scripts\package_trainer.ps1 -Build <train-work>/fabric\build-w\bin\Release
#>
param([Parameter(Mandatory)][string]$Build, [string]$Out = "somni-vulkan-trainer-win-x64.zip")
$ErrorActionPreference = "Stop"
$want = @("llama-finetune-lora.exe", "llama-somni-logprob.exe")
foreach ($w in $want) { if (-not (Test-Path (Join-Path $Build $w))) { throw "$w is not in $Build" } }
$files = @($want | ForEach-Object { Join-Path $Build $_ }) + @(Get-ChildItem $Build -Filter *.dll | ForEach-Object FullName)
$stage = Join-Path $env:TEMP "somni-trainer-stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory $stage | Out-Null
Copy-Item $files $stage
Copy-Item (Join-Path $PSScriptRoot "..\tools\vulkan-trainer\README.md") $stage
if (Test-Path $Out) { Remove-Item $Out }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $Out
Remove-Item -Recurse -Force $stage
Write-Host "${Out}: $([math]::Round((Get-Item $Out).Length / 1MB, 1)) MB"
