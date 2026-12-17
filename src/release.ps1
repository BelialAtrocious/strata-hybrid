$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$python='..\backend\runtime\python.exe'
if (-not (Test-Path $python)) { throw 'backend\runtime\python.exe not found' }
& $python -I -X utf8 release.py
