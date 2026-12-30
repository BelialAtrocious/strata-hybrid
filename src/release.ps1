param([string]$GlimmerRuntime='', [string]$Manager='')
$ErrorActionPreference='Stop'
if($GlimmerRuntime){$GlimmerRuntime=(Resolve-Path -LiteralPath $GlimmerRuntime).Path}
if($Manager){$Manager=(Resolve-Path -LiteralPath $Manager).Path}
Set-Location $PSScriptRoot
$python='..\backend\runtime\python.exe'
if (-not (Test-Path $python)) { throw 'backend\runtime\python.exe not found' }
$options=@('-I','-X','utf8','release.py')
if($GlimmerRuntime){$options+=@('--glimmer-runtime',$GlimmerRuntime)}
if($Manager){$options+=@('--manager',$Manager)}
& $python @options
if($LASTEXITCODE){throw 'Portable release assembly failed'}
