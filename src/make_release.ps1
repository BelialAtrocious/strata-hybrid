param(
    [string]$ISCC="$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    [string]$Chinese="$env:TEMP\opencode\ChineseSimplified.isl"
)
$ErrorActionPreference='Stop'
$project=Split-Path $PSScriptRoot
$python=Join-Path $project 'backend\runtime\python.exe'
$version=(& $python -I -X utf8 -c "import runpy; print(runpy.run_path(r'$PSScriptRoot\release.py')['VERSION'])").Trim()
if($LASTEXITCODE -or !$version){throw 'Could not read release version'}
& (Join-Path $PSScriptRoot 'build.ps1')
if($LASTEXITCODE){throw 'Manager build failed'}
& (Join-Path $project 'tests\run.ps1')
if($LASTEXITCODE){throw 'Tests failed'}
& $python -I -X utf8 (Join-Path $PSScriptRoot 'release.py')
if($LASTEXITCODE){throw 'Portable release failed'}
$dist=Join-Path $project 'dist'
$stage=Join-Path "$env:TEMP\opencode" ('hybrid-'+$version+'-stage-'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item $stage -ItemType Directory | Out-Null
& tar -xf (Join-Path $dist "strata-hybrid-$version.zip") -C $stage
if($LASTEXITCODE){throw 'Release extraction failed'}
$language=Join-Path (Split-Path $stage) 'ChineseSimplified.isl'
if([IO.Path]::GetFullPath($Chinese) -ne [IO.Path]::GetFullPath($language)){Copy-Item $Chinese $language -Force}
& $ISCC '/Qp' "/O$dist" (Join-Path $stage 'src\installer.iss')
if($LASTEXITCODE){throw 'Installer build failed'}
$lines=foreach($name in @("strata-hybrid-$version.zip","strata-hybrid-$version-Setup-x64.exe","strata-glimmer-$version.zip")){
    (Get-FileHash (Join-Path $dist $name)).Hash.ToLowerInvariant()+'  '+$name
}
[IO.File]::WriteAllText((Join-Path $dist "SHA256SUMS-$version.txt"),($lines -join "`n")+"`n",(New-Object Text.UTF8Encoding($false)))
Write-Output "Clean stage for smoke tests: $stage"
