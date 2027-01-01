param([string]$Screenshot,[string]$Snapshot)
$ErrorActionPreference='Stop'
$project=Split-Path $PSScriptRoot
$net="$env:windir\Microsoft.NET\Framework64\v4.0.30319"
$testExe=Join-Path $project 'tests\localization-tests.exe'
$python=Join-Path $project 'backend\runtime\python.exe'
$defaultsFile=Join-Path "$env:TEMP\opencode" ('hybrid-test-defaults-'+[guid]::NewGuid().ToString('N')+'.json')
Push-Location (Join-Path $project 'src')
try {
    & "$net\csc.exe" /nologo /codepage:65001 /platform:x64 /target:exe /main:LocalizationTests /resource:Main.xaml,view /resource:strata.ico,icon /resource:English.json,english "/out:$testExe" /r:System.Xaml.dll /r:System.Web.Extensions.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll "/r:$net\WPF\PresentationFramework.dll" "/r:$net\WPF\PresentationCore.dll" "/r:$net\WPF\WindowsBase.dll" Manager.cs Advanced.cs Setup.cs Localization.cs Monitor.cs Llama.cs ..\tests\LocalizationTests.cs
    if($LASTEXITCODE){throw 'Test build failed'}
    & $python -I -X utf8 -c "import json,runpy,pathlib; pathlib.Path(r'$defaultsFile').write_text(json.dumps(runpy.run_path('release.py')['DEFAULT_SETTINGS'],ensure_ascii=False),encoding='utf8')"
    if($LASTEXITCODE){throw 'Could not export packaged defaults'}
    # Windows PowerShell 5.1 drops empty arguments to native programs.
    $testArgs=@('-','-',$defaultsFile)
    if($Screenshot){$testArgs[0]=$Screenshot}
    if($Snapshot){$testArgs[1]=$Snapshot}
    & $testExe @testArgs
    if($LASTEXITCODE){throw 'Localization tests failed'}
} finally { Pop-Location; if(Test-Path $defaultsFile){Remove-Item -LiteralPath $defaultsFile} }
& $python -X utf8 -m unittest discover -s $PSScriptRoot -p 'test_*.py' -v
if($LASTEXITCODE){throw 'Python tests failed'}
