param([string]$Screenshot,[string]$Snapshot)
$ErrorActionPreference='Stop'
$project=Split-Path $PSScriptRoot
$net="$env:windir\Microsoft.NET\Framework64\v4.0.30319"
$testExe=Join-Path $project 'tests\localization-tests.exe'
Push-Location (Join-Path $project 'src')
try {
    & "$net\csc.exe" /nologo /codepage:65001 /platform:x64 /target:exe /main:LocalizationTests /resource:Main.xaml,view /resource:strata.ico,icon /resource:English.json,english "/out:$testExe" /r:System.Xaml.dll /r:System.Web.Extensions.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll "/r:$net\WPF\PresentationFramework.dll" "/r:$net\WPF\PresentationCore.dll" "/r:$net\WPF\WindowsBase.dll" Manager.cs Advanced.cs Setup.cs Localization.cs Monitor.cs Llama.cs ..\tests\LocalizationTests.cs
    if($LASTEXITCODE){throw 'Test build failed'}
    $testArgs=@('','')
    if($Screenshot){$testArgs[0]=$Screenshot}
    if($Snapshot){$testArgs[1]=$Snapshot}
    & $testExe @testArgs
    if($LASTEXITCODE){throw 'Localization tests failed'}
} finally { Pop-Location }
& (Join-Path $project 'backend\runtime\python.exe') -X utf8 -m unittest discover -s $PSScriptRoot -p 'test_*.py' -v
if($LASTEXITCODE){throw 'Python tests failed'}
