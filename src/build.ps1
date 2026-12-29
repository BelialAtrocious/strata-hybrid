$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$net="$env:windir\Microsoft.NET\Framework64\v4.0.30319"
Copy-Item launch.py ..\backend\launch.py -Force
Copy-Item lora_support.py ..\backend\lora_support.py -Force
Copy-Item llama_support.py ..\backend\llama_support.py -Force
Copy-Item glimmer_support.py ..\backend\glimmer_support.py -Force
& "$net\csc.exe" /nologo /codepage:65001 /platform:x64 /target:winexe /optimize+ /win32icon:strata.ico /resource:Main.xaml,view /resource:strata.ico,icon /resource:English.json,english /out:..\strata-hybrid.exe /r:System.Xaml.dll /r:System.Web.Extensions.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll "/r:$net\WPF\PresentationFramework.dll" "/r:$net\WPF\PresentationCore.dll" "/r:$net\WPF\WindowsBase.dll" Manager.cs Advanced.cs Setup.cs Localization.cs Monitor.cs Llama.cs
if ($LASTEXITCODE) {throw 'Build failed'}
