; Compile only from a clean, expanded release ZIP.
#define Version "1.6.0-preview.4"
#define Exe "strata-hybrid.exe"
[Setup]
AppId=BelialAtrocious.strata-hybrid.preview
AppName=Strata Hybrid Preview
AppVersion={#Version}
AppPublisher=BelialAtrocious
AppPublisherURL=https://github.com/BelialAtrocious/strata-hybrid
DefaultDirName={localappdata}\Programs\Strata Hybrid Preview
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
MinVersion=10.0
WizardStyle=modern
DisableProgramGroupPage=yes
SetupIconFile=strata.ico
UninstallDisplayIcon={app}\{#Exe}
OutputDir=..\..\dist
OutputBaseFilename=strata-hybrid-{#Version}-Setup-x64
Compression=lzma2/fast
SolidCompression=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "zhcn"; MessagesFile: "..\..\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\{#Exe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\*.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs
Source: "..\engine-patches\*"; DestDir: "{app}\engine-patches"; Flags: ignoreversion recursesubdirs
Source: "..\src\*"; DestDir: "{app}\src"; Flags: ignoreversion
Source: "..\tests\*"; DestDir: "{app}\tests"; Flags: ignoreversion
Source: "..\backend\*"; Excludes: "\manager.json,\glimmer\*,\glimmer_support.py"; DestDir: "{app}\backend"; Flags: ignoreversion recursesubdirs
Source: "..\backend\manager.json"; DestDir: "{app}\backend"; Flags: onlyifdoesntexist uninsneveruninstall

[Icons]
Name: "{userprograms}\Strata Hybrid Preview"; Filename: "{app}\{#Exe}"; WorkingDir: "{app}"
Name: "{userdesktop}\Strata Hybrid Preview"; Filename: "{app}\{#Exe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Exe}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,Strata Hybrid}"; Flags: postinstall nowait skipifsilent
