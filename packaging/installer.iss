; Inno Setup 6 script for PetMaker. Built by build.bat:
;   ISCC.exe /DAppVersion=1.0.0 packaging\installer.iss
; Installs for the current user only (no admin rights, no UAC prompt) into
; %LOCALAPPDATA%\Programs\PetMaker.

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#define AppName "PetMaker"
#define AppPublisher "PetMaker"
#define AppExeName "PetMaker.exe"
#define AppMutexName "PetMaker.Running.Mutex"

[Setup]
AppId={{046DB610-A3FB-4EBF-BE2E-55E0F73FDAFD}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
VersionInfoVersion={#AppVersion}
VersionInfoDescription={#AppName} Setup
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DisableDirPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename={#AppName}-Setup-{#AppVersion}
SetupIconFile=..\assets\icons\petmaker.ico
UninstallDisplayIcon={app}\{#AppExeName}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; Upgrading while PetMaker runs: Windows' Restart Manager offers to close it.
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Put a PetMaker shortcut on my desktop"; Flags: unchecked

[Files]
Source: "..\dist\{#AppName}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "Open PetMaker now"; Flags: nowait postinstall skipifsilent

[Registry]
; PetMaker's own "Start with Windows" switch writes this value; remove it on uninstall.
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "{#AppName}"; Flags: uninsdeletevalue dontcreatekey

[Code]
function InitializeUninstall(): Boolean;
var
  ResultCode: Integer;
begin
  Result := True;
  // PetMaker holds a named mutex while it runs (see main.py). Only copies
  // started from this install folder are closed: a portable copy elsewhere
  // shares the mutex but is left alone. A silent uninstall answers Yes.
  if CheckForMutexes('{#AppMutexName}') then
  begin
    if SuppressibleMsgBox('PetMaker is still running. Close it and continue removing it?',
                          mbConfirmation, MB_YESNO, IDYES) = IDYES then
    begin
      Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
           ExpandConstant('-NoProfile -NonInteractive -Command "Get-Process -Name PetMaker -ErrorAction SilentlyContinue | ' +
                          'Where-Object {{ $_.Path -like ''{app}\*'' } | Stop-Process -Force"'),
           '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
      Sleep(800);
    end
    else
      Result := False;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  // Pets and settings live in %APPDATA%\PetMaker. Keep them unless the person says otherwise.
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent then
  begin
    if DirExists(ExpandConstant('{userappdata}\{#AppName}')) then
      if MsgBox('Also remove your pets and settings?' + #13#10 + #13#10 +
                'Choose No to keep them for next time.', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(ExpandConstant('{userappdata}\{#AppName}'), True, True, True);
  end;
end;
