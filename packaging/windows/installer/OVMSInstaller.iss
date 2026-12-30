; Copyright (c) 2026 Intel Corporation
;
; Licensed under the Apache License, Version 2.0 (the "License");
; you may not use this file except in compliance with the License.
; You may obtain a copy of the License at
;
;      http://www.apache.org/licenses/LICENSE-2.0
;
; Unless required by applicable law or agreed to in writing, software
; distributed under the License is distributed on an "AS IS" BASIS,
; WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
; See the License for the specific language governing permissions and
; limitations under the License.

#define AppName "OpenVINO Model Server"
#define AppPublisher "OpenVINO"
#ifndef SourceRoot
#define SourceRoot "..\..\.."
#endif
#ifndef OvmsSourceDir
#define OvmsSourceDir SourceRoot + "\dist\windows\ovms"
#endif
#ifndef OutputDir
#define OutputDir SourceRoot + "\dist\windows"
#endif
#define MyAppURL "https://github.com/openvinotoolkit/model_server"

#ifndef OvmsVersion
#define OvmsVersion "2027.0.0"
#endif

[Setup]
AppId={code:GetSetupAppId}
AppName={#AppName}
AppVersion={#OvmsVersion}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
AppPublisher={#AppPublisher}
LicenseFile={#SourceRoot}\packaging\windows\installer\assets\EULA.rtf
DefaultDirName=C:\intel\ovms
DefaultGroupName=OpenVINO Model Server
DisableProgramGroupPage=yes
UsePreviousGroup=no
OutputDir={#OutputDir}
OutputBaseFilename=OVMS-Setup
Compression=lzma
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
UninstallDisplayName={#AppName}
CloseApplications=yes
RestartApplications=no
WizardStyle=modern
WizardSizePercent=120
WizardImageFile=assets\ovms-welcome.bmp
WizardSmallImageFile=assets\ovms-small.bmp
WizardImageStretch=yes
DisableWelcomePage=no
ShowLanguageDialog=no
UsePreviousLanguage=no
DisableReadyPage=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
; Suppress the built-in "At least X MB/GB of free disk space is required." notice
; on the Select Destination Location and Select Components pages.
DiskSpaceMBLabel=
DiskSpaceGBLabel=
ComponentsDiskSpaceMBLabel=
ComponentsDiskSpaceGBLabel=
WelcomeLabel2=

[Components]
Name: "core"; Description: "Core OVMS installation"; Types: full compact custom; Flags: fixed
Name: "python_embedded"; Description: "Bundle embedded Python runtime"; Types: full custom
Name: "espeak"; Description: "eSpeak / Kokoro support"; Types: full custom
Name: "npu"; Description: "NPU plugin"; Types: full custom
Name: "gpu"; Description: "GPU plugin"; Types: full custom
Name: "opencv_mp"; Description: "OpenCV for MediaPipe calculators and improved image decoding"; Types: full custom
Name: "onnx_frontend"; Description: "OpenVINO ONNX frontend"; Types: full custom
Name: "paddle_frontend"; Description: "OpenVINO PaddlePaddle frontend"; Types: full custom
Name: "tensorflow_frontend"; Description: "OpenVINO TensorFlow and TensorFlow Lite frontends"; Types: full custom

[Files]
Source: "{#OvmsSourceDir}\ovms.exe"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\install_ovms_service.bat"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\setupvars.bat"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\setupvars.ps1"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\LICENSE"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_c.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_genai.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_genai_c.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_gguf_frontend.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_ir_frontend.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_tokenizers.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_auto_plugin.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_auto_batch_plugin.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_hetero_plugin.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_intel_cpu_plugin.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\opencv_world4140.dll"; DestDir: "{app}"; Components: opencv_mp; Flags: ignoreversion
Source: "{#OvmsSourceDir}\ovms_opencv_calculators.dll"; DestDir: "{app}"; Components: opencv_mp; Flags: ignoreversion
Source: "{#OvmsSourceDir}\ovms_opencv_image_decoder.dll"; DestDir: "{app}"; Components: opencv_mp; Flags: ignoreversion
Source: "{#OvmsSourceDir}\libcurl-x64.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\libovmspython.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\libpython_calculators.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\git2.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\tbb12.dll"; DestDir: "{app}"; Components: core; Flags: ignoreversion
Source: "{#OvmsSourceDir}\thirdparty-licenses\*"; DestDir: "{app}\thirdparty-licenses"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#OvmsSourceDir}\python\pyovms.pyd"; DestDir: "{app}\python"; Components: python_embedded; Flags: ignoreversion
Source: "{#OvmsSourceDir}\python\*"; DestDir: "{app}\python"; Components: python_embedded; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#OvmsSourceDir}\espeak-ng.dll"; DestDir: "{app}"; Components: espeak; Flags: ignoreversion
Source: "{#OvmsSourceDir}\espeak-ng-data\*"; DestDir: "{app}\espeak-ng-data"; Components: espeak; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#OvmsSourceDir}\openvino_intel_gpu_plugin.dll"; DestDir: "{app}"; Components: gpu; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_intel_npu_compiler.dll"; DestDir: "{app}"; Components: npu; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_intel_npu_compiler_loader.dll"; DestDir: "{app}"; Components: npu; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_intel_npu_plugin.dll"; DestDir: "{app}"; Components: npu; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_intel_npu_vm_runtime.dll"; DestDir: "{app}"; Components: npu; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_onnx_frontend.dll"; DestDir: "{app}"; Components: onnx_frontend; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_paddle_frontend.dll"; DestDir: "{app}"; Components: paddle_frontend; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_tensorflow_frontend.dll"; DestDir: "{app}"; Components: tensorflow_frontend; Flags: ignoreversion
Source: "{#OvmsSourceDir}\openvino_tensorflow_lite_frontend.dll"; DestDir: "{app}"; Components: tensorflow_frontend; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\configure-ovms.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\install-service.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\ovms-env.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\set-path.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\start-ovms.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\uninstall-ovms.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\uninstall-service.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#SourceRoot}\packaging\windows\scripts\run-ovms.ps1"; DestDir: "{app}\scripts"; Flags: ignoreversion

[Icons]
Name: "{group}\Start OVMS Server"; Filename: "powershell.exe"; Parameters: "-NoExit -NoLogo -NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\start-ovms.ps1"" -DataDir ""{localappdata}\OVMS"""
Name: "{group}\Uninstall OpenVINO Model Server"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\OpenVINO\OVMS"; ValueType: string; ValueName: "InstallDir"; ValueData: "{app}"; Flags: uninsdeletekey; Check: NotMultiInstanceMode
Root: HKCU; Subkey: "Software\OpenVINO\OVMS"; ValueType: string; ValueName: "DataDir"; ValueData: "{localappdata}\OVMS"; Flags: uninsdeletekey; Check: NotMultiInstanceMode
Root: HKCU; Subkey: "Software\OpenVINO\OVMS"; ValueType: string; ValueName: "Version"; ValueData: "{#OvmsVersion}"; Flags: uninsdeletekey; Check: NotMultiInstanceMode

[UninstallRun]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\uninstall-ovms.ps1"" -InstallDir ""{app}"" -DataDir ""{localappdata}\OVMS""{code:GetRemoveSettingsSwitch}{code:GetRemoveLogsSwitch}{code:GetRemoveModelsSwitch} -SetupLogPath ""{code:GetSetupLogPathForCode}"""; Flags: runhidden waituntilterminated; RunOnceId: "OVMSCleanup"

[Code]
var
  // Existing-install detection state, populated in InitializeSetup and
  // consumed by InitializeWizard/NextButtonClick to drive the custom page.
  ExistingInstallDetected: Boolean;
  ExistingInstallDir: String;
  ExistingInstallVersion: String;
  ExistingUninstallString: String;
  ExistingInstallPage: TWizardPage;
  RbRepair: TNewRadioButton;
  RbUninstall: TNewRadioButton;
  RuntimeSummaryPage: TWizardPage;
  AdditionalTasksPage: TWizardPage;
  AddOvmsToPathCheck: TNewCheckBox;
  ModelRepositoryPathEdit: TNewEdit;
  OvmsServiceModeRadio: TNewRadioButton;
  OvmsTerminalModeRadio: TNewRadioButton;
  OvmsServiceStatusLabel: TNewStaticText;
  StopOvmsServiceButton: TNewButton;
  OvmsProcessStatusLabel: TNewStaticText;
  StopOvmsProcessButton: TNewButton;
  RuntimeServiceRunning: Boolean;
  RuntimeProcessRunning: Boolean;
  // When True, the "Exit Setup?" confirmation is suppressed so Setup can
  // close cleanly after handing off to the existing uninstaller.
  SuppressCancelConfirm: Boolean;
  LegacyInstallMigrationPending: Boolean;
  LegacyInstallDirToMigrate: String;
  LegacyUninstallStringToMigrate: String;
  AllowUserWritableServiceLocationCheck: TNewCheckBox;
  CachedSetupAppId: String;
  // Controls for the uninstall-options custom form (ShowUninstallOptionsForm); kept as
  // globals only for consistency with the rest of the file's control-variable pattern (no
  // click handler needs cross-control access anymore now that the 3 choices are independent).
  UninstallRemoveSettingsCheck: TNewCheckBox;
  UninstallRemoveLogsCheck: TNewCheckBox;
  UninstallRemoveModelsCheck: TNewCheckBox;

procedure StopOvmsProcessButtonClick(Sender: TObject); forward;
procedure UpdateOvmsProcessStatus; forward;
function RunExistingUninstaller(UninstallString: String): Boolean; forward;
procedure UpdateUserWritableServiceLocationControl; forward;
procedure AllowUserWritableServiceLocationCheckClick(Sender: TObject); forward;
procedure UpdateRuntimePageControls; forward;
function GetDefaultModelRepositoryPath: String; forward;

function BoolToJson(Value: Boolean): String;
begin
  if Value then
    Result := 'true'
  else
    Result := 'false';
end;

function GetSetupLogPath: String;
var
  LogDir: String;
begin
  // Deliberately kept outside {app}: writing the log inside the install directory
  // left a stray OVMSSetup.log behind after uninstall (not tracked by Inno Setup's
  // uninstall log), which then prevented RemoveDir from deleting the now-empty {app}
  // folder. Using a stable per-machine location also means the log survives uninstall
  // for diagnostics instead of disappearing with the install directory.
  LogDir := ExpandConstant('{localappdata}\Intel');
  if not DirExists(LogDir) then
    ForceDirectories(LogDir);
  Result := AddBackslash(LogDir) + 'OVMSSetup.log';
end;

// {code:} constant expansions (such as the [UninstallRun] Parameters above) require a
// function taking a single String parameter; GetSetupLogPath itself takes none since all
// of its other call sites invoke it directly as a plain function.
function GetSetupLogPathForCode(Param: String): String;
begin
  Result := GetSetupLogPath;
end;

function OvmsMsgBox(MessageText: String; Kind: TMsgBoxType; Buttons: Integer): Integer;
var
  LogText: String;
begin
  LogText := MessageText;

  // Setup-only helper: every call site runs during Setup (InitializeSetup,
  // NextButtonClick, CurStepChanged, button-click handlers)
  if WizardSilent() then
  begin
    SaveStringToFile(GetSetupLogPath,
      '[SETUP] ' + LogText + #13#10,
      True);

    if Buttons = MB_YESNO then
      Result := IDYES
    else
      Result := IDOK;
    Exit;
  end;

  Result := MsgBox(MessageText, Kind, Buttons);
end;

procedure InitializeSetupLog;
var
  LogPath: String;
  MarkerText: String;
begin
  LogPath := GetSetupLogPath;
  if FileExists(LogPath) then
    DeleteFile(LogPath);

  MarkerText := '[SETUP] ==================== OVMS Setup started ====================' + #13#10;
  SaveStringToFile(LogPath, MarkerText, False);
end;

function GetPythonModeValue(Param: String): String;
begin
  if WizardIsComponentSelected('python_embedded') then
    Result := 'embedded'
  else
    Result := 'none';
end;

function GetSelectedPythonVariant: String;
begin
  if WizardIsComponentSelected('python_embedded') then
    Result := 'embedded'
  else
    Result := 'none';
end;

function GetPythonModeCommandLineValue: String;
var
  I: Integer;
  Arg: String;
begin
  Result := '';
  for I := 1 to ParamCount do
  begin
    Arg := ParamStr(I);
    if (CompareText(Copy(Arg, 1, 12), '/PYTHONMODE=') = 0) then
    begin
      Result := Copy(Arg, 13, Length(Arg) - 12);
      Exit;
    end;
  end;
end;

function GetMultiInstanceCommandLineValue: String;
var
  I: Integer;
  Arg: String;
begin
  Result := '';
  for I := 1 to ParamCount do
  begin
    Arg := ParamStr(I);
    if (CompareText(Copy(Arg, 1, 15), '/MULTIINSTANCE=') = 0) then
    begin
      Result := Copy(Arg, 16, Length(Arg) - 15);
      Exit;
    end;
  end;
end;

procedure ValidateMultiInstanceCommandLineSelection;
var
  Value: String;
begin
  // /MULTIINSTANCE is documented (installer.md) as a silent-only flag whose only valid value
  // is "1"; any other explicit value must be rejected rather than silently falling back to
  // normal (non-isolated) install mode, which would otherwise overwrite the real registered
  // install's registry metadata (NotMultiInstanceMode's Check: guards) with whatever /DIR was
  // given for what the caller intended to be an isolated test/CI install.
  if not WizardSilent() then
    Exit;

  Value := GetMultiInstanceCommandLineValue;
  if Value = '' then
    Exit;

  if CompareText(Value, '1') <> 0 then
  begin
    SaveStringToFile(GetSetupLogPath,
      '[SETUP] Invalid /MULTIINSTANCE value. Use 1, or omit this parameter entirely.' + #13#10,
      True);
    Abort;
  end;
end;

procedure ApplyPythonModeCommandLineSelection;
var
  PythonMode: String;
  Components: String;
begin
  if not WizardSilent() then
    Exit;

  PythonMode := GetPythonModeCommandLineValue;
  if PythonMode = '' then
    Exit;

  if (CompareText(PythonMode, 'embedded') <> 0) and
     (CompareText(PythonMode, 'none') <> 0) then
  begin
    SaveStringToFile(GetSetupLogPath,
      '[SETUP] Invalid /PYTHONMODE value. Use embedded or none.' + #13#10,
      True);
    Abort;
  end;

  Components := 'core';

  if WizardIsComponentSelected('espeak') then
    Components := Components + ',espeak';
  if WizardIsComponentSelected('npu') then
    Components := Components + ',npu';
  if WizardIsComponentSelected('gpu') then
    Components := Components + ',gpu';
  if WizardIsComponentSelected('opencv_mp') then
    Components := Components + ',opencv_mp';
  if WizardIsComponentSelected('onnx_frontend') then
    Components := Components + ',onnx_frontend';
  if WizardIsComponentSelected('paddle_frontend') then
    Components := Components + ',paddle_frontend';
  if WizardIsComponentSelected('tensorflow_frontend') then
    Components := Components + ',tensorflow_frontend';

  if CompareText(PythonMode, 'embedded') = 0 then
    Components := Components + ',python_embedded';

  WizardSelectComponents(Components);
end;

function GetDataModeMarkerDir: String;
begin
  Result := ExpandConstant('{localappdata}\Intel');
end;

function GetRemoveSettingsMarkerPath: String;
begin
  Result := AddBackslash(GetDataModeMarkerDir) + 'ovms-uninstall-remove-settings.tmp';
end;

function GetRemoveLogsMarkerPath: String;
begin
  Result := AddBackslash(GetDataModeMarkerDir) + 'ovms-uninstall-remove-logs.tmp';
end;

function GetRemoveModelsMarkerPath: String;
begin
  Result := AddBackslash(GetDataModeMarkerDir) + 'ovms-uninstall-remove-models.tmp';
end;

// {code:} constant expansions (used by [UninstallRun]'s Parameters below) require a function
// taking a single String parameter, and must each return the literal switch text to splice
// into the command line. Inno Setup 7's generated uninstaller runs in two phases: the first
// phase calls InitializeUninstall (where the user's choices are known as local booleans), but
// [UninstallRun] is evaluated by the second phase, a separate re-exec that does not inherit the
// first phase's global Pascal variable state. InitializeUninstall persists each choice as a
// marker file's mere existence so it survives that phase boundary; these functions read it back.
function GetRemoveSettingsSwitch(Param: String): String;
begin
  if FileExists(GetRemoveSettingsMarkerPath) then
    Result := ' -RemoveSettings'
  else
    Result := '';
end;

function GetRemoveLogsSwitch(Param: String): String;
begin
  if FileExists(GetRemoveLogsMarkerPath) then
    Result := ' -RemoveLogs'
  else
    Result := '';
end;

function GetRemoveModelsSwitch(Param: String): String;
begin
  if FileExists(GetRemoveModelsMarkerPath) then
    Result := ' -RemoveModels'
  else
    Result := '';
end;

// Crude JSON string-value extractor: settings.json is a small, flat, machine-generated file
// (see configure-ovms.ps1), so a full JSON parser is unnecessary - Inno Setup's Pascal has none
// built in. Finds "KeyName": "value" and returns value; returns '' if not found.
function ExtractJsonStringValue(JsonText: String; KeyName: String): String;
var
  Scanned: String;
  ColonPos: Integer;
  QuoteStart: Integer;
  QuoteEnd: Integer;
begin
  Result := '';
  ColonPos := Pos('"' + KeyName + '"', JsonText);
  if ColonPos = 0 then
    Exit;

  Scanned := Copy(JsonText, ColonPos + Length(KeyName) + 2, Length(JsonText));
  ColonPos := Pos(':', Scanned);
  if ColonPos = 0 then
    Exit;

  Scanned := Copy(Scanned, ColonPos + 1, Length(Scanned));
  QuoteStart := Pos('"', Scanned);
  if QuoteStart = 0 then
    Exit;

  Scanned := Copy(Scanned, QuoteStart + 1, Length(Scanned));
  QuoteEnd := Pos('"', Scanned);
  if QuoteEnd = 0 then
    Exit;

  Result := Copy(Scanned, 1, QuoteEnd - 1);
  // Undo JSON string escaping (configure-ovms.ps1 writes this file via ConvertTo-Json, which
  // escapes backslashes as \\, so e.g. "C:\models" is stored on disk as "C:\\models"). Without
  // this, Windows paths would display with doubled backslashes. Order matters: unescape \\
  // before \" so a literal \" is not mistaken for an escaped backslash followed by a quote.
  StringChangeEx(Result, '\\', '\', True);
  StringChangeEx(Result, '\"', '"', True);
end;

// Reads the actual configured model repository directory back from settings.json. This is the
// real on-disk location (independent of DataDir - see GetDefaultModelRepositoryPath/-DIR=
// handling in configure-ovms.ps1), so the uninstall-options page can show the user exactly what
// "Remove models" would delete instead of a generic placeholder.
function ReadModelRepositoryPath(DataDir: String): String;
var
  SettingsPath: String;
  Raw: AnsiString;
begin
  Result := '';
  SettingsPath := AddBackslash(DataDir) + 'settings.json';
  if not FileExists(SettingsPath) then
    Exit;
  if not LoadStringFromFile(SettingsPath, Raw) then
    Exit;
  Result := ExtractJsonStringValue(String(Raw), 'modelRepositoryPath');
end;

// Replaces the previous sequential MsgBox (Yes/No) prompts with a single non-modal-feeling
// wizard-style page, built via CreateCustomForm since Inno Setup's uninstaller does not
// support CreateCustomPage/multi-page wizards. Presents 3 independent removal choices (any
// combination may be selected), each labeled with the exact files/directories it affects.
function ShowUninstallOptionsForm(DataDir: String): Boolean;
var
  Form: TSetupForm;
  TitleLbl: TNewStaticText;
  DescLbl: TNewStaticText;
  DataDirLbl: TNewStaticText;
  SettingsDetailLbl: TNewStaticText;
  LogsDetailLbl: TNewStaticText;
  ModelsDetailLbl: TNewStaticText;
  ModelRepoPath: String;
  UninstallButton: TNewButton;
  CancelBtn: TNewButton;
  ButtonWidth: Integer;
  ContentWidth: Integer;
begin
  ModelRepoPath := ReadModelRepositoryPath(DataDir);
  if ModelRepoPath = '' then
    ModelRepoPath := GetDefaultModelRepositoryPath;

  Form := CreateCustomForm(460, 330, False, False);
  try
    Form.Caption := 'Setup - OpenVINO Model Server';
    Form.CenterOnShow := True;
    ContentWidth := Form.ClientWidth - ScaleX(36);

    TitleLbl := TNewStaticText.Create(Form);
    TitleLbl.Parent := Form;
    TitleLbl.Left := ScaleX(18);
    TitleLbl.Top := ScaleY(16);
    TitleLbl.Width := ContentWidth;
    TitleLbl.AutoSize := False;
    TitleLbl.Height := ScaleY(20);
    TitleLbl.Font.Style := [fsBold];
    TitleLbl.Caption := 'Uninstall Options';

    DescLbl := TNewStaticText.Create(Form);
    DescLbl.Parent := Form;
    DescLbl.Left := TitleLbl.Left;
    DescLbl.Top := TitleLbl.Top + TitleLbl.Height + ScaleY(4);
    DescLbl.Width := ContentWidth;
    DescLbl.AutoSize := False;
    DescLbl.WordWrap := True;
    DescLbl.Height := ScaleY(32);
    DescLbl.Caption := 'The application will be removed. Additionally select any data you wish to remove below; unselected data is left on disk.';

    DataDirLbl := TNewStaticText.Create(Form);
    DataDirLbl.Parent := Form;
    DataDirLbl.Left := TitleLbl.Left;
    DataDirLbl.Top := DescLbl.Top + DescLbl.Height + ScaleY(4);
    DataDirLbl.Width := ContentWidth;
    DataDirLbl.AutoSize := False;
    DataDirLbl.WordWrap := True;
    DataDirLbl.Height := ScaleY(16);
    DataDirLbl.Caption := 'Data directory: ' + DataDir;

    UninstallRemoveSettingsCheck := TNewCheckBox.Create(Form);
    UninstallRemoveSettingsCheck.Parent := Form;
    UninstallRemoveSettingsCheck.Left := TitleLbl.Left;
    UninstallRemoveSettingsCheck.Top := DataDirLbl.Top + DataDirLbl.Height + ScaleY(14);
    UninstallRemoveSettingsCheck.Width := ContentWidth;
    UninstallRemoveSettingsCheck.Height := ScaleY(17);
    UninstallRemoveSettingsCheck.Caption := 'Remove settings';
    UninstallRemoveSettingsCheck.Checked := False;

    SettingsDetailLbl := TNewStaticText.Create(Form);
    SettingsDetailLbl.Parent := Form;
    SettingsDetailLbl.Left := UninstallRemoveSettingsCheck.Left + ScaleX(18);
    SettingsDetailLbl.Top := UninstallRemoveSettingsCheck.Top + UninstallRemoveSettingsCheck.Height + ScaleY(2);
    SettingsDetailLbl.Width := ContentWidth - ScaleX(18);
    SettingsDetailLbl.AutoSize := False;
    SettingsDetailLbl.WordWrap := True;
    SettingsDetailLbl.Height := ScaleY(16);
    SettingsDetailLbl.Caption := '(settings.json, install.json, runtime.json)';

    UninstallRemoveLogsCheck := TNewCheckBox.Create(Form);
    UninstallRemoveLogsCheck.Parent := Form;
    UninstallRemoveLogsCheck.Left := UninstallRemoveSettingsCheck.Left;
    UninstallRemoveLogsCheck.Top := SettingsDetailLbl.Top + SettingsDetailLbl.Height + ScaleY(10);
    UninstallRemoveLogsCheck.Width := ContentWidth;
    UninstallRemoveLogsCheck.Height := ScaleY(17);
    UninstallRemoveLogsCheck.Caption := 'Remove logs';
    UninstallRemoveLogsCheck.Checked := False;

    LogsDetailLbl := TNewStaticText.Create(Form);
    LogsDetailLbl.Parent := Form;
    LogsDetailLbl.Left := SettingsDetailLbl.Left;
    LogsDetailLbl.Top := UninstallRemoveLogsCheck.Top + UninstallRemoveLogsCheck.Height + ScaleY(2);
    LogsDetailLbl.Width := ContentWidth - ScaleX(18);
    LogsDetailLbl.AutoSize := False;
    LogsDetailLbl.WordWrap := True;
    LogsDetailLbl.Height := ScaleY(16);
    LogsDetailLbl.Caption := '(logs\, diagnostics\, packages\, downloads\)';

    UninstallRemoveModelsCheck := TNewCheckBox.Create(Form);
    UninstallRemoveModelsCheck.Parent := Form;
    UninstallRemoveModelsCheck.Left := UninstallRemoveSettingsCheck.Left;
    UninstallRemoveModelsCheck.Top := LogsDetailLbl.Top + LogsDetailLbl.Height + ScaleY(10);
    UninstallRemoveModelsCheck.Width := ContentWidth;
    UninstallRemoveModelsCheck.Height := ScaleY(17);
    UninstallRemoveModelsCheck.Caption := 'Remove downloaded models';
    UninstallRemoveModelsCheck.Checked := False;

    ModelsDetailLbl := TNewStaticText.Create(Form);
    ModelsDetailLbl.Parent := Form;
    ModelsDetailLbl.Left := SettingsDetailLbl.Left;
    ModelsDetailLbl.Top := UninstallRemoveModelsCheck.Top + UninstallRemoveModelsCheck.Height + ScaleY(2);
    ModelsDetailLbl.Width := ContentWidth - ScaleX(18);
    ModelsDetailLbl.AutoSize := False;
    ModelsDetailLbl.WordWrap := True;
    ModelsDetailLbl.Height := ScaleY(32);
    ModelsDetailLbl.Caption := '(' + ModelRepoPath + ')';

    CancelBtn := TNewButton.Create(Form);
    CancelBtn.Parent := Form;
    CancelBtn.Caption := 'Cancel';
    CancelBtn.Height := ScaleY(23);
    CancelBtn.Top := Form.ClientHeight - ScaleY(23) - ScaleY(14);
    CancelBtn.ModalResult := mrCancel;
    CancelBtn.Cancel := True;

    UninstallButton := TNewButton.Create(Form);
    UninstallButton.Parent := Form;
    UninstallButton.Caption := 'Uninstall';
    UninstallButton.Height := ScaleY(23);
    UninstallButton.Top := CancelBtn.Top;
    UninstallButton.ModalResult := mrOk;
    UninstallButton.Default := True;

    ButtonWidth := Form.CalculateButtonWidth([UninstallButton.Caption, CancelBtn.Caption]);
    UninstallButton.Width := ButtonWidth;
    CancelBtn.Width := ButtonWidth;
    CancelBtn.Left := Form.ClientWidth - ScaleX(14) - ButtonWidth;
    UninstallButton.Left := CancelBtn.Left - ScaleX(6) - ButtonWidth;

    Result := Form.ShowModal() = mrOk;
  finally
    Form.Free();
  end;
end;

function InitializeUninstall: Boolean;
var
  DataDir: String;
  MarkerDir: String;
  RemoveSettingsChoice: Boolean;
  RemoveLogsChoice: Boolean;
  RemoveModelsChoice: Boolean;
begin
  DataDir := ExpandConstant('{localappdata}\OVMS');
  RemoveSettingsChoice := False;
  RemoveLogsChoice := False;
  RemoveModelsChoice := False;

  if UninstallSilent() then
    Result := True
  else
  begin
    Result := ShowUninstallOptionsForm(DataDir);
    if Result then
    begin
      RemoveSettingsChoice := UninstallRemoveSettingsCheck.Checked;
      RemoveLogsChoice := UninstallRemoveLogsCheck.Checked;
      RemoveModelsChoice := UninstallRemoveModelsCheck.Checked;
    end;
  end;

  if Result then
  begin
    // Persist each choice to disk as a marker file's mere existence: [UninstallRun]'s
    // {code:GetRemove*Switch} expansions run in a separate re-exec of the uninstaller that
    // does not inherit this process's Pascal global variable state (see GetRemoveSettingsSwitch
    // et al.'s comment). Always delete all 3 markers first so a prior run's leftovers never
    // leak into this one.
    MarkerDir := GetDataModeMarkerDir;
    if not DirExists(MarkerDir) then
      ForceDirectories(MarkerDir);
    DeleteFile(GetRemoveSettingsMarkerPath);
    DeleteFile(GetRemoveLogsMarkerPath);
    DeleteFile(GetRemoveModelsMarkerPath);
    if RemoveSettingsChoice then
      SaveStringToFile(GetRemoveSettingsMarkerPath, '1', False);
    if RemoveLogsChoice then
      SaveStringToFile(GetRemoveLogsMarkerPath, '1', False);
    if RemoveModelsChoice then
      SaveStringToFile(GetRemoveModelsMarkerPath, '1', False);
  end;
end;

function NormalizeVersionText(Value: String): String;
var
  Index: Integer;
  Ch: Char;
begin
  Result := '';
  for Index := 1 to Length(Value) do
  begin
    Ch := Value[Index];
    if ((Ch >= '0') and (Ch <= '9')) or (Ch = '.') then
      Result := Result + Ch;
  end;

  if Result = '' then
    Result := '0';
end;

function CompareVersionStrings(Left: String; Right: String): Integer;
var
  LeftValue: String;
  RightValue: String;
  LeftNum: Integer;
  RightNum: Integer;
  LeftPos: Integer;
  RightPos: Integer;
begin
  Result := 0;

  LeftValue := NormalizeVersionText(Left);
  RightValue := NormalizeVersionText(Right);

  while (LeftValue <> '') or (RightValue <> '') do
  begin
    LeftPos := Pos('.', LeftValue);
    RightPos := Pos('.', RightValue);

    if LeftPos = 0 then
    begin
      LeftNum := StrToIntDef(LeftValue, 0);
      LeftValue := '';
    end
    else
    begin
      LeftNum := StrToIntDef(Copy(LeftValue, 1, LeftPos - 1), 0);
      Delete(LeftValue, 1, LeftPos);
    end;

    if RightPos = 0 then
    begin
      RightNum := StrToIntDef(RightValue, 0);
      RightValue := '';
    end
    else
    begin
      RightNum := StrToIntDef(Copy(RightValue, 1, RightPos - 1), 0);
      Delete(RightValue, 1, RightPos);
    end;

    if LeftNum < RightNum then
    begin
      Result := -1;
      exit;
    end;

    if LeftNum > RightNum then
    begin
      Result := 1;
      exit;
    end;
  end;
end;

function GetInstalledOvmsVersion: String;
var
  VersionValue: String;
begin
  Result := '';

  if RegQueryStringValue(HKCU, 'Software\OpenVINO\OVMS', 'Version', VersionValue) then
    Result := VersionValue;

  if Result = '' then
    if RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1', 'DisplayVersion', VersionValue) then
      Result := VersionValue;

  if Result = '' then
    if RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1', 'Version', VersionValue) then
      Result := VersionValue;
end;

function IsInstalledOvmsOlderThanCurrent: Boolean;
begin
  Result := False;
  ExistingInstallVersion := GetInstalledOvmsVersion;
  if ExistingInstallVersion = '' then
    exit;

  Result := CompareVersionStrings(ExistingInstallVersion, '{#OvmsVersion}') < 0;
end;

// Returns 'running', 'stopped', or 'not-installed'. Unlike IsOvmsServiceRunning
// (which only needs to answer "is it safe to proceed / is Stop enabled"), this
// distinguishes an installed-but-stopped service (e.g. its StartType is Demand,
// so it will not be running after a reboot) from no service existing at all -
// reporting both as "stopped or not installed" was misleading users into
// thinking the service wasn't detected when it actually was, just not running.
function GetOvmsServiceState: String;
var
  Locator: Variant;
  WmiService: Variant;
  Services: Variant;
  Service: Variant;
begin
  Result := 'not-installed';
  Locator := CreateOleObject('WbemScripting.SWbemLocator');
  WmiService := Locator.ConnectServer('.', 'root\CIMV2');
  Services := WmiService.ExecQuery('SELECT State FROM Win32_Service WHERE Name = ''ovms''');
  if Services.Count = 0 then
    Exit;

  Service := Services.ItemIndex(0);
  if Service.State = 'Running' then
    Result := 'running'
  else
    Result := 'stopped';
end;

function IsOvmsServiceRunning: Boolean;
begin
  Result := GetOvmsServiceState = 'running';
end;

procedure UpdateOvmsServiceStatus;
var
  ServiceState: String;
begin
  if not Assigned(OvmsServiceStatusLabel) then
    Exit;

  ServiceState := GetOvmsServiceState;
  RuntimeServiceRunning := ServiceState = 'running';
  if RuntimeServiceRunning then
  begin
    OvmsServiceStatusLabel.Caption := 'OVMS Windows service: running';
    if Assigned(StopOvmsServiceButton) then
      StopOvmsServiceButton.Enabled := True;
  end
  else if ServiceState = 'stopped' then
  begin
    OvmsServiceStatusLabel.Caption := 'OVMS Windows service: installed, but not running';
    if Assigned(StopOvmsServiceButton) then
      StopOvmsServiceButton.Enabled := False;
  end
  else
  begin
    OvmsServiceStatusLabel.Caption := 'OVMS Windows service: not installed';
    if Assigned(StopOvmsServiceButton) then
      StopOvmsServiceButton.Enabled := False;
  end;
end;

procedure StopOvmsServiceButtonClick(Sender: TObject);
var
  ResultCode: Integer;
  Message: String;
begin
  if not IsOvmsServiceRunning then
  begin
    UpdateOvmsServiceStatus;
    Exit;
  end;

  Exec('powershell.exe',
    '-NoProfile -ExecutionPolicy Bypass -Command "Stop-Service ovms -Force -ErrorAction SilentlyContinue; $svc = Get-Service ovms -ErrorAction SilentlyContinue; if ($svc -and $svc.Status -eq ''Stopped'') { exit 0 } else { exit 1 }"',
    '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  if ResultCode = 0 then
  begin
    Message := 'The OVMS Windows service was stopped successfully.';
    OvmsMsgBox(Message, mbInformation, MB_OK);
  end
  else
  begin
    Message := 'OVMS service could not be stopped. Please stop it manually and then continue with installation.';
    OvmsMsgBox(Message, mbError, MB_OK);
  end;

  UpdateRuntimePageControls;
end;

function GetDefaultModelRepositoryPath: String;
begin
  Result := 'C:\models';
end;

function GetSavedInstallOptionBool(Key: String): Boolean;
var
  FilePath: String;
  MarkerPath: String;
  ResultCode: Integer;
  Command: String;
begin
  Result := False;
  FilePath := ExpandConstant('{localappdata}\OVMS\install-options.json');
  if not FileExists(FilePath) then
    Exit;

  MarkerPath := ExpandConstant('{tmp}\ovms-install-option-' + Key + '.txt');
  DeleteFile(MarkerPath);

  Command :=
    '-NoProfile -ExecutionPolicy Bypass -Command "$p = ''' + FilePath + '''; if ((Get-Content -Raw $p) -match ''"'' + Key + ''"\s*:\s*true'') { ''true'' | Set-Content -Path ''' + MarkerPath + ''' }"';

  Exec('powershell.exe', Command, '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Result := FileExists(MarkerPath);
  DeleteFile(MarkerPath);
end;

procedure WriteOptionalInstallSelection;
var
  FilePath: String;
  Json: String;
begin
  FilePath := ExpandConstant('{localappdata}\OVMS\install-options.json');
  CreateDir(ExpandConstant('{localappdata}\OVMS'));

  Json := '{' +
    '"pythonMode":"' + GetPythonModeValue('') +
    '",' +
    '"espeak":' + BoolToJson(WizardIsComponentSelected('espeak')) + ',' +
    '"npu":' + BoolToJson(WizardIsComponentSelected('npu')) + ',' +
    '"gpu":' + BoolToJson(WizardIsComponentSelected('gpu')) + ',' +
    '"opencv_mp":' + BoolToJson(WizardIsComponentSelected('opencv_mp')) + ',' +
    '"openvino_frontends":{' +
      '"onnx":' + BoolToJson(WizardIsComponentSelected('onnx_frontend')) + ',' +
      '"paddle":' + BoolToJson(WizardIsComponentSelected('paddle_frontend')) + ',' +
      '"tensorflow":' + BoolToJson(WizardIsComponentSelected('tensorflow_frontend')) + ',' +
      '"tensorflow_lite":' + BoolToJson(WizardIsComponentSelected('tensorflow_frontend')) +
    '},' +
    '"allowUserWritableServiceLocation":' +
      BoolToJson(Assigned(AllowUserWritableServiceLocationCheck) and AllowUserWritableServiceLocationCheck.Checked) +
    '}';

  SaveStringToFile(FilePath, Json, False);
end;

function QueryExistingManagedInstall(var ExistingDir: String; var UninstallString: String): Boolean;
begin
  Result := False;
  ExistingDir := '';
  UninstallString := '';

  if not RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1', 'UninstallString', UninstallString) or
     (UninstallString = '') then
    RegQueryStringValue(HKLM, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1', 'UninstallString', UninstallString);

  if RegQueryStringValue(HKCU, 'Software\OpenVINO\OVMS', 'InstallDir', ExistingDir) then
  begin
    Result := True;
    exit;
  end;

  if RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1', 'InstallLocation', ExistingDir) then
  begin
    Result := True;
    exit;
  end;

  if RegQueryStringValue(HKLM, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1', 'InstallLocation', ExistingDir) then
  begin
    Result := True;
    exit;
  end;

  if DirExists(ExpandConstant('{localappdata}\Programs\OVMS')) then
  begin
    ExistingDir := ExpandConstant('{localappdata}\Programs\OVMS');
    Result := True;
  end;
end;

function IsOvmsProcessAtDestinationRunning: Boolean;
var
  DestinationPath: String;
  Locator: Variant;
  WmiService: Variant;
  Processes: Variant;
  Process: Variant;
  ProcessPath: String;
  ProcessIndex: Integer;
begin
  Result := False;

  DestinationPath := '';
  if Assigned(WizardForm) and Assigned(WizardForm.DirEdit) then
    DestinationPath := WizardForm.DirEdit.Text;
  if DestinationPath = '' then
    DestinationPath := ExistingInstallDir;
  if DestinationPath = '' then
    Exit;

  DestinationPath := ExpandFileName(AddBackslash(DestinationPath) + 'ovms.exe');
  Locator := CreateOleObject('WbemScripting.SWbemLocator');
  WmiService := Locator.ConnectServer('.', 'root\CIMV2');
  Processes := WmiService.ExecQuery('SELECT ExecutablePath FROM Win32_Process WHERE Name = ''ovms.exe''');
  for ProcessIndex := 0 to Processes.Count - 1 do
  begin
    Process := Processes.ItemIndex(ProcessIndex);
    if not VarIsNull(Process.ExecutablePath) then
    begin
      ProcessPath := Process.ExecutablePath;
      if (ProcessPath <> '') and (CompareText(ExpandFileName(ProcessPath), DestinationPath) = 0) then
      begin
        Result := True;
        Exit;
      end;
    end;
  end;
end;

function IsMultiInstanceMode: Boolean;
var
  I: Integer;
  Arg: String;
begin
  Result := False;
  for I := 1 to ParamCount do
  begin
    Arg := ParamStr(I);
    if CompareText(Copy(Arg, 1, 15), '/MULTIINSTANCE=') = 0 then
    begin
      Result := CompareText(Copy(Arg, 16, Length(Arg) - 15), '1') = 0;
      Exit;
    end;
  end;
end;

function NotMultiInstanceMode: Boolean;
begin
  Result := not IsMultiInstanceMode;
end;

// /MULTIINSTANCE=1 gives each test/CI install its own AppId, so it gets its
// own Program-and-Features/Uninstall registry key instead of overwriting (and
// later deleting, via uninsdeletekey) the real installation's entry at
// {9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1. Normal installs (no flag) keep
// using the fixed AppId so upgrade/repair detection keeps working as before.
function GetSetupAppId(Param: String): String;
begin
  // {code:} constants may be evaluated more than once during Setup, so the
  // generated id is cached to ensure every evaluation within this run agrees.
  if CachedSetupAppId = '' then
  begin
    if IsMultiInstanceMode then
      CachedSetupAppId := 'OVMSTestInstance_' + IntToStr(Random(2147483647)) + '_' + IntToStr(Random(2147483647))
    else
      CachedSetupAppId := '{9F35B167-C72A-4E1D-93E9-448CE4AE5270}';
  end;
  Result := CachedSetupAppId;
end;

function InitializeSetup: Boolean;
begin
  Result := True;

  // Existing-install detection: just stash the result in globals. The actual
  // repair-vs-uninstall choice is now presented as a custom wizard page
  // (see InitializeWizard/NextButtonClick below) instead of a MsgBox here.
  // For silent installs there is no UI at all, so default to repair/upgrade
  // (i.e. just proceed) -- ExistingInstallDetected is still set, but since
  // the custom page is never shown/navigated in silent mode, RbRepair's
  // default behavior (proceed) is effectively what happens.
  ExistingInstallDetected := QueryExistingManagedInstall(ExistingInstallDir, ExistingUninstallString);
  ExistingInstallVersion := GetInstalledOvmsVersion;
end;

function GetCommandLineDirValue: String;
var
  I: Integer;
  Arg: String;
begin
  Result := '';
  for I := 1 to ParamCount do
  begin
    Arg := ParamStr(I);
    if CompareText(Copy(Arg, 1, 5), '/DIR=') = 0 then
    begin
      Result := Copy(Arg, 6, Length(Arg) - 5);
      Exit;
    end;
  end;
end;

procedure InitializeWizard;
var
  Lbl: TNewStaticText;
begin
  InitializeSetupLog;
  ValidateMultiInstanceCommandLineSelection;
  ApplyPythonModeCommandLineSelection;

  LegacyInstallMigrationPending := False;
  LegacyInstallDirToMigrate := '';
  LegacyUninstallStringToMigrate := '';

  if ExistingInstallDetected then
  begin
    if (Length(ExistingInstallDir) > 0) and (GetCommandLineDirValue = '') then
    begin
      WizardForm.DirEdit.Text := ExistingInstallDir;
    end;
  end;

  if ExistingInstallDetected then
  begin
    ExistingInstallPage := CreateCustomPage(wpWelcome,
      'Existing Installation Found',
      'OpenVINO Model Server is already installed on this computer.');

    Lbl := TNewStaticText.Create(ExistingInstallPage);
    Lbl.Parent := ExistingInstallPage.Surface;
    Lbl.Left := 0;
    Lbl.Top := 0;
    Lbl.Width := ExistingInstallPage.SurfaceWidth;
    Lbl.AutoSize := False;
    Lbl.WordWrap := True;
    Lbl.Caption :=
      'An existing install was found at:' + #13#10 +
      ExistingInstallDir + #13#10#13#10 +
      'Installed version: ' + ExistingInstallVersion + #13#10 +
      'Installer version: {#OvmsVersion}' + #13#10#13#10 +
      'Choose how to continue:';
    Lbl.Height := ScaleY(80);

    if IsInstalledOvmsOlderThanCurrent then
    begin
      Lbl.Caption := Lbl.Caption + #13#10 +
        'This installation is older than the current OVMS package. Upgrade is recommended.';
    end;

    RbRepair := TNewRadioButton.Create(ExistingInstallPage);
    RbRepair.Parent := ExistingInstallPage.Surface;
    RbRepair.Left := 0;
    RbRepair.Top := Lbl.Top + Lbl.Height + ScaleY(8);
    RbRepair.Width := ExistingInstallPage.SurfaceWidth;
    RbRepair.Height := ScaleY(17);
    RbRepair.Caption := 'Repair or upgrade the existing installation (recommended)';
    RbRepair.Checked := True;

    RbUninstall := TNewRadioButton.Create(ExistingInstallPage);
    RbUninstall.Parent := ExistingInstallPage.Surface;
    RbUninstall.Left := 0;
    RbUninstall.Top := RbRepair.Top + RbRepair.Height + ScaleY(8);
    RbUninstall.Width := ExistingInstallPage.SurfaceWidth;
    RbUninstall.Height := ScaleY(17);
    RbUninstall.Caption := 'Uninstall the existing installation, then exit';
  end;

  begin
    RuntimeSummaryPage := CreateCustomPage(wpSelectComponents,
      'Ovms runtime configuration',
      '');

    OvmsServiceStatusLabel := TNewStaticText.Create(RuntimeSummaryPage);
    OvmsServiceStatusLabel.Parent := RuntimeSummaryPage.Surface;
    OvmsServiceStatusLabel.Left := 0;
    OvmsServiceStatusLabel.Top := 0;
    OvmsServiceStatusLabel.Width := RuntimeSummaryPage.SurfaceWidth;
    OvmsServiceStatusLabel.AutoSize := False;
    OvmsServiceStatusLabel.WordWrap := True;
    OvmsServiceStatusLabel.Caption := 'OVMS Windows service: checking...';
    OvmsServiceStatusLabel.Height := ScaleY(20);

    StopOvmsServiceButton := TNewButton.Create(RuntimeSummaryPage);
    StopOvmsServiceButton.Parent := RuntimeSummaryPage.Surface;
    StopOvmsServiceButton.Left := 0;
    StopOvmsServiceButton.Top := OvmsServiceStatusLabel.Top + OvmsServiceStatusLabel.Height + ScaleY(8);
    StopOvmsServiceButton.Width := ScaleX(150);
    StopOvmsServiceButton.Height := ScaleY(23);
    StopOvmsServiceButton.Caption := 'Stop OVMS service';
    StopOvmsServiceButton.OnClick := @StopOvmsServiceButtonClick;
    UpdateOvmsServiceStatus;

    OvmsProcessStatusLabel := TNewStaticText.Create(RuntimeSummaryPage);
    OvmsProcessStatusLabel.Parent := RuntimeSummaryPage.Surface;
    OvmsProcessStatusLabel.Left := 0;
    OvmsProcessStatusLabel.Top := StopOvmsServiceButton.Top + StopOvmsServiceButton.Height + ScaleY(8);
    OvmsProcessStatusLabel.Width := RuntimeSummaryPage.SurfaceWidth;
    OvmsProcessStatusLabel.AutoSize := False;
    OvmsProcessStatusLabel.WordWrap := True;
    OvmsProcessStatusLabel.Caption := 'OVMS process from this installation: checking...';
    OvmsProcessStatusLabel.Height := ScaleY(20);

    StopOvmsProcessButton := TNewButton.Create(RuntimeSummaryPage);
    StopOvmsProcessButton.Parent := RuntimeSummaryPage.Surface;
    StopOvmsProcessButton.Left := 0;
    StopOvmsProcessButton.Top := OvmsProcessStatusLabel.Top + OvmsProcessStatusLabel.Height + ScaleY(8);
    StopOvmsProcessButton.Width := ScaleX(150);
    StopOvmsProcessButton.Height := ScaleY(23);
    StopOvmsProcessButton.Caption := 'Stop OVMS process';
    StopOvmsProcessButton.OnClick := @StopOvmsProcessButtonClick;
    UpdateOvmsProcessStatus;
  end;

  // Keep the install-options page available regardless of the selected Python
  // flavor so the model-download shortcut toggles remain visible to the user.
  AdditionalTasksPage := CreateCustomPage(wpSelectTasks,
    'Additional tasks',
    'OVMS install options');

  AddOvmsToPathCheck := TNewCheckBox.Create(AdditionalTasksPage);
  AddOvmsToPathCheck.Parent := AdditionalTasksPage.Surface;
  AddOvmsToPathCheck.Left := 0;
  AddOvmsToPathCheck.Top := 0;
  AddOvmsToPathCheck.Width := AdditionalTasksPage.SurfaceWidth;
  AddOvmsToPathCheck.Checked := True;
  AddOvmsToPathCheck.Caption := 'Add OVMS to PATH';

  Lbl := TNewStaticText.Create(AdditionalTasksPage);
  Lbl.Parent := AdditionalTasksPage.Surface;
  Lbl.Left := 0;
  Lbl.Top := AddOvmsToPathCheck.Top + AddOvmsToPathCheck.Height + ScaleY(8);
  Lbl.Width := AdditionalTasksPage.SurfaceWidth;
  Lbl.AutoSize := False;
  Lbl.WordWrap := True;
  Lbl.Caption := 'Model repository path used for OVMS_MODEL_REPOSITORY_PATH';
  Lbl.Height := ScaleY(20);

  ModelRepositoryPathEdit := TNewEdit.Create(AdditionalTasksPage);
  ModelRepositoryPathEdit.Parent := AdditionalTasksPage.Surface;
  ModelRepositoryPathEdit.Left := 0;
  ModelRepositoryPathEdit.Top := Lbl.Top + Lbl.Height + ScaleY(4);
  ModelRepositoryPathEdit.Width := AdditionalTasksPage.SurfaceWidth;
  ModelRepositoryPathEdit.Text := GetDefaultModelRepositoryPath;

  Lbl := TNewStaticText.Create(AdditionalTasksPage);
  Lbl.Parent := AdditionalTasksPage.Surface;
  Lbl.Left := 0;
  Lbl.Top := ModelRepositoryPathEdit.Top + ModelRepositoryPathEdit.Height + ScaleY(8);
  Lbl.Width := AdditionalTasksPage.SurfaceWidth;
  Lbl.AutoSize := False;
  Lbl.WordWrap := True;
  Lbl.Caption := 'Ovms start mode';
  Lbl.Height := ScaleY(20);

  OvmsServiceModeRadio := TNewRadioButton.Create(AdditionalTasksPage);
  OvmsServiceModeRadio.Parent := AdditionalTasksPage.Surface;
  OvmsServiceModeRadio.Left := 0;
  OvmsServiceModeRadio.Top := Lbl.Top + Lbl.Height + ScaleY(4);
  OvmsServiceModeRadio.Width := AdditionalTasksPage.SurfaceWidth;
  OvmsServiceModeRadio.Height := ScaleY(17);
  OvmsServiceModeRadio.Caption := 'Automatic - start ovms service';
  OvmsServiceModeRadio.Checked := False;

  Lbl := TNewStaticText.Create(AdditionalTasksPage);
  Lbl.Parent := AdditionalTasksPage.Surface;
  Lbl.Left := ScaleX(18);
  Lbl.Top := OvmsServiceModeRadio.Top + OvmsServiceModeRadio.Height + ScaleY(2);
  Lbl.Width := AdditionalTasksPage.SurfaceWidth - ScaleX(18);
  Lbl.AutoSize := False;
  Lbl.WordWrap := True;
  Lbl.Caption := 'Will stop and reinstall the existing OVMS service.';
  Lbl.Height := ScaleY(26);

  OvmsTerminalModeRadio := TNewRadioButton.Create(AdditionalTasksPage);
  OvmsTerminalModeRadio.Parent := AdditionalTasksPage.Surface;
  OvmsTerminalModeRadio.Left := 0;
  OvmsTerminalModeRadio.Top := Lbl.Top + Lbl.Height + ScaleY(8);
  OvmsTerminalModeRadio.Width := AdditionalTasksPage.SurfaceWidth;
  OvmsTerminalModeRadio.Height := ScaleY(17);
  OvmsTerminalModeRadio.Caption := 'Manual - start ovms in terminal';
  OvmsTerminalModeRadio.Checked := True;

  Lbl := TNewStaticText.Create(AdditionalTasksPage);
  Lbl.Parent := AdditionalTasksPage.Surface;
  Lbl.Left := ScaleX(18);
  Lbl.Top := OvmsTerminalModeRadio.Top + OvmsTerminalModeRadio.Height + ScaleY(2);
  Lbl.Width := AdditionalTasksPage.SurfaceWidth - ScaleX(18);
  Lbl.AutoSize := False;
  Lbl.WordWrap := True;
  Lbl.Caption := 'Run "Start OVMS Server" from Start Windows Menu.';
  Lbl.Height := ScaleY(26);

  // Hidden from the GUI: no Parent is assigned, so this control is never
  // rendered or clickable.
  // To restore the visible GUI checkbox in the future, re-add the Parent,
  // Left, Top, Width, Caption and Enabled assignments and set Checked := False.
  AllowUserWritableServiceLocationCheck := TNewCheckBox.Create(AdditionalTasksPage);
  AllowUserWritableServiceLocationCheck.Checked := True;
  AllowUserWritableServiceLocationCheck.OnClick := @AllowUserWritableServiceLocationCheckClick;
end;

function GetSelectedModelRepositoryPath: String;
begin
  Result := '';
  if Assigned(ModelRepositoryPathEdit) then
    Result := Trim(ModelRepositoryPathEdit.Text);

  if Result = '' then
    Result := GetDefaultModelRepositoryPath;
end;

procedure PersistModelRepositoryPath;
var
  ModelRepositoryPath: String;
  ResultCode: Integer;
  Message: String;
begin
  if not Assigned(ModelRepositoryPathEdit) then
    Exit;

  ModelRepositoryPath := GetSelectedModelRepositoryPath;

  ResultCode := 0;
  Exec('cmd.exe',
    '/C setx OVMS_MODEL_REPOSITORY_PATH "' + ModelRepositoryPath + '"',
    '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  if ResultCode <> 0 then
  begin
    Message :=
      'OVMS could not persist the model repository path to the user environment.' + #13#10 +
      'Path: ' + ModelRepositoryPath + #13#10 +
      'The installation will continue, but you may need to set OVMS_MODEL_REPOSITORY_PATH manually.';
    OvmsMsgBox(Message, mbError, MB_OK);
  end;
end;

function GetOvmsDataDirForRunMode(RunMode: String): String;
begin
  if CompareText(RunMode, 'service') = 0 then
    Result := ExpandConstant('{commonappdata}\OVMS')
  else
    Result := ExpandConstant('{localappdata}\OVMS');
end;

function RunPythonConfigurationForSelectedVariant: Boolean;
var
  Variant: String;
  RunMode: String;
  ModelRepositoryPath: String;
  DataDir: String;
  ResultCode: Integer;
  LogPath: String;
  Message: String;
  ScriptPath: String;
begin
  Result := True;

  Variant := GetSelectedPythonVariant;
  if (Variant = '') then
    exit;

  RunMode := 'user-login';
  if Assigned(OvmsServiceModeRadio) and OvmsServiceModeRadio.Checked then
    RunMode := 'service';

  DataDir := GetOvmsDataDirForRunMode(RunMode);

  ModelRepositoryPath := GetSelectedModelRepositoryPath;

  ScriptPath := ExpandConstant('{app}\scripts\configure-ovms.ps1');
  if not FileExists(ScriptPath) then
  begin
    OvmsMsgBox('The OVMS Python configuration helper script was not installed with the package. Expected path:' + #13#10 + ScriptPath + #13#10#13#10 + 'Rebuild the installer or reinstall the package with the full scripts bundle.', mbError, MB_OK);
    Result := False;
    exit;
  end;

  LogPath := GetSetupLogPath;

  Exec('cmd.exe',
    '/C powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + ScriptPath + '" -InstallDir "' + ExpandConstant('{app}') + '" -DataDir "' + DataDir + '" -ModelRepositoryPath "' + ModelRepositoryPath + '" -PythonVariant "' + Variant + '" -RunMode "' + RunMode + '" -SetupLogPath "' + LogPath + '"',
    '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  if ResultCode = 0 then
  begin
    if Variant = 'none' then
      SaveStringToFile(LogPath,
        '[SETUP] OVMS runtime configuration succeeded. Python support is disabled for this installation.' + #13#10,
        True)
    else
      SaveStringToFile(LogPath,
        '[SETUP] Embedded Python configuration succeeded.' + #13#10,
        True);

    SaveStringToFile(LogPath,
      '[SETUP] Setup log: ' + LogPath + #13#10,
      True);
  end
  else
  begin
    Message := 'OVMS configuration failed for the selected ' + Variant + ' Python mode.' + #13#10 +
      'The detailed output was written to:' + #13#10 + LogPath;
    if not FileExists(LogPath) then
      Message := 'OVMS configuration failed for the selected ' + Variant + ' Python mode.' + #13#10 +
        'No detailed output was captured. Please check the installer log and try again.';
    OvmsMsgBox(Message, mbError, MB_OK);
    Result := False;
  end;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if Assigned(RuntimeSummaryPage) and (CurPageID = RuntimeSummaryPage.ID) then
  begin
    UpdateRuntimePageControls;
  end;
  UpdateUserWritableServiceLocationControl;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;

  if (ExistingInstallPage <> nil) and (CurPageID = ExistingInstallPage.ID) then
  begin
    if RbUninstall.Checked then
    begin
      if not RunExistingUninstaller(ExistingUninstallString) then
      begin
        OvmsMsgBox('The existing installation could not be uninstalled, or uninstallation was canceled.' + #13#10 +
          'Setup will remain open. See the setup log for details:' + #13#10 + GetSetupLogPath,
          mbError, MB_OK);
        Result := False;
        exit;
      end;
      // Hand-off to the existing uninstaller is done; close Setup cleanly.
      // SuppressCancelConfirm tells CancelButtonClick to skip the normal
      // "Setup is not complete. Exit Setup?" confirmation, so the user is
      // not nagged after deliberately choosing to uninstall and exit.
      SuppressCancelConfirm := True;
      WizardForm.Close;
      Result := False;
      exit;
    end;

    // RbRepair.Checked (default): proceed with repair/upgrade as normal.
    Result := True;
  end;

  if (CurPageID = RuntimeSummaryPage.ID) then
  begin
    Result := (not RuntimeServiceRunning) and (not RuntimeProcessRunning);
  end;

end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ServiceScriptPath: String;
  ConfigureScriptPath: String;
  PythonVariant: String;
  ResultCode: Integer;
  RecoveryResultCode: Integer;
  AllowUserWritableLocationSwitch: String;
begin
  if CurStep = ssInstall then
  begin
    // Detect whether this install is going to a different directory than a
    // previously detected existing install. This must be computed here
    // (rather than in NextButtonClick's former wpSelectDir handling) because
    // Inno Setup skips the Select Destination Location page entirely
    // whenever a valid /DIR= command-line value is supplied (the normal
    // case for every silent/automated install), which means
    // NextButtonClick is never called with CurPageID = wpSelectDir in that
    // scenario and the previous detection logic placed there never ran.
    if ExistingInstallDetected and (Length(ExistingInstallDir) > 0) and
       (CompareText(ExistingInstallDir, ExpandConstant('{app}')) <> 0) then
    begin
      // Do not delete the previous installation at directory-selection time.
      // Keep the old install until the replacement is fully installed.
      LegacyInstallMigrationPending := True;
      LegacyInstallDirToMigrate := ExistingInstallDir;
      LegacyUninstallStringToMigrate := ExistingUninstallString;
    end;
  end;

  if CurStep = ssPostInstall then
  begin
    SaveStringToFile(GetSetupLogPath, '[SETUP] Starting post-install stage markers.' + #13#10, True);
    WriteOptionalInstallSelection;

    PersistModelRepositoryPath;

    ResultCode := 0;

    if Assigned(AddOvmsToPathCheck) and AddOvmsToPathCheck.Checked then
    begin
      SaveStringToFile(GetSetupLogPath, '[SETUP] Stage: update PATH environment variable' + #13#10, True);
      Exec('cmd.exe',
        '/C powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\scripts\set-path.ps1') + '" -InstallDir "' + ExpandConstant('{app}') + '" -Action Add -SetupLogPath "' + GetSetupLogPath + '"',
        '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
      if ResultCode <> 0 then
      begin
        OvmsMsgBox('OVMS PATH configuration failed. See the setup log for details: ' + GetSetupLogPath, mbError, MB_OK);
      end;
    end;

    // Python runtime configuration always runs: GetSelectedPythonVariant resolves to
    // 'embedded' or 'none' depending on whether the python_embedded checkbox is selected.
    begin
      SaveStringToFile(GetSetupLogPath, '[SETUP] Stage: configure Python runtime' + #13#10, True);
      RunPythonConfigurationForSelectedVariant;
    end;

    if Assigned(OvmsServiceModeRadio) and OvmsServiceModeRadio.Checked then
    begin
      SaveStringToFile(GetSetupLogPath, '[SETUP] Stage: configure OVMS Windows service' + #13#10, True);
      ServiceScriptPath := ExpandConstant('{app}\scripts\install-service.ps1');
      AllowUserWritableLocationSwitch := '';
      if Assigned(AllowUserWritableServiceLocationCheck) and AllowUserWritableServiceLocationCheck.Checked then
      begin
        AllowUserWritableLocationSwitch := ' -AllowUserWritableServiceLocation';
        SaveStringToFile(GetSetupLogPath,
          '[SETUP] Administrator override enabled for user-writable OVMS install location: ' + ExpandConstant('{app}') + #13#10,
          True);
      end;

      Exec('cmd.exe',
        '/C powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + ServiceScriptPath + '" -InstallDir "' + ExpandConstant('{app}') + '" -DataDir "' + ExpandConstant('{commonappdata}\OVMS') + '"' +
        ' -SetupLogPath "' + GetSetupLogPath + '"' + AllowUserWritableLocationSwitch,
        '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
      if ResultCode <> 0 then
      begin
        SaveStringToFile(GetSetupLogPath, '[SETUP] Service setup failed. Attempting run-mode recovery to user-login.' + #13#10, True);

        PythonVariant := GetSelectedPythonVariant;
        if PythonVariant = '' then
          PythonVariant := 'none';

        ConfigureScriptPath := ExpandConstant('{app}\scripts\configure-ovms.ps1');
        RecoveryResultCode := 1;
        if FileExists(ConfigureScriptPath) then
        begin
          Exec('cmd.exe',
            '/C powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + ConfigureScriptPath + '" -InstallDir "' + ExpandConstant('{app}') + '" -DataDir "' + ExpandConstant('{localappdata}\OVMS') + '" -ModelRepositoryPath "' + GetSelectedModelRepositoryPath + '" -PythonVariant "' + PythonVariant + '" -RunMode "user-login" -SetupLogPath "' + GetSetupLogPath + '"',
            '', SW_HIDE, ewWaitUntilTerminated, RecoveryResultCode);
        end;

        if RecoveryResultCode = 0 then
        begin
          OvmsMsgBox('OVMS service mode was selected, but elevated service setup failed.' + #13#10 +
            'The installer recovered run mode to Manual - start in terminal.' + #13#10 +
            'Details were logged to:' + #13#10 + GetSetupLogPath,
            mbError, MB_OK);
        end
        else
        begin
          OvmsMsgBox('OVMS service mode was selected, but elevated service setup failed.' + #13#10 +
            'Run-mode recovery to Manual mode also failed, so settings may still indicate service mode.' + #13#10 +
            'Please run configure-ovms.ps1 manually with -RunMode user-login.' + #13#10 +
            'Details were logged to:' + #13#10 + GetSetupLogPath,
            mbError, MB_OK);
        end;
      end;
    end;

    if LegacyInstallMigrationPending and (LegacyInstallDirToMigrate <> '') and
       (CompareText(LegacyInstallDirToMigrate, ExpandConstant('{app}')) <> 0) then
    begin
      SaveStringToFile(GetSetupLogPath,
        '[SETUP] Legacy install preserved for controlled migration: ' + LegacyInstallDirToMigrate + #13#10, True);

      if LegacyUninstallStringToMigrate <> '' then
      begin
        OvmsMsgBox(
          'A previous OVMS installation was preserved at:' + #13#10 +
          LegacyInstallDirToMigrate + #13#10#13#10 +
          'The new installation completed successfully.' + #13#10 +
          'To retire only installer-managed files from the old location, run its uninstaller:' + #13#10 +
          LegacyUninstallStringToMigrate,
          mbInformation, MB_OK);
      end
      else
      begin
        OvmsMsgBox(
          'A previous OVMS installation was preserved at:' + #13#10 +
          LegacyInstallDirToMigrate + #13#10#13#10 +
          'The new installation completed successfully.' + #13#10 +
          'No registered old uninstaller was found. If you want to retire the old installation, remove only installer-managed files manually.',
          mbInformation, MB_OK);
      end;
    end;

    SaveStringToFile(GetSetupLogPath, '[SETUP] ==================== OVMS Setup completed successfully ====================' + #13#10, True);
  end;
end;

procedure CancelButtonClick(CurPageID: Integer; var Cancel, Confirm: Boolean);
begin
  // After the "Uninstall existing, then exit" path triggers WizardForm.Close,
  // skip the "Setup is not complete" confirmation prompt.
  if SuppressCancelConfirm then
    Confirm := False;
end;

function RunExistingUninstaller(UninstallString: String): Boolean;
var
  ResultCode: Integer;
begin
  Result := False;
  if UninstallString = '' then
  begin
    SaveStringToFile(GetSetupLogPath, '[SETUP] An existing OpenVINO Model Server install was detected, but its uninstaller could not be found.', True);
    exit;
  end;

  if not Exec('>', UninstallString, '', SW_SHOWNORMAL, ewWaitUntilTerminated, ResultCode) then
  begin
    SaveStringToFile(GetSetupLogPath,
      '[SETUP] Failed to launch the existing uninstaller. Windows error: ' + IntToStr(ResultCode) + #13#10,
      True);
    exit;
  end;
  SaveStringToFile(GetSetupLogPath,
    '[SETUP] Existing uninstaller exited with code ' + IntToStr(ResultCode) + '.' + #13#10,
    True);
  Result := ResultCode = 0;
end;

procedure StopOvmsProcessButtonClick(Sender: TObject);
var
  DestinationPath: String;
  Locator: Variant;
  WmiService: Variant;
  Processes: Variant;
  Process: Variant;
  ProcessPath: String;
  ProcessIndex: Integer;
  StoppedAny: Boolean;
begin
  DestinationPath := ExpandFileName(ExpandConstant('{app}') + '\ovms.exe');
  StoppedAny := False;

  Locator := CreateOleObject('WbemScripting.SWbemLocator');
  WmiService := Locator.ConnectServer('.', 'root\CIMV2');
  Processes := WmiService.ExecQuery('SELECT ExecutablePath FROM Win32_Process WHERE Name = ''ovms.exe''');
  for ProcessIndex := 0 to Processes.Count - 1 do
  begin
    Process := Processes.ItemIndex(ProcessIndex);
    if not VarIsNull(Process.ExecutablePath) then
    begin
      ProcessPath := Process.ExecutablePath;
      if (ProcessPath <> '') and (CompareText(ExpandFileName(ProcessPath), DestinationPath) = 0) then
      begin
        Process.Terminate(0);
        StoppedAny := True;
      end;
    end;
  end;

  UpdateRuntimePageControls;
  if StoppedAny then
    OvmsMsgBox('Matching OVMS processes were stopped.', mbInformation, MB_OK)
  else
    OvmsMsgBox('No matching OVMS processes were found running.', mbInformation, MB_OK);
end;

procedure UpdateOvmsProcessStatus;
begin
  if not Assigned(OvmsProcessStatusLabel) then
    Exit;

  RuntimeProcessRunning := IsOvmsProcessAtDestinationRunning;
  if RuntimeProcessRunning then
  begin
    OvmsProcessStatusLabel.Caption := 'OVMS process from this installation: running';
    if Assigned(StopOvmsProcessButton) then
      StopOvmsProcessButton.Enabled := True;
  end
  else
  begin
    OvmsProcessStatusLabel.Caption := 'OVMS process from this installation: stopped';
    if Assigned(StopOvmsProcessButton) then
      StopOvmsProcessButton.Enabled := False;
  end;
end;

procedure UpdateUserWritableServiceLocationControl;
begin
  if not Assigned(AllowUserWritableServiceLocationCheck) then
    Exit;

  AllowUserWritableServiceLocationCheck.Enabled := True;
end;

procedure AllowUserWritableServiceLocationCheckClick(Sender: TObject);
begin
  if not Assigned(AllowUserWritableServiceLocationCheck) then
    Exit;

  if AllowUserWritableServiceLocationCheck.Checked then
    SaveStringToFile(GetSetupLogPath,
      '[SETUP] Administrator selected the user-writable service-location override.' + #13#10,
      True)
  else
    SaveStringToFile(GetSetupLogPath,
      '[SETUP] Administrator cleared the user-writable service-location override.' + #13#10,
      True);

  WriteOptionalInstallSelection;
end;

procedure UpdateRuntimePageControls;
begin
  UpdateOvmsServiceStatus;
  UpdateOvmsProcessStatus;

  if Assigned(WizardForm) then
  begin
    WizardForm.NextButton.Enabled :=
      (not RuntimeServiceRunning) and
      (not RuntimeProcessRunning);
  end;
end;

