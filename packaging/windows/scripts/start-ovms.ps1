#
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Target of the "Start OVMS Server" Start Menu shortcut. Reads DataDir\settings.json and prepares
# the current PowerShell terminal (sourcing setupvars.ps1) with the ovms.exe start command printed
# for the user to run manually. It never starts the Windows service or launches ovms.exe -- it only
# prepares the terminal and shows the command (see run-ovms.ps1 for an unattended launcher).

param(
    [string]$DataDir = "$env:LOCALAPPDATA\OVMS"
)

$ErrorActionPreference = "Stop"

$settingsPath = Join-Path $DataDir "settings.json"
if (-not (Test-Path $settingsPath) -and $DataDir -eq "$env:LOCALAPPDATA\OVMS") {
    $settingsPath = Join-Path $env:ProgramData "OVMS\settings.json"
}
if (-not (Test-Path $settingsPath)) {
    throw "Settings file not found: $settingsPath"
}

$settings = Get-Content $settingsPath -Raw | ConvertFrom-Json

$ovmsExe = Join-Path $settings.installDir "ovms.exe"
if (-not (Test-Path $ovmsExe)) {
    throw "ovms.exe not found: $ovmsExe"
}

. (Join-Path $PSScriptRoot "ovms-env.ps1") -InstallDir $settings.installDir

$args = @(
    "--rest_port", $settings.restPort,
    "--rest_bind_address", $settings.bindAddress,
    "--config_path", $settings.configPath,
    "--log_level", $settings.logLevel,
    "--log_path", $settings.logPath
)

if ($settings.grpcPort -and [int]$settings.grpcPort -gt 0) {
    $args += @("--port", $settings.grpcPort, "--grpc_bind_address", $settings.bindAddress)
}

$commandText = "ovms " + (($args | ForEach-Object {
    if ($_ -match '^[A-Za-z0-9_./:-]+$') {
        $_
    } else {
        '"' + ($_ -replace '"', '\"') + '"'
    }
}) -join ' ')

$setupVarsPath = Join-Path $settings.installDir "setupvars.ps1"
Set-Location -LiteralPath $settings.installDir
. $setupVarsPath
Write-Host 'OVMS environment configured.'
Write-Host 'You can start ovms with:'
Write-Host "  $commandText"
