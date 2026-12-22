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

# Internal cleanup helper, not a user-facing entry point (no Start Menu shortcut calls it
# directly). Invoked automatically by:
#   - install-service.ps1, to remove an existing service before reinstalling, and to clean up
#     after a failed install.
#   - uninstall-ovms.ps1, as one of the uninstaller's cleanup steps.

param(
    [string]$ServiceName = "ovms",
    [string]$SetupLogPath = (Join-Path (Split-Path -Parent $PSScriptRoot) "setup.log")
)

$ErrorActionPreference = "Stop"

function Write-SetupLog {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Message,
        [Parameter(Mandatory = $true)][string]$LogPath
    )

    if ([string]::IsNullOrWhiteSpace($Message) -or [string]::IsNullOrWhiteSpace($LogPath)) {
        return
    }

    $scriptName = [System.IO.Path]::GetFileName($MyInvocation.ScriptName)
    if ([string]::IsNullOrWhiteSpace($scriptName)) {
        $scriptName = 'unknown-script'
    }

    $logDir = Split-Path -Parent $LogPath
    if (-not [string]::IsNullOrWhiteSpace($logDir) -and -not (Test-Path -LiteralPath $logDir)) {
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    }

    $timestamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$timestamp] [$scriptName] $Message"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::AppendAllText($LogPath, $line + [Environment]::NewLine, $utf8NoBom)
    Write-Host $line
}

try {
    Write-SetupLog -Message "[INFO] Removing existing OVMS service '$ServiceName' if present." -LogPath $SetupLogPath

    $service = Get-Service $ServiceName -ErrorAction SilentlyContinue
    if ($service) {
        if ($service.Status -ne "Stopped") {
            Write-SetupLog -Message "[INFO] Stopping existing OVMS service before deletion." -LogPath $SetupLogPath
            Stop-Service $ServiceName -ErrorAction SilentlyContinue
        }
        $deleteOutput = & sc.exe delete $ServiceName 2>&1
        $deleteExitCode = $LASTEXITCODE
        foreach ($line in $deleteOutput) {
            Write-SetupLog -Message $line.ToString() -LogPath $SetupLogPath
        }
        if ($deleteExitCode -ne 0) {
            if ($deleteExitCode -eq 5) {
                throw "Access denied deleting service '$ServiceName' (sc.exe exit code 5). Run the uninstaller from an elevated Administrator session with permission to manage this service."
            }
            throw "Failed to delete $ServiceName service (sc.exe exit code $deleteExitCode)."
        }
    }

    # sc.exe delete normally removes this entire registry key immediately. However, if
    # the key still exists afterward (for example the service was already missing from
    # the SCM, or a handle held elsewhere - such as an open Services console - deferred
    # the removal), remove the whole key tree here. Only deleting the "Environment"
    # value would leave ImagePath/DisplayName/ObjectName and other service registry
    # values permanently orphaned.
    $serviceRegistryPath = "SYSTEM\CurrentControlSet\Services\$ServiceName"
    $leftoverKey = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($serviceRegistryPath)
    if ($null -ne $leftoverKey) {
        $leftoverKey.Close()
        try {
            [Microsoft.Win32.Registry]::LocalMachine.DeleteSubKeyTree($serviceRegistryPath, $false)
            Write-SetupLog -Message "[INFO] Removed leftover OVMS service registry key." -LogPath $SetupLogPath
        } catch {
            Write-SetupLog -Message "[WARN] Failed to remove leftover OVMS service registry key: $($_.Exception.Message)" -LogPath $SetupLogPath
        }
    }

    Write-SetupLog -Message "[INFO] OVMS service cleanup completed." -LogPath $SetupLogPath
} catch {
    Write-SetupLog -Message "[ERROR] OVMS service cleanup failed: $($_.Exception.Message)" -LogPath $SetupLogPath
    throw
}

