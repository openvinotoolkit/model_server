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

# Top-level uninstall cleanup script, run automatically by OVMSInstaller.iss's generated
# uninstaller (see the [UninstallRun] section) right before it removes the program files
# themselves. Stops/removes the OVMS Windows service, removes the install directory from PATH,
# and -- depending on -DataMode (chosen interactively via InitializeUninstall's prompts, or
# defaulted for silent uninstalls) -- optionally deletes the per-user data directory
# (settings/logs/downloads/diagnostics caches, and/or the model repository). Each cleanup step
# runs independently so one failure does not block the others.

param(
    [Parameter(Mandatory = $true)][string]$InstallDir,
    [Parameter(Mandatory = $true)][string]$DataDir,
    [ValidateSet("PreserveAll", "RemoveSettingsKeepModels", "RemoveAll")][string]$DataMode = "PreserveAll",
    [string]$SetupLogPath = (Join-Path $InstallDir "OVMSSetup.log")
)

$ErrorActionPreference = "Stop"
$script:HadStepFailure = $false

function Write-SetupLog {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [Parameter(Mandatory = $true)][string]$LogPath
    )

    if ([string]::IsNullOrWhiteSpace($LogPath)) {
        return
    }

    $logDir = Split-Path -Parent $LogPath
    if (-not [string]::IsNullOrWhiteSpace($logDir) -and -not (Test-Path -LiteralPath $logDir)) {
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    }

    $timestamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$timestamp] [uninstall-ovms.ps1] $Message"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::AppendAllText($LogPath, $line + [Environment]::NewLine, $utf8NoBom)
    Write-Host $line
}

# Each cleanup step is independent and best-effort: a failure in one step (e.g. Windows
# service removal failing on a shared/locked host) must never prevent the remaining steps
# (notably PATH cleanup) from running. Previously the whole script ran under
# $ErrorActionPreference = "Stop" with no isolation, so a single failing step (such as
# uninstall-service.ps1 re-throwing) silently aborted everything after it, including PATH
# removal - see installer_test_gap_analysis.md section 2.5.
function Invoke-CleanupStep {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][scriptblock]$Action
    )

    try {
        & $Action
        Write-SetupLog -Message "[INFO] Cleanup step '$Name' completed." -LogPath $SetupLogPath
    } catch {
        $script:HadStepFailure = $true
        Write-SetupLog -Message "[ERROR] Cleanup step '$Name' failed: $($_.Exception.Message)" -LogPath $SetupLogPath
    }
}

function Remove-EnvironmentVariableIfMatches {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$TargetValue,
        [Parameter(Mandatory = $true)][ValidateSet('User', 'Machine')][string]$Scope
    )

    $currentValue = [Environment]::GetEnvironmentVariable($Name, $Scope)
    if ([string]::IsNullOrWhiteSpace($currentValue)) {
        return
    }

    $matches = $false
    if ($Name -eq 'OVMS_DIR' -or $Name -eq 'PYTHONHOME' -or $Name -eq 'ESPEAK_DATA_PATH') {
        $normalizedCurrent = [System.IO.Path]::GetFullPath($currentValue).TrimEnd('\')
        $normalizedTarget = [System.IO.Path]::GetFullPath($TargetValue).TrimEnd('\')
        $matches = $normalizedCurrent.Equals($normalizedTarget, [System.StringComparison]::OrdinalIgnoreCase)
    }

    if ($matches) {
        [Environment]::SetEnvironmentVariable($Name, $null, $Scope)
        Write-Host "[INFO] Cleared $Scope $Name because it pointed to this OVMS installation."
    }
}

Invoke-CleanupStep -Name "Stop running OVMS process" -Action {
    $runtimePath = Join-Path $DataDir "runtime.json"
    if (Test-Path $runtimePath) {
        $runtime = Get-Content $runtimePath -Raw | ConvertFrom-Json
        if ($runtime.pid) {
            $process = Get-Process -Id ([int]$runtime.pid) -ErrorAction SilentlyContinue
            if ($process -and $process.ProcessName -ieq "ovms") {
                Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            }
        }
        Remove-Item -Force -Path $runtimePath -ErrorAction SilentlyContinue
    }
}

Invoke-CleanupStep -Name "Remove OVMS Windows service" -Action {
    & (Join-Path $PSScriptRoot "uninstall-service.ps1") -SetupLogPath $SetupLogPath
}

Invoke-CleanupStep -Name "Remove OVMS from PATH" -Action {
    & (Join-Path $PSScriptRoot "set-path.ps1") -InstallDir $InstallDir -Action Remove -SetupLogPath $SetupLogPath
}

Invoke-CleanupStep -Name "Clear OVMS environment variables" -Action {
    $installDirFull = [System.IO.Path]::GetFullPath($InstallDir).TrimEnd('\')
    $pythonHome = Join-Path $installDirFull 'python'
    $espeakData = Join-Path $installDirFull 'espeak-ng-data'

    foreach ($scope in @('User', 'Machine')) {
        Remove-EnvironmentVariableIfMatches -Name 'OVMS_DIR' -TargetValue $installDirFull -Scope $scope
        Remove-EnvironmentVariableIfMatches -Name 'PYTHONHOME' -TargetValue $pythonHome -Scope $scope
        Remove-EnvironmentVariableIfMatches -Name 'ESPEAK_DATA_PATH' -TargetValue $espeakData -Scope $scope
    }
}

Invoke-CleanupStep -Name "Apply data mode '$DataMode'" -Action {
    switch ($DataMode) {
        "PreserveAll" {
            # Keep everything under $DataDir.
        }
        "RemoveSettingsKeepModels" {
            Remove-Item -Force -Path (Join-Path $DataDir "settings.json") -ErrorAction SilentlyContinue
            Remove-Item -Force -Path (Join-Path $DataDir "install.json") -ErrorAction SilentlyContinue
            Remove-Item -Force -Path (Join-Path $DataDir "runtime.json") -ErrorAction SilentlyContinue

            $logsDir = Join-Path $DataDir "logs"
            if (Test-Path $logsDir) {
                Remove-Item -LiteralPath $logsDir -Recurse -Force -ErrorAction SilentlyContinue
            }

            $packagesDir = Join-Path $DataDir "packages"
            if (Test-Path $packagesDir) {
                Remove-Item -LiteralPath $packagesDir -Recurse -Force -ErrorAction SilentlyContinue
            }

            $downloadsDir = Join-Path $DataDir "downloads"
            if (Test-Path $downloadsDir) {
                Remove-Item -LiteralPath $downloadsDir -Recurse -Force -ErrorAction SilentlyContinue
            }

            $diagnosticsDir = Join-Path $DataDir "diagnostics"
            if (Test-Path $diagnosticsDir) {
                Remove-Item -LiteralPath $diagnosticsDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        "RemoveAll" {
            if (Test-Path $DataDir) {
                Remove-Item -LiteralPath $DataDir -Recurse -Force
            }
        }
    }
}

if ($script:HadStepFailure) {
    Write-SetupLog -Message "[WARNING] OVMS uninstall cleanup finished with one or more failed steps; see preceding [ERROR] lines." -LogPath $SetupLogPath
} else {
    Write-SetupLog -Message "[INFO] OVMS uninstall cleanup complete." -LogPath $SetupLogPath
}
