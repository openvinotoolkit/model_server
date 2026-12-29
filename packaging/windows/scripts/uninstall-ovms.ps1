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
# and -- depending on -RemoveSettings/-RemoveLogs/-RemoveModels (chosen interactively via
# InitializeUninstall's uninstall-options page, or left off entirely for silent uninstalls) --
# optionally deletes settings/state files, the logs/cache directories, and/or the configured
# model repository directory. Each switch is independent and may be combined freely. Each
# cleanup step runs independently so one failure does not block the others.

param(
    [Parameter(Mandatory = $true)][string]$InstallDir,
    [Parameter(Mandatory = $true)][string]$DataDir,
    [switch]$RemoveSettings,
    [switch]$RemoveLogs,
    [switch]$RemoveModels,
    [string]$SetupLogPath = (Join-Path $env:LOCALAPPDATA "Intel\OVMSSetup.log")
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
    if ($Name -eq 'OVMS_DIR' -or $Name -eq 'PYTHONHOME' -or $Name -eq 'ESPEAK_DATA_PATH' -or $Name -eq 'OVMS_MODEL_REPOSITORY_PATH') {
        $normalizedCurrent = [System.IO.Path]::GetFullPath($currentValue).TrimEnd('\')
        $normalizedTarget = [System.IO.Path]::GetFullPath($TargetValue).TrimEnd('\')
        $matches = $normalizedCurrent.Equals($normalizedTarget, [System.StringComparison]::OrdinalIgnoreCase)
    }

    if ($matches) {
        [Environment]::SetEnvironmentVariable($Name, $null, $Scope)
        Write-Host "[INFO] Cleared $Scope $Name because it pointed to this OVMS installation."
    }
}

# Read the configured model repository directory (independent of $DataDir - OVMSInstaller.iss
# always passes an explicit -ModelRepositoryPath to configure-ovms.ps1) before any removal step
# runs, so "Remove downloaded models" below can still find it even after "Remove settings and
# state files" deletes settings.json.
$script:ModelRepositoryPath = $null
$settingsPath = Join-Path $DataDir "settings.json"
if (Test-Path $settingsPath) {
    try {
        $existingSettings = Get-Content $settingsPath -Raw | ConvertFrom-Json
        if (-not [string]::IsNullOrWhiteSpace([string]$existingSettings.modelRepositoryPath)) {
            $script:ModelRepositoryPath = [string]$existingSettings.modelRepositoryPath
        }
    } catch {
        Write-SetupLog -Message "[WARN] Failed to read modelRepositoryPath from settings.json: $($_.Exception.Message)" -LogPath $SetupLogPath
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
        # OVMSInstaller.iss's PersistModelRepositoryPath persists this via `setx` (User scope)
        # on every install but nothing previously reversed it, leaking the value into any
        # later process on the same machine (e.g. unrelated CI test runs). Only clear it when
        # it still points at the model repository configured for *this* installation.
        if ($script:ModelRepositoryPath) {
            Remove-EnvironmentVariableIfMatches -Name 'OVMS_MODEL_REPOSITORY_PATH' -TargetValue $script:ModelRepositoryPath -Scope $scope
        }
    }
}

Invoke-CleanupStep -Name "Remove settings and state files" -Action {
    if ($RemoveSettings) {
        Remove-Item -Force -Path (Join-Path $DataDir "settings.json") -ErrorAction SilentlyContinue
        Remove-Item -Force -Path (Join-Path $DataDir "install.json") -ErrorAction SilentlyContinue
        Remove-Item -Force -Path (Join-Path $DataDir "runtime.json") -ErrorAction SilentlyContinue
        # OVMSInstaller.iss's WriteOptionalInstallSelection always writes this file to the fixed
        # %LOCALAPPDATA%\OVMS path, independent of $DataDir (which is %ProgramData%\OVMS for
        # service-mode installs), so it must be removed separately rather than assumed to live
        # under $DataDir. Left in place, it keeps %LOCALAPPDATA%\OVMS non-empty forever, which
        # prevents "Remove now-empty data directory" below from ever running for user-login
        # installs (where $DataDir is the same %LOCALAPPDATA%\OVMS directory).
        $installOptionsPath = Join-Path $env:LOCALAPPDATA "OVMS\install-options.json"
        Remove-Item -Force -Path $installOptionsPath -ErrorAction SilentlyContinue
    }
}

Invoke-CleanupStep -Name "Remove logs and cache directories" -Action {
    if ($RemoveLogs) {
        foreach ($subdir in @("logs", "diagnostics", "packages", "downloads")) {
            $dir = Join-Path $DataDir $subdir
            if (Test-Path $dir) {
                Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

Invoke-CleanupStep -Name "Remove downloaded models" -Action {
    if ($RemoveModels -and -not [string]::IsNullOrWhiteSpace($script:ModelRepositoryPath)) {
        $fullModelsPath = [System.IO.Path]::GetFullPath($script:ModelRepositoryPath).TrimEnd('\')
        # Safety guard: refuse to delete drive roots (e.g. "C:\" from a misconfigured or
        # corrupted settings.json). A real model repository path always has at least one
        # directory segment below the drive root.
        $isDriveRoot = $fullModelsPath -match '^[A-Za-z]:\\?$'
        if ($isDriveRoot) {
            Write-SetupLog -Message "[WARN] Refusing to remove model repository: '$fullModelsPath' looks like a drive root." -LogPath $SetupLogPath
        } elseif (Test-Path -LiteralPath $fullModelsPath) {
            Remove-Item -LiteralPath $fullModelsPath -Recurse -Force
        }
    }
}

Invoke-CleanupStep -Name "Remove now-empty data directory" -Action {
    # If every applicable switch was passed and nothing remains under $DataDir, remove the
    # (by-then-empty) folder itself too instead of leaving a stray empty "OVMS" directory behind.
    if ((Test-Path $DataDir) -and -not (Get-ChildItem -LiteralPath $DataDir -Force -ErrorAction SilentlyContinue)) {
        Remove-Item -LiteralPath $DataDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if ($script:HadStepFailure) {
    Write-SetupLog -Message "[WARNING] OVMS uninstall cleanup finished with one or more failed steps; see preceding [ERROR] lines." -LogPath $SetupLogPath
} else {
    Write-SetupLog -Message "[INFO] OVMS uninstall cleanup complete." -LogPath $SetupLogPath
}
