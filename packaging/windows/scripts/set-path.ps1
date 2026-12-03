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

# Adds or removes the OVMS install directory (and, in embedded-Python mode, the bundled
# python\ and python\Scripts\ directories) from the current user's persistent PATH environment
# variable. Invoked automatically by OVMSInstaller.iss: with -Action Add during ssPostInstall
# when the "Add OVMS to PATH" task is checked, and with -Action Remove by uninstall-ovms.ps1
# during uninstall cleanup.

param(
    [Parameter(Mandatory = $true)][string]$InstallDir,
    [ValidateSet("Add", "Remove")][string]$Action,
    [string]$SetupLogPath = (Join-Path (Split-Path -Parent $PSScriptRoot) "setup.log")
)

$ErrorActionPreference = "Stop"

function Write-SetupLog {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [Parameter(Mandatory = $true)][string]$LogPath
    )

    if ([string]::IsNullOrWhiteSpace($LogPath)) {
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
    $installDirFull = (Resolve-Path -LiteralPath $InstallDir).Path.TrimEnd("\")
    # <InstallDir>\python only contains a real python.exe (plus Scripts\ console scripts like
    # pip.exe) in embedded-Python mode; in system-Python mode it holds just pyovms.pyd, and in
    # no-Python mode it does not exist at all. PATH only needs to include it so `python`/`pip`
    # can be invoked directly from a terminal when the embedded runtime is installed.
    $pythonHome = Join-Path $installDirFull "python"
    $pythonScripts = Join-Path $pythonHome "Scripts"
    $required = @($installDirFull)
    if ($Action -eq "Add") {
        # Only add pythonHome/Scripts when they actually exist (embedded-Python mode); adding a
        # non-existent/irrelevant path for system/no-Python mode would pollute PATH for no benefit.
        if (Test-Path -LiteralPath $pythonHome) {
            $required += $pythonHome
            $required += $pythonScripts
        }
    } else {
        # Always include them on removal, regardless of whether they currently exist on disk:
        # a prior install may have added them in embedded-Python mode and since switched to
        # system/no-Python (removing the python\ folder) or is being uninstalled entirely, so
        # removal must be unconditional to avoid leaving stale PATH entries behind. The
        # Where-Object filter below is a no-op if these entries were never added.
        $required += $pythonHome
        $required += $pythonScripts
    }

    $target = "User"
    $current = [Environment]::GetEnvironmentVariable("Path", $target)
    $parts = @()
    if (-not [string]::IsNullOrWhiteSpace($current)) {
        $parts = @($current -split ";" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    }

    if ($Action -eq "Add") {
        # Prepend each required entry that isn't already present (case-insensitive,
        # trailing-backslash-insensitive match) so OVMS/Python take precedence over any
        # same-named tools already on PATH, without duplicating entries on repeat installs/repairs.
        foreach ($req in $required) {
            $exists = $false
            foreach ($part in $parts) {
                if ($part.TrimEnd("\") -ieq $req.TrimEnd("\")) {
                    $exists = $true
                    break
                }
            }
            if (-not $exists) {
                $parts = @($req) + $parts
            }
        }
    } else {
        # Strip out every entry that matches one of our required paths, leaving all
        # unrelated user PATH entries untouched.
        $parts = @($parts | Where-Object {
            $candidate = $_.TrimEnd("\")
            -not ($required | Where-Object { $_.TrimEnd("\") -ieq $candidate })
        })
    }

    # Write back the whole per-user PATH in one shot; this is a full overwrite, not an append,
    # so $parts must already contain every entry that should remain.
    [Environment]::SetEnvironmentVariable("Path", ($parts -join ";"), $target)
    Write-SetupLog -Message "[INFO] Updated OVMS PATH for $Action." -LogPath $SetupLogPath
} catch {
    Write-SetupLog -Message "[ERROR] Failed to update OVMS PATH: $($_.Exception.Message)" -LogPath $SetupLogPath
    throw
}
