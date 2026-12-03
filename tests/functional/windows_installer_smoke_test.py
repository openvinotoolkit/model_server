# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");

"""Standalone Windows installer smoke tests with a composer-style Markdown report."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

try:
    from tests.functional.utils.ports import probe_port
    from tests.functional import docker_compose_demo_probe as composer
except ImportError:
    from functional.utils.ports import probe_port
    from functional import docker_compose_demo_probe as composer

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "docker_compose_fixtures"
BASE_CASES = ("invalid-mode", "python-none", "system-python", "embedded-python", "components-flag", "service", "repair",
             "uninstall-datamode", "existing-install", "path-management",
             "invalid-components", "python-component-conflict", "invalid-multiinstance", "invalid-dir")
COMPONENTS = (
    "core",
    "python_system",
    "python_embedded",
    "python_none",
    "espeak",
    "npu",
    "gpu",
    "opencv_mp",
    "onnx_frontend",
    "paddle_frontend",
    "tensorflow_frontend",
)
CASES = BASE_CASES + COMPONENTS

# Cases that need exclusive access to shared, non-per-run-isolated installer state for their
# *entire* run, not just around a single install/uninstall call: existing-install and
# invalid-multiinstance read/write the real HKCU\Software\OpenVINO\OVMS registry key across
# multiple install steps, path-management asserts on the real per-user PATH environment variable
# before/after each phase, and repair/uninstall-datamode directly read and write files inside the
# fixed %LOCALAPPDATA%\OVMS data directory (not an isolated one) throughout multiple phases. These
# cases run one at a time, serialized against everything else, via _SHARED_STATE_LOCK.
EXCLUSIVE_CASES = frozenset({
    "existing-install", "invalid-multiinstance", "path-management", "repair", "uninstall-datamode",
})

# Every installer/uninstaller invocation -- even an isolated /MULTIINSTANCE=1 one -- unconditionally
# writes the shared per-user %LOCALAPPDATA%\OVMS\install-options.json file (OVMSInstaller.iss's
# WriteOptionalInstallSelection has no /MULTIINSTANCE guard) and mutates the real per-user PATH
# environment variable (set-path.ps1 runs on every install/uninstall, also unguarded). Running two
# installer/uninstaller processes at the same moment would race on that shared file/PATH string.
# This lock serializes only those brief install/uninstall invocations (and, for EXCLUSIVE_CASES,
# the whole case body); starting ovms.exe, waiting for readiness, and running inference requests
# against isolated ports/install dirs runs unlocked and can safely overlap across cases. It is
# reentrant so EXCLUSIVE_CASES can hold it for their whole body while still calling helpers
# (install_component, uninstall) that also acquire it internally.
_SHARED_STATE_LOCK = threading.RLock()

COMPONENT_ARTIFACTS = {
    "core": (
        "ovms.exe",
        "openvino.dll",
        "openvino_genai.dll",
        "openvino_gguf_frontend.dll",
        "openvino_ir_frontend.dll",
        "libovmspython.dll",
    ),
    "python_system": ("python\\pyovms.pyd",),
    "python_embedded": ("python\\python.exe", "python\\pyovms.pyd"),
    "python_none": (),
    "espeak": ("espeak-ng.dll", "espeak-ng-data"),
    "npu": (
        "openvino_intel_npu_compiler.dll",
        "openvino_intel_npu_compiler_loader.dll",
        "openvino_intel_npu_plugin.dll",
        "openvino_intel_npu_vm_runtime.dll",
    ),
    "gpu": ("openvino_intel_gpu_plugin.dll",),
    "opencv_mp": (
        "opencv_world4140.dll",
        "ovms_opencv_calculators.dll",
        "ovms_opencv_image_decoder.dll",
    ),
    "onnx_frontend": ("openvino_onnx_frontend.dll",),
    "paddle_frontend": ("openvino_paddle_frontend.dll",),
    "tensorflow_frontend": (
        "openvino_tensorflow_frontend.dll",
        "openvino_tensorflow_lite_frontend.dll",
    ),
}


def free_port() -> int:
    port = probe_port(0, "127.0.0.1")
    if port is None:
        raise RuntimeError("could not find a free loopback port")
    return port


def run(command: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", check=False, timeout=timeout)


def resolve_llm_path() -> Path:
    raw_path = Path(os.environ.get("TEST_LLM_PATH") or ROOT / "src" / "test" / "llm_testing")
    try:
        return raw_path.resolve()
    except OSError as error:
        raise RuntimeError(
            f"could not resolve LLM fixture directory {raw_path}: {error}. This usually means "
            "c:\\opt\\llm_testing is a stale or looping symlink on this machine/CI worker; "
            "remove c:\\opt\\llm_testing and re-run windows_prepare_llm_models.bat to "
            "re-download the models fresh.") from error


def find_installer(path: Path) -> Path:
    installer = path.resolve()
    if not installer.is_file():
        raise RuntimeError(f"installer not found: {installer}")
    return installer


def python314_candidates() -> list[Path]:
    # Keep this candidate list in sync with DetectSystemPythonPath in
    # OVMSInstaller.iss and the $pythonCandidates list in configure-ovms.ps1,
    # so this pre-check reflects exactly what the installer itself will find.
    # Note: SystemDrive is "C:" with no trailing separator, and Path("C:") / "opt"
    # resolves to the drive-relative path "C:opt" rather than "C:\opt", so a
    # backslash must be appended before joining further path segments.
    system_drive = os.environ.get("SystemDrive", r"C:") + "\\"
    return [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Python314" / "python.exe",
        Path(os.environ.get("ProgramW6432", r"C:\Program Files")) / "Python314" / "python.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python314" / "python.exe",
        Path(system_drive) / "opt" / "Python314" / "python.exe",
    ]


def discover_python314() -> Path | None:
    candidates = python314_candidates()
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def python314_not_found_summary() -> str:
    checked = ', '.join(str(candidate) for candidate in python314_candidates())
    return f"Python 3.14 not found (checked: {checked})"


def wait_ready(url: str, process: subprocess.Popen, timeout: int = 45) -> None:
    deadline = time.monotonic() + timeout
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"OVMS exited before readiness; exit={process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if 200 <= response.status < 500:
                    return
        except Exception as error:
            last_error = str(error)
        time.sleep(1)
    raise RuntimeError(f"OVMS readiness timeout: {last_error}")


def wait_model_ready(base_url: str, model: str, process: subprocess.Popen, timeout: int = 90) -> None:
    deadline = time.monotonic() + timeout
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"OVMS exited before {model} readiness; exit={process.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v2/models/{model}/ready", timeout=2) as response:
                if 200 <= response.status < 500:
                    return
        except Exception as error:
            last_error = str(error)
        time.sleep(1)
    raise RuntimeError(f"OVMS {model} model readiness timeout: {last_error}")


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def wait_service_ready(url: str, timeout: int = 45) -> None:
    deadline = time.monotonic() + timeout
    last_error = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if 200 <= response.status < 500:
                    return
        except Exception as error:
            last_error = str(error)
        time.sleep(1)
    raise RuntimeError(f"OVMS service readiness timeout: {last_error}")


def get_service_status(service_name: str) -> str:
    result = run(["powershell.exe", "-NoProfile", "-Command",
                  f"(Get-Service -Name '{service_name}' -ErrorAction SilentlyContinue).Status"], timeout=30)
    return result.stdout.strip()


def get_user_path() -> str:
    """Reads the persisted per-user PATH environment variable straight from the registry via a
    fresh PowerShell process, rather than os.environ, since set-path.ps1 persists its changes
    via [Environment]::SetEnvironmentVariable and this Python process's own os.environ snapshot
    never reflects changes made by other processes after it started."""
    result = run(["powershell.exe", "-NoProfile", "-Command",
                  "[Environment]::GetEnvironmentVariable('Path', 'User')"], timeout=30)
    return result.stdout.strip()


def set_user_path(value: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as handle:
        handle.write(value)
        temp_path = handle.name
    try:
        run(["powershell.exe", "-NoProfile", "-Command",
             f"[Environment]::SetEnvironmentVariable('Path', (Get-Content -Raw -LiteralPath '{temp_path}'), "
             "'User')"], timeout=30)
    finally:
        Path(temp_path).unlink(missing_ok=True)


def get_registered_install_dir() -> str:
    result = run(["powershell.exe", "-NoProfile", "-Command",
                  "(Get-ItemProperty -Path 'HKCU:\\Software\\OpenVINO\\OVMS' "
                  "-ErrorAction SilentlyContinue).InstallDir"], timeout=30)
    return result.stdout.strip()


def restore_registered_install_dir(value: str) -> None:
    """Emergency-restore helper, used only by invalid_multiinstance_check as a safety net: if the
    /MULTIINSTANCE command-line validation in OVMSInstaller.iss ever regresses and an isolated
    test install overwrites a real registered install's InstallDir, this restores the previous
    value (or removes the whole registry key if there was no previously-registered install)."""
    if value:
        run(["powershell.exe", "-NoProfile", "-Command",
             "New-ItemProperty -Path 'HKCU:\\Software\\OpenVINO\\OVMS' -Name InstallDir "
             f"-PropertyType String -Value '{value}' -Force | Out-Null"], timeout=30)
    else:
        run(["powershell.exe", "-NoProfile", "-Command",
             "Remove-Item -Path 'HKCU:\\Software\\OpenVINO\\OVMS' -Recurse -Force "
             "-ErrorAction SilentlyContinue"], timeout=30)


_OVMS_REGISTRY_SUBKEY = r"Software\OpenVINO\OVMS"
_OVMS_UNINSTALL_SUBKEY = (
    r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{9F35B167-C72A-4E1D-93E9-448CE4AE5270}_is1"
)


def backup_registry_key(subkey: str = _OVMS_REGISTRY_SUBKEY) -> dict[str, tuple[object, int]] | None:
    """Snapshots every value (and its registry type) under HKCU\\<subkey>, or returns None if the
    key does not exist. Used to fully preserve a real managed install's registry state (e.g. the
    custom Software\\OpenVINO\\OVMS key, or Inno Setup's auto-generated Add/Remove Programs
    Uninstall\\{AppId}_is1 key, which also carries non-string DWORD values like NoModify/
    EstimatedSize) across a test that needs the key to be temporarily absent/overwritten."""
    import winreg  # pylint: disable=import-outside-toplevel,import-error  # Windows-only module
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
            values: dict[str, tuple[object, int]] = {}
            index = 0
            while True:
                try:
                    name, data, value_type = winreg.EnumValue(key, index)
                except OSError:
                    break
                values[name] = (data, value_type)
                index += 1
            return values
    except FileNotFoundError:
        return None


def restore_registry_key(subkey: str, values: dict[str, tuple[object, int]] | None) -> None:
    """Deletes HKCU\\<subkey> if present, then recreates it with exactly the values/types captured
    by a prior backup_registry_key() call, or leaves it absent if values is None. Pairs with
    backup_registry_key() to make a real managed install's registry state survive a test that
    needs the key temporarily cleared or overwritten."""
    import winreg  # pylint: disable=import-outside-toplevel,import-error  # Windows-only module
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, subkey)
    except FileNotFoundError:
        pass
    if values is None:
        return
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, subkey) as key:
        for name, (data, value_type) in values.items():
            winreg.SetValueEx(key, name, 0, value_type, data)



def clean_stale_ovms_installer_path_entries() -> list[str]:
    """Removes any leftover PATH entries under this test suite's own TEMP\\ovms-installer-*
    work-root prefix, left behind by a *previous* run of this script. This is pollution-prevention
    only: because set-path.ps1 -Action Remove is not actually being persisted by the real
    uninstaller right now (see path_management_check's docstring / installer_test_gap_analysis.md),
    every past run that exercised an install here has permanently added 3 PATH entries that were
    never cleaned up. Without this, repeated runs (e.g. in CI) would make the per-user PATH grow
    without bound. This only ever touches entries under this script's own temp-dir prefix, so it
    cannot remove a real/manual install's PATH entries (those live under whatever /DIR the user or
    CI chose, e.g. C:\\OVMS1, never under %TEMP%\\ovms-installer-*)."""
    stale_prefix = str(Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "ovms-installer-").lower()
    parts = [p for p in get_user_path().split(";") if p]
    stale = [p for p in parts if p.rstrip("\\").lower().startswith(stale_prefix)]
    if stale:
        kept = [p for p in parts if p not in stale]
        set_user_path(";".join(kept))
    return stale


def service_lifecycle_check(installer: Path, work_root: Path) -> str:
    """End-to-end Windows service lifecycle check (install-service.ps1 / uninstall-service.ps1)
    using a unique service name, %ProgramData% data directory, and REST/gRPC ports per run.
    This isolation is required so the test can run safely even when multiple Jenkins PR builds
    share the same Windows CI host concurrently: the production installer always uses the fixed
    service name "ovms" and a fixed %ProgramData%\\OVMS data directory, which would collide if
    two concurrent jobs both tried to install/uninstall the real service on the same host."""
    suffix = uuid.uuid4().hex[:8]
    service_name = f"ovms-smoke-{suffix}"
    program_data = Path(os.environ.get("ProgramData", r"C:\ProgramData"))
    data_dir = program_data / f"OVMS-smoke-{suffix}"
    # The Windows service account requires a non-user-writable install location, so
    # Test-ProtectedServiceLocation rejects installs under %TEMP% (used by every other
    # MULTIINSTANCE case here). Install the package payload under %ProgramData% instead.
    install_work_root = program_data / f"OVMS-smoke-{suffix}-bin"
    install_work_root.mkdir(parents=True, exist_ok=True)

    install_dir = install_component(installer, install_work_root, "none", "core,python_none", ("ovms.exe",))
    try:
        rest_port = free_port()
        grpc_port = free_port()
        while grpc_port == rest_port:
            grpc_port = free_port()

        log_path = work_root / "service_setup.log"
        scripts_dir = install_dir / "scripts"

        configure_result = run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(scripts_dir / "configure-ovms.ps1"),
            "-InstallDir", str(install_dir), "-DataDir", str(data_dir),
            "-RunMode", "service", "-ServiceName", service_name,
            "-RestPort", str(rest_port), "-GrpcPort", str(grpc_port),
            "-PythonVariant", "none", "-SetupLogPath", str(log_path),
        ])
        if configure_result.returncode:
            raise RuntimeError(f"configure-ovms.ps1 failed: {configure_result.stdout[-2000:]}")

        install_result = run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(scripts_dir / "install-service.ps1"),
            "-InstallDir", str(install_dir), "-DataDir", str(data_dir),
            "-ServiceName", service_name, "-SetupLogPath", str(log_path),
            "-AllowUserWritableServiceLocation",
        ])
        if install_result.returncode:
            raise RuntimeError(f"install-service.ps1 failed: {install_result.stdout[-2000:]}\n"
                              f"setup log tail:\n{read_text(log_path) if log_path.is_file() else ''}")

        status = get_service_status(service_name)
        if status != "Running":
            raise RuntimeError(f"service '{service_name}' status after install was '{status}', expected 'Running'")

        wait_service_ready(f"http://127.0.0.1:{rest_port}/v2")

        uninstall_result = run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(scripts_dir / "uninstall-service.ps1"),
            "-ServiceName", service_name, "-SetupLogPath", str(log_path),
        ])
        if uninstall_result.returncode:
            raise RuntimeError(f"uninstall-service.ps1 failed: {uninstall_result.stdout[-2000:]}")

        status_after_removal = get_service_status(service_name)
        if status_after_removal:
            raise RuntimeError(f"service '{service_name}' still present after uninstall-service.ps1 "
                              f"(status={status_after_removal!r})")

        return (f"Service '{service_name}' installed, served /v2 on REST {rest_port}, and was "
                f"cleanly uninstalled (isolated DataDir {data_dir})")
    finally:
        run(["powershell.exe", "-NoProfile", "-Command",
             f"Stop-Service -Name '{service_name}' -ErrorAction SilentlyContinue; "
             f"sc.exe delete '{service_name}' | Out-Null"], timeout=30)
        shutil.rmtree(data_dir, ignore_errors=True)
        uninstall(install_dir)
        shutil.rmtree(install_work_root, ignore_errors=True)


def repair_flow_check(installer: Path, work_root: Path) -> str:
    """End-to-end repair-package.ps1 check. Installs a package with several optional
    components, then simulates exactly what a real repair encounters: a component
    deselected via install-options.json (mirroring WriteOptionalInstallSelection), a
    required file that went missing, a stale leftover file from a previous package, and
    missing settings.json/config.json. Verifies repair-package.ps1 restores the missing
    file from the package source (mirroring OVMSInstaller.iss's CurStepChanged, which
    invokes repair-package.ps1 with -PackageSource "{app}" immediately after Inno Setup
    re-extracts the full payload), removes the stale file and the deselected-component
    artifacts, and regenerates the missing configuration files."""
    components = "core,python_embedded,opencv_mp,onnx_frontend,paddle_frontend"
    artifacts = ("ovms.exe", "python\\python.exe", "python\\pyovms.pyd", "opencv_world4140.dll",
                "openvino_onnx_frontend.dll", "openvino_paddle_frontend.dll")
    install_dir = install_component(installer, work_root, "embedded", components, artifacts)
    try:
        data_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "OVMS"
        options_path = data_dir / "install-options.json"
        if not options_path.is_file():
            raise RuntimeError(f"missing install-options.json after install: {options_path}")

        # Snapshot the freshly-installed, fully-populated package payload. This mirrors what
        # repair-package.ps1 sees as -PackageSource in the real installer-driven repair flow,
        # letting us simulate missing/stale files against a known-good reference without a
        # second full installer run.
        package_source = work_root / "package_source"
        shutil.copytree(install_dir, package_source)

        # Simulate the user re-running the installer and deselecting onnx_frontend and
        # paddle_frontend: overwrite install-options.json the same way
        # WriteOptionalInstallSelection would, keeping opencv_mp/python_embedded selected.
        options = json.loads(options_path.read_text(encoding="utf-8"))
        options["openvino_frontends"]["onnx"] = False
        options["openvino_frontends"]["paddle"] = False
        options_path.write_text(json.dumps(options), encoding="utf-8")

        # Simulate corruption: a required, still-selected file goes missing...
        missing_file = install_dir / "opencv_world4140.dll"
        missing_file.unlink()
        # ...and a stale leftover file from a previous package version is left behind.
        stale_file = install_dir / "stale_leftover_file.dll"
        stale_file.write_bytes(b"stale")

        # settings.json/models/config.json are normally created by configure-ovms.ps1 during
        # install; delete them to verify repair-package.ps1 regenerates them when missing.
        settings_path = data_dir / "settings.json"
        config_path = data_dir / "models" / "config.json"
        settings_path.unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)

        scripts_dir = install_dir / "scripts"
        repair_result = run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(scripts_dir / "repair-package.ps1"),
            "-InstallDir", str(install_dir), "-DataDir", str(data_dir),
            "-PackageSource", str(package_source),
        ])
        if repair_result.returncode:
            raise RuntimeError(f"repair-package.ps1 failed: {repair_result.stdout[-3000:]}")

        onnx_dll = install_dir / "openvino_onnx_frontend.dll"
        paddle_dll = install_dir / "openvino_paddle_frontend.dll"
        if onnx_dll.exists():
            raise RuntimeError("repair did not remove deselected onnx_frontend artifact")
        if paddle_dll.exists():
            raise RuntimeError("repair did not remove deselected paddle_frontend artifact")

        if stale_file.exists():
            raise RuntimeError("repair did not remove stale leftover file")

        if not missing_file.is_file():
            raise RuntimeError("repair did not restore the missing opencv_world4140.dll from the package source")

        python_exe = install_dir / "python" / "python.exe"
        pyovms = install_dir / "python" / "pyovms.pyd"
        if not python_exe.is_file() or not pyovms.is_file():
            raise RuntimeError("repair unexpectedly removed still-selected python_embedded artifacts")

        if not settings_path.is_file():
            raise RuntimeError("repair did not regenerate missing settings.json")
        if not config_path.is_file():
            raise RuntimeError("repair did not regenerate missing models/config.json")

        version_result = run([str(install_dir / "ovms.exe"), "--version"], timeout=30)
        if version_result.returncode:
            raise RuntimeError(f"ovms.exe --version failed after repair: {version_result.stdout[-2000:]}")

        return ("Repair restored a missing file, removed a stale file and two deselected-component "
                "artifacts, regenerated settings.json/config.json, and ovms.exe --version succeeded")
    finally:
        uninstall(install_dir)


def uninstall_datamode_check(installer: Path, work_root: Path) -> str:
    """End-to-end uninstall-ovms.ps1 -DataMode check. Installs once, then exercises both
    non-default data modes against real file-system state (not just "the directory eventually
    disappears", which is all the generic uninstall() helper verifies): RemoveSettingsKeepModels
    must remove settings/install/runtime state and the logs/packages/downloads/diagnostics
    caches while preserving the models directory (including models/config.json), and RemoveAll
    must remove the entire data directory."""
    install_dir = install_component(installer, work_root, "none", "core,python_none", ("ovms.exe",))
    data_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "OVMS"
    marker_path = data_dir / "models" / "retained-model-marker.txt"
    try:
        if not (data_dir / "settings.json").is_file():
            raise RuntimeError(f"missing settings.json after install: {data_dir / 'settings.json'}")
        if not (data_dir / "install.json").is_file():
            raise RuntimeError(f"missing install.json after install: {data_dir / 'install.json'}")
        config_path = data_dir / "models" / "config.json"
        if not config_path.is_file():
            raise RuntimeError(f"missing models/config.json after install: {config_path}")

        # --- Phase 1: simulate accumulated runtime/cache state, then RemoveSettingsKeepModels ---
        (data_dir / "runtime.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
        for subdir in ("logs", "packages", "downloads", "diagnostics"):
            cache_dir = data_dir / subdir
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "marker.txt").write_text("marker", encoding="utf-8")
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text("retained model", encoding="utf-8")

        scripts_dir = install_dir / "scripts"
        keep_models_result = run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(scripts_dir / "uninstall-ovms.ps1"),
            "-InstallDir", str(install_dir), "-DataDir", str(data_dir),
            "-DataMode", "RemoveSettingsKeepModels",
        ])
        if keep_models_result.returncode:
            raise RuntimeError("uninstall-ovms.ps1 -DataMode RemoveSettingsKeepModels failed: "
                              f"{keep_models_result.stdout[-2000:]}")

        for name in ("settings.json", "install.json", "runtime.json"):
            if (data_dir / name).exists():
                raise RuntimeError(f"RemoveSettingsKeepModels did not remove {name}")
        for subdir in ("logs", "packages", "downloads", "diagnostics"):
            if (data_dir / subdir).exists():
                raise RuntimeError(f"RemoveSettingsKeepModels did not remove the {subdir} directory")
        if not marker_path.is_file():
            raise RuntimeError("RemoveSettingsKeepModels unexpectedly removed retained model content")
        if not config_path.is_file():
            raise RuntimeError("RemoveSettingsKeepModels unexpectedly removed models/config.json")

        # --- Phase 2: regenerate config, then RemoveAll ---
        # -SetupLogPath must be passed explicitly: configure-ovms.ps1's default value for it is
        # an expression that references $PSScriptRoot, and Windows PowerShell 5.1 leaves
        # $PSScriptRoot unavailable while binding default values for a script invoked directly
        # as a fresh top-level process (as opposed to a nested "&" call from within another
        # running script), causing that default expression to fail outright.
        configure_log = work_root / "configure_phase2.log"
        configure_result = run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(scripts_dir / "configure-ovms.ps1"),
            "-InstallDir", str(install_dir), "-DataDir", str(data_dir), "-PythonVariant", "none",
            "-SetupLogPath", str(configure_log),
        ])
        if configure_result.returncode:
            raise RuntimeError("configure-ovms.ps1 failed while regenerating config for phase 2: "
                              f"{configure_result.stdout[-2000:]}")
        if not (data_dir / "settings.json").is_file():
            raise RuntimeError("configure-ovms.ps1 did not regenerate settings.json for phase 2")

        remove_all_result = run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(scripts_dir / "uninstall-ovms.ps1"),
            "-InstallDir", str(install_dir), "-DataDir", str(data_dir),
            "-DataMode", "RemoveAll",
        ])
        if remove_all_result.returncode:
            raise RuntimeError(f"uninstall-ovms.ps1 -DataMode RemoveAll failed: {remove_all_result.stdout[-2000:]}")

        if data_dir.exists():
            raise RuntimeError(f"RemoveAll did not remove the data directory: {data_dir}")

        return ("RemoveSettingsKeepModels removed settings/install/runtime state and the logs/packages/"
                "downloads/diagnostics caches while preserving models/config.json, and RemoveAll removed "
                "the entire data directory")
    finally:
        uninstall(install_dir)
        # Best-effort cleanup in case an assertion failed before a later phase could tidy up,
        # so a failing run does not leave synthetic fixture state in the shared data directory.
        for subdir in ("logs", "packages", "downloads", "diagnostics"):
            shutil.rmtree(data_dir / subdir, ignore_errors=True)
        for name in ("settings.json", "install.json", "runtime.json"):
            (data_dir / name).unlink(missing_ok=True)
        marker_path.unlink(missing_ok=True)


def path_management_check(installer: Path, work_root: Path) -> str:
    """Verifies set-path.ps1's real end-to-end effect for a normal install/uninstall cycle.
    OVMSInstaller.iss's CurStepChanged always invokes set-path.ps1 -Action Add after a
    successful install (AddOvmsToPathCheck defaults to checked, with no /MULTIINSTANCE guard
    on that step), and the generated uninstaller's [UninstallRun] entry (uninstall-ovms.ps1)
    always invokes set-path.ps1 -Action Remove. This has been happening on every install/
    uninstall cycle in this suite all along; this case is the first to actually assert on it,
    against the real persisted per-user PATH environment variable."""
    clean_stale_ovms_installer_path_entries()
    components = "core,python_embedded"
    artifacts = ("ovms.exe", "python\\python.exe")
    install_dir = install_component(installer, work_root, "embedded", components, artifacts)
    expected_entries = (
        str(install_dir).rstrip("\\"),
        str(install_dir / "python").rstrip("\\"),
        str(install_dir / "python" / "Scripts").rstrip("\\"),
    )
    uninstalled = False
    try:
        parts_after_install = [p.rstrip("\\") for p in get_user_path().split(";") if p]
        lowered_after_install = [p.lower() for p in parts_after_install]
        missing = [entry for entry in expected_entries if entry.lower() not in lowered_after_install]
        if missing:
            raise RuntimeError(f"PATH was not updated with the expected entries after install: {missing}")

        uninstall(install_dir)
        uninstalled = True

        parts_after_uninstall = [p.rstrip("\\") for p in get_user_path().split(";") if p]
        lowered_after_uninstall = [p.lower() for p in parts_after_uninstall]
        leftover = [entry for entry in expected_entries if entry.lower() in lowered_after_uninstall]
        if leftover:
            raise RuntimeError(f"PATH still contains entries after uninstall: {leftover}")

        return ("PATH gained the install dir and python/python\\Scripts entries after install, and "
                "all of them were removed again after uninstall")
    finally:
        if not uninstalled:
            uninstall(install_dir)
        # Safety net: never leave this test's own PATH entries behind on the real machine, even
        # if an assertion above failed before the normal uninstall cycle could clean them up.
        # Matched by prefix (not exact equality) against install_dir so this still catches the
        # entries even if set-path.ps1 recorded them in a slightly different form (e.g. a
        # different Resolve-Path normalization) than this function's own expected_entries.
        install_dir_prefix = str(install_dir).rstrip("\\").lower()
        final_parts = [p for p in get_user_path().split(";") if p]
        if any(p.rstrip("\\").lower().startswith(install_dir_prefix) for p in final_parts):
            cleaned = [p for p in final_parts if not p.rstrip("\\").lower().startswith(install_dir_prefix)]
            set_user_path(";".join(cleaned))


def existing_install_legacy_migration_check(installer: Path, work_root: Path) -> str:
    """Existing-install detection and legacy-migration check, run without /MULTIINSTANCE so the
    installer's real fixed AppId/registry-based detection (QueryExistingManagedInstall) applies.
    Installs once to one /DIR, then installs again to a different /DIR: this must be silently
    detected as an existing install (RbRepair defaults to checked, so it proceeds as a repair/
    upgrade rather than blocking) and, because the destination changed, must preserve the first
    install on disk rather than deleting it (LegacyInstallMigrationPending in CurStepChanged),
    while the registry's InstallDir is updated to point at the new location.

    If a real managed OVMS install is already registered on this machine (e.g. a developer's own
    install, or a leftover from a previous local run), its full registry state is snapshotted —
    both the custom Software\\OpenVINO\\OVMS key (InstallDir, DataDir, Version, ...) and Inno
    Setup's auto-generated Add/Remove Programs Uninstall\\{AppId}_is1 key (UninstallString and
    friends), since this test's own synthetic installs/uninstalls overwrite and ultimately delete
    both keys for real — and both keys are cleared so the installer's own existing-install
    detection has a clean slate to exercise for real, instead of this case being skipped. Both
    keys' real state are always restored in the finally block below, after this test's own
    throwaway installs have uninstalled and cleaned up after themselves."""
    real_install_registry = backup_registry_key(_OVMS_REGISTRY_SUBKEY)
    real_uninstall_registry = backup_registry_key(_OVMS_UNINSTALL_SUBKEY)

    install_dir_a = work_root / "legacy_install_a"
    install_dir_b = work_root / "legacy_install_b"
    log_a = work_root / "install_a.log"
    log_b = work_root / "install_b.log"

    def install_non_multiinstance(install_dir: Path, log_path: Path) -> None:
        command = [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
                  f"/DIR={install_dir}", f"/LOG={log_path}",
                  "/COMPONENTS=core,python_none", "/PYTHONMODE=none"]
        result = run(command)
        if result.returncode:
            raise RuntimeError(f"installer exit={result.returncode}; {result.stdout[-2000:]}")

    try:
        if real_install_registry is not None:
            restore_registry_key(_OVMS_REGISTRY_SUBKEY, None)
        if real_uninstall_registry is not None:
            restore_registry_key(_OVMS_UNINSTALL_SUBKEY, None)

        install_non_multiinstance(install_dir_a, log_a)

        registered_after_a = get_registered_install_dir()
        if not registered_after_a or Path(registered_after_a).resolve() != install_dir_a.resolve():
            raise RuntimeError(f"registry InstallDir after first install was {registered_after_a!r}, "
                              f"expected {install_dir_a}")
        if not (install_dir_a / "ovms.exe").is_file():
            raise RuntimeError(f"first install did not produce ovms.exe at {install_dir_a}")

        install_non_multiinstance(install_dir_b, log_b)

        registered_after_b = get_registered_install_dir()
        if not registered_after_b or Path(registered_after_b).resolve() != install_dir_b.resolve():
            raise RuntimeError(f"registry InstallDir after second install was {registered_after_b!r}, "
                              f"expected {install_dir_b}")

        if not (install_dir_a / "ovms.exe").is_file():
            raise RuntimeError("legacy install directory was removed/corrupted instead of being preserved")

        # Legacy install preserved for controlled migration
        log_candidates = [log_b, installer.parent / "OVMSSetup.log"]
        log_text = "\n".join(read_text(candidate) for candidate in log_candidates if candidate.is_file())
        if "Legacy install preserved for controlled migration" not in log_text:
            raise RuntimeError("second install's setup log did not record legacy-install migration preservation")
        if str(install_dir_a) not in log_text:
            raise RuntimeError("legacy-migration log entry did not reference the first install's directory")

        if not (install_dir_b / "ovms.exe").is_file():
            raise RuntimeError(f"second install did not produce ovms.exe at {install_dir_b}")
        ready_summary = start_and_check(install_dir_b)

        summary = (f"First install registered at {install_dir_a}; second install to a different /DIR was "
                  f"detected as an existing install, preserved it on disk (logged), re-registered at "
                  f"{install_dir_b}, and {ready_summary}")
        if real_install_registry is not None or real_uninstall_registry is not None:
            summary += ("; the real pre-existing managed install's registry state (both the custom "
                       "OVMS key and the Add/Remove Programs uninstall key) was backed up, "
                       "temporarily cleared for this test, and is restored below")
        return summary
    finally:
        # Uninstall the currently-registered install (install_dir_b) first via its own generated
        # uninstaller: it is the only one whose Inno Setup "uninsdeletekey" entries still match
        # the live HKCU registry state, so it is the one that can safely clean up the shared
        # registry keys. install_dir_a's own uninstaller is deliberately not invoked here: running
        # it after install_dir_b has taken over the shared registry keys could delete those keys
        # out of order and corrupt install_dir_b's registered state.
        if (install_dir_b / "unins000.exe").is_file():
            uninstall(install_dir_b)
        else:
            shutil.rmtree(install_dir_b, ignore_errors=True)
        # install_dir_a was deliberately preserved on disk by the installer's legacy-migration
        # logic; this test created it as disposable fixture data, so remove its PATH entries
        # directly (set-path.ps1 only touches the PATH env var, so this is safe to run in any
        # order) and then delete the directory, rather than running its own uninstaller.
        # -SetupLogPath is passed explicitly: set-path.ps1's default value for it depends on
        # $PSScriptRoot, which Windows PowerShell 5.1 leaves unavailable while binding default
        # values for a script invoked directly as a fresh top-level process (unlike a nested
        # "&" call from within another already-running script), causing the default to fail.
        set_path_script = install_dir_a / "scripts" / "set-path.ps1"
        if set_path_script.is_file():
            run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                 "-File", str(set_path_script), "-InstallDir", str(install_dir_a), "-Action", "Remove",
                 "-SetupLogPath", str(work_root / "legacy_cleanup_set_path.log")], timeout=30)
        shutil.rmtree(install_dir_a, ignore_errors=True)
        # Always restore the real pre-existing managed install's registry state last, after this
        # test's own installs have been fully uninstalled/cleaned up above. Both keys must be
        # restored: install_dir_b's own uninstaller (run above) deletes both the custom OVMS key
        # and, via Inno's own built-in Add/Remove Programs cleanup, the Uninstall\{AppId}_is1 key
        # -- leaving either one unrestored corrupts the real install's existing-install detection
        # on its next real run (QueryExistingManagedInstall finds the custom key but no matching
        # UninstallString, logging "uninstaller could not be found").
        if real_install_registry is not None:
            restore_registry_key(_OVMS_REGISTRY_SUBKEY, real_install_registry)
        if real_uninstall_registry is not None:
            restore_registry_key(_OVMS_UNINSTALL_SUBKEY, real_uninstall_registry)



def invalid_components_check(installer: Path, work_root: Path) -> str:
    """Malformed /COMPONENTS values are handled entirely by Inno Setup's own built-in command-line
    parsing, not custom [Code]: an unknown/typo'd component name is silently ignored, an empty
    value still installs the 'core' component (Flags: fixed, so it can never be deselected), and
    a trailing comma does not break parsing. None of these should cause an installer error."""
    checks = [
        ("unknown component name", "core,bogus_component_xyz,python_none"),
        ("empty value", ""),
        ("trailing comma", "core,python_none,"),
    ]
    summaries = []
    for label, components in checks:
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        install_dir = work_root / slug
        log_path = work_root / f"{slug}.log"
        command = [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
                  f"/DIR={install_dir}", f"/LOG={log_path}", "/MULTIINSTANCE=1",
                  f"/COMPONENTS={components}", "/PYTHONMODE=none"]
        with _SHARED_STATE_LOCK:
            result = run(command)
        try:
            if result.returncode:
                raise RuntimeError(f"installer exit={result.returncode} for {label!r} /COMPONENTS; "
                                  f"{result.stdout[-1000:]}")
            if not (install_dir / "ovms.exe").is_file():
                raise RuntimeError(f"core component (ovms.exe) missing after {label!r} /COMPONENTS value")
            summaries.append(f"{label}: OK")
        finally:
            uninstall(install_dir)
    return "; ".join(summaries)


def python_component_conflict_check(installer: Path, work_root: Path) -> str:
    """python_system, python_embedded, and python_none all carry Flags: exclusive in the
    [Components] section, so listing more than one of them in /COMPONENTS must still resolve to
    exactly one Python mode (the last one listed), not silently combine both (which would leave
    an internally inconsistent Python install) and not cause an installer error. No /PYTHONMODE
    is passed here: ApplyPythonModeCommandLineSelection unconditionally re-selects components by
    Python mode for every silent install, which would otherwise mask whatever /COMPONENTS itself
    resolved for this exclusive group."""
    install_dir = work_root / "install"
    log_path = work_root / "setup.log"
    command = [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
              f"/DIR={install_dir}", f"/LOG={log_path}", "/MULTIINSTANCE=1",
              "/COMPONENTS=core,python_system,python_embedded"]
    options: dict = {}
    with _SHARED_STATE_LOCK:
        result = run(command)
        if result.returncode == 0:
            options = read_install_options()
    try:
        if result.returncode:
            raise RuntimeError(f"installer exit={result.returncode}; {result.stdout[-2000:]}")
        if options.get("pythonMode") != "embedded":
            raise RuntimeError(
                "exclusive Python component conflict was not resolved as expected: pythonMode was "
                f"{options.get('pythonMode')!r}, expected 'embedded' (the last of the two "
                "conflicting components listed in /COMPONENTS)")
        if not (install_dir / "python" / "python.exe").is_file():
            raise RuntimeError("embedded python.exe missing even though pythonMode=embedded won")
        return ("Listing both python_system and python_embedded in /COMPONENTS did not error; the "
                "exclusive-component group correctly resolved to the last-listed one (python_embedded)")
    finally:
        uninstall(install_dir)


def invalid_multiinstance_check(installer: Path, work_root: Path) -> str:
    """installer.md documents /MULTIINSTANCE's only valid value as '1'; any other explicit value
    must be rejected outright (OVMSInstaller.iss's ValidateMultiInstanceCommandLineSelection),
    rather than silently falling back to normal (non-isolated) install mode, which would
    otherwise overwrite a real registered install's registry metadata with whatever /DIR this
    test happened to pass. This was a real, confirmed bug: before the fix, running this exact
    scenario against a real registered install overwrote its InstallDir in HKCU. Captures the
    registered InstallDir before and after as a safety net (and restores it immediately if it
    ever changes), in addition to asserting the documented rejection behavior itself."""
    before = get_registered_install_dir()
    install_dir = work_root / "install"
    log_path = work_root / "setup.log"
    command = [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
              "/MULTIINSTANCE=bogus", f"/DIR={install_dir}", f"/LOG={log_path}",
              "/COMPONENTS=core,python_none", "/PYTHONMODE=none"]
    result = run(command)
    try:
        after = get_registered_install_dir()
        if after != before:
            restore_registered_install_dir(before)
            raise RuntimeError(
                "CRITICAL: an invalid /MULTIINSTANCE value changed the real registered InstallDir "
                f"from {before!r} to {after!r}; this must never happen. The registry has been "
                "restored to its previous value.")
        if result.returncode == 0:
            raise RuntimeError("installer accepted an invalid /MULTIINSTANCE value")
        log_candidates = [log_path, installer.parent / "OVMSSetup.log"]
        log_text = "\n".join(read_text(candidate) for candidate in log_candidates if candidate.is_file())
        if "Invalid /MULTIINSTANCE value" not in log_text:
            raise RuntimeError("installer rejection did not contain the expected validation message")
        return ("Invalid /MULTIINSTANCE value was rejected by the installer before any install state "
                "was written; the real registered install's InstallDir was left untouched")
    finally:
        if (install_dir / "unins000.exe").is_file():
            uninstall(install_dir)
        else:
            shutil.rmtree(install_dir, ignore_errors=True)


def invalid_dir_check(installer: Path, work_root: Path) -> str:
    """/DIR must fail cleanly (non-zero exit, explanatory log, no partial state) when it cannot be
    used as an install directory, e.g. because a regular file already exists at that exact path.
    This does not depend on elevation/ACLs (unlike a permissions-protected system path), so it is
    deterministic in any CI environment regardless of the runner's privilege level."""
    target = work_root / "blocked_by_file"
    target.write_bytes(b"")
    log_path = work_root / "setup.log"
    command = [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
              "/MULTIINSTANCE=1", f"/DIR={target}", f"/LOG={log_path}",
              "/COMPONENTS=core,python_none", "/PYTHONMODE=none"]
    with _SHARED_STATE_LOCK:
        result = run(command)
    if result.returncode == 0:
        raise RuntimeError("installer reported success despite /DIR pointing at an existing file")
    if target.is_dir():
        raise RuntimeError(f"/DIR path was unexpectedly converted into a directory: {target}")
    log_text = read_text(log_path) if log_path.is_file() else ""
    if "unable to create the directory" not in log_text.lower():
        raise RuntimeError("installer rejection log did not contain the expected directory-creation error")
    return f"Installer correctly failed (exit={result.returncode}) when /DIR pointed at an existing file"


def start_and_check(install_dir: Path) -> str:
    """Generic, non-component-specific Level 1 check: start OVMS with the built-in dummy IR
    model and run one simple KServe v2 infer request, mirroring the Docker composer smoke
    runner's Level 1 basic check against its own dummy IR model."""
    ovms = install_dir / "ovms.exe"
    if not ovms.is_file():
        raise RuntimeError(f"missing OVMS executable: {ovms}")

    model_dir = ROOT / "src" / "test" / "dummy"
    work = install_dir.parent / "ovms-smoke-data"
    work.mkdir(parents=True, exist_ok=True)

    rest_port = free_port()
    grpc_port = free_port()
    while grpc_port == rest_port:
        grpc_port = free_port()

    log_path = work / "ovms.log"
    command = [str(ovms), "--model_name", "dummy", "--model_path", str(model_dir),
               "--rest_port", str(rest_port), "--port", str(grpc_port), "--log_level", "DEBUG"]
    with log_path.open("wb") as log:
        # pylint: disable-next=consider-using-with
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(install_dir))
    try:
        base_url = f"http://127.0.0.1:{rest_port}"
        wait_ready(f"{base_url}/v2", process)
        wait_model_ready(base_url, "dummy", process)
        body = json.dumps({"inputs": [{"name": "b", "shape": [1, 10], "datatype": "FP32",
                                       "data": list(range(10))}]}).encode()
        payload = json.loads(http_request(f"{base_url}/v2/models/dummy/infer", "POST", body,
                                          {"Content-Type": "application/json"}))
        if not payload.get("outputs"):
            raise RuntimeError("dummy inference response did not contain outputs")
        return f"Dummy IR inference passed on REST {rest_port}/gRPC {grpc_port}"
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8", errors="replace")


def read_install_options() -> dict:
    path = Path(os.environ.get("LOCALAPPDATA", "")) / "OVMS" / "install-options.json"
    if not path.is_file():
        raise RuntimeError(f"missing install-options.json: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def uninstall(install_dir: Path) -> None:
    uninstaller = install_dir / "unins000.exe"
    if not uninstaller.is_file():
        return
    with _SHARED_STATE_LOCK:
        run([str(uninstaller), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"])
    # Inno Setup's silent uninstaller copies itself into %TEMP% and exits immediately while
    # that background copy keeps deleting files; without waiting, the next test's install can
    # race it and fail with WinError 32 (file in use). Wait for the directory to actually be
    # gone before returning.
    deadline = time.monotonic() + 60
    while install_dir.exists() and time.monotonic() < deadline:
        time.sleep(1)


def detect_intel_gpu() -> bool:
    command = ["powershell.exe", "-NoProfile", "-Command",
               "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"]
    result = run(command, timeout=30)
    return result.returncode == 0 and any("intel" in line.lower() for line in result.stdout.splitlines())


def detect_intel_npu() -> bool:
    command = ["powershell.exe", "-NoProfile", "-Command",
               "Get-CimInstance Win32_PnPEntity | Select-Object -ExpandProperty Name"]
    result = run(command, timeout=30)
    return result.returncode == 0 and any("intel" in line.lower() and "npu" in line.lower()
                                         for line in result.stdout.splitlines())


def verify_component_artifacts(install_dir: Path, artifacts: tuple[str, ...]) -> str:
    missing = []
    for relative_path in artifacts:
        path = install_dir / relative_path
        if not path.exists():
            missing.append(relative_path)
    if missing:
        raise RuntimeError("missing component artifacts: " + ", ".join(missing))
    if artifacts:
        return "Verified " + ", ".join(artifacts)
    return "Core-only component state verified"


def install_component(installer: Path, work_root: Path, python_mode: str,
                      components: str, artifacts: tuple[str, ...]) -> Path:
    install_dir = work_root / "install"
    log_path = work_root / "setup.log"
    install_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
        f'/DIR={install_dir}', f'/LOG={log_path}', '/MULTIINSTANCE=1',
        f'/COMPONENTS={components}', f'/PYTHONMODE={python_mode}',
    ]
    with _SHARED_STATE_LOCK:
        result = run(command)
        if result.returncode:
            raise RuntimeError(f"installer exit={result.returncode}; {result.stdout[-2000:]}")
        options = read_install_options()
    if options.get("pythonMode") != python_mode:
        raise RuntimeError(f"pythonMode was {options.get('pythonMode')!r}, expected {python_mode!r}")

    if python_mode == "system":
        binding = install_dir / "python" / "pyovms.pyd"
        if not binding.is_file():
            raise RuntimeError(f"missing system-Python binding: {binding}")
        if (install_dir / "python" / "python.exe").is_file():
            raise RuntimeError("embedded python.exe unexpectedly installed in system-Python mode")
    elif python_mode == "embedded":
        if not (install_dir / "python" / "python.exe").is_file():
            raise RuntimeError("missing embedded python.exe")
        if not (install_dir / "python" / "pyovms.pyd").is_file():
            raise RuntimeError("missing embedded pyovms.pyd")
    elif python_mode == "none":
        python_exe = install_dir / "python" / "python.exe"
        if python_exe.is_file():
            raise RuntimeError("embedded python.exe unexpectedly installed in none-Python mode")

    verify_component_artifacts(install_dir, artifacts)
    return install_dir


def run_level1_only_install(installer: Path, work_root: Path, python_mode: str,
                            components: str, artifacts: tuple[str, ...] = ()) -> str:
    install_dir = install_component(installer, work_root, python_mode, components, artifacts)
    try:
        level1_files = verify_component_artifacts(install_dir, artifacts)
        level1_ready = start_and_check(install_dir)
        return f"{level1_files}; {level1_ready}"
    finally:
        uninstall(install_dir)


def check_case(case: str, installer: Path) -> list[tuple[str, bool, str]]:
    try:
        with tempfile.TemporaryDirectory(prefix="ovms-installer-", dir=os.environ.get("TEMP")) as temp:
            work_root = Path(temp)
            if case == "invalid-mode":
                log_path = work_root / "invalid.log"
                with _SHARED_STATE_LOCK:
                    result = run([str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
                                  "/PYTHONMODE=invalid", f"/LOG={log_path}", "/MULTIINSTANCE=1"], timeout=120)
                if result.returncode == 0:
                    return [("", False, "installer accepted invalid /PYTHONMODE")]
                log_candidates = [log_path, installer.parent / "OVMSSetup.log"]
                log_text = "\n".join(read_text(candidate) for candidate in log_candidates if candidate.is_file())
                if "Invalid /PYTHONMODE value" not in log_text:
                    return [("", False, "installer rejection did not contain the expected validation message")]
                return [("", True, "Invalid /PYTHONMODE was rejected by the installer")]

            if case == "python-none":
                artifacts = ("ovms.exe", "openvino_intel_gpu_plugin.dll",
                            "opencv_world4140.dll", "openvino_onnx_frontend.dll")
                try:
                    install_dir = install_component(
                        installer, work_root, "none", "python_none,gpu,opencv_mp,onnx_frontend", artifacts)
                except Exception as error:
                    return [(" Level 1", False, str(error))]

                try:
                    try:
                        level1_files = verify_component_artifacts(install_dir, artifacts)
                        level1 = f"{level1_files}; {start_and_check(install_dir)}"
                    except Exception as error:
                        return [(" Level 1", False, str(error))]

                    try:
                        # /PYTHONMODE=none is the defining characteristic of this case, so
                        # Level 2 verifies the same graceful-rejection behavior as the
                        # python_none component case: no Python runtime is installed, so a
                        # mediapipe Python-node graph must fail cleanly (server stays up,
                        # request fails) instead of crashing.
                        level2 = python_none_check(install_dir)
                        return [(" Level 1", True, level1), (" Level 2", True, level2)]
                    except Exception as error:
                        return [(" Level 1", True, level1), (" Level 2", False, str(error))]
                finally:
                    uninstall(install_dir)

            if case == "system-python":
                if discover_python314() is None:
                    skip_summary = f"SKIP-ready: {python314_not_found_summary()}"
                    return [(" Level 1", True, skip_summary),
                            (" Level 2", True, skip_summary)]
                artifacts = ("ovms.exe", "python\\pyovms.pyd", "openvino_intel_gpu_plugin.dll")
                try:
                    install_dir = install_component(
                        installer, work_root, "system", "python_system,gpu", artifacts)
                except Exception as error:
                    return [(" Level 1", False, str(error))]

                try:
                    try:
                        level1_files = verify_component_artifacts(install_dir, artifacts)
                        level1 = f"{level1_files}; {start_and_check(install_dir)}"
                    except Exception as error:
                        return [(" Level 1", False, str(error))]

                    try:
                        level2 = python_summator_check(install_dir)
                        return [(" Level 1", True, level1), (" Level 2", True, level2)]
                    except Exception as error:
                        return [(" Level 1", True, level1), (" Level 2", False, str(error))]
                finally:
                    uninstall(install_dir)

            if case == "embedded-python":
                artifacts = ("ovms.exe", "python\\python.exe", "python\\pyovms.pyd",
                            "openvino_onnx_frontend.dll")
                try:
                    install_dir = install_component(
                        installer, work_root, "embedded", "python_embedded,onnx_frontend", artifacts)
                except Exception as error:
                    return [(" Level 1", False, str(error))]

                try:
                    try:
                        level1_files = verify_component_artifacts(install_dir, artifacts)
                        level1 = f"{level1_files}; {start_and_check(install_dir)}"
                    except Exception as error:
                        return [(" Level 1", False, str(error))]

                    try:
                        # Embedded Python mode is expected to actually support Python nodes,
                        # so Level 2 runs the same mediapipe Python-node summation request as
                        # the python_embedded component case, instead of a blanket SKIP.
                        level2 = python_summator_check(install_dir)
                        return [(" Level 1", True, level1), (" Level 2", True, level2)]
                    except Exception as error:
                        return [(" Level 1", True, level1), (" Level 2", False, str(error))]
                finally:
                    uninstall(install_dir)

            if case == "components-flag":
                level1 = run_level1_only_install(
                    installer, work_root, "none", "python_none,paddle_frontend,tensorflow_frontend",
                    ("ovms.exe", "openvino_paddle_frontend.dll",
                     "openvino_tensorflow_frontend.dll", "openvino_tensorflow_lite_frontend.dll"))
                return [("", True, level1)]

            if case == "service":
                if not is_admin():
                    return [("", True,
                             "SKIP-ready: installing/uninstalling a Windows service requires an "
                             "elevated (Administrator) session")]
                try:
                    summary = service_lifecycle_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "repair":
                try:
                    with _SHARED_STATE_LOCK:
                        summary = repair_flow_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "uninstall-datamode":
                try:
                    with _SHARED_STATE_LOCK:
                        summary = uninstall_datamode_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "path-management":
                try:
                    with _SHARED_STATE_LOCK:
                        summary = path_management_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "existing-install":
                try:
                    with _SHARED_STATE_LOCK:
                        summary = existing_install_legacy_migration_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "invalid-components":
                try:
                    summary = invalid_components_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "python-component-conflict":
                try:
                    summary = python_component_conflict_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "invalid-multiinstance":
                try:
                    with _SHARED_STATE_LOCK:
                        summary = invalid_multiinstance_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case == "invalid-dir":
                try:
                    summary = invalid_dir_check(installer, work_root)
                    return [("", True, summary)]
                except Exception as error:
                    return [("", False, str(error))]

            if case in COMPONENTS:
                if case == "python_system":
                    if discover_python314() is None:
                        skip_summary = f"SKIP-ready: {python314_not_found_summary()}"
                        return [(" Level 1", True, skip_summary),
                                (" Level 2", True, skip_summary)]
                    python_mode, component_selection = "system", "core,python_system"
                elif case == "python_embedded":
                    python_mode, component_selection = "embedded", "core,python_embedded"
                else:
                    python_mode, component_selection = "none", "core,python_none"
                    if case not in ("core", "python_none"):
                        component_selection += "," + case

                try:
                    install_dir = install_component(
                        installer, work_root, python_mode, component_selection,
                        COMPONENT_ARTIFACTS[case])
                except Exception as error:
                    return [(" Level 1", False, str(error))]

                try:
                    try:
                        level1_files = verify_component_artifacts(install_dir, COMPONENT_ARTIFACTS[case])
                        level1_ready = start_and_check(install_dir)
                        level1 = f"{level1_files}; {level1_ready}"
                    except Exception as error:
                        return [(" Level 1", False, str(error))]

                    try:
                        level2 = level2_component_check(case, install_dir)
                        if level2.startswith("SKIP-ready:"):
                            detail = level2.removeprefix("SKIP-ready:").strip()
                            return [(" Level 1", True, level1), (" Level 2", True, "SKIP-ready: " + detail)]
                        return [(" Level 1", True, level1), (" Level 2", True, level2)]
                    except Exception as error:
                        return [(" Level 1", True, level1), (" Level 2", False, str(error))]
                finally:
                    uninstall(install_dir)

            return [("", False, f"unknown case: {case}")]
    except Exception as error:
        return [(" Level 1", False, str(error))]


def post_json(url: str, body: bytes, timeout: int = 45) -> dict:
    request = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        response_body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {response_body.strip()}") from error


def http_request(url: str, method: str = "GET", body: bytes | None = None,
                 headers: dict[str, str] | None = None, timeout: int = 30) -> bytes:
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        response_body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {response_body.strip()}") from error


@contextmanager
def run_ovms(install_dir: Path, config_path: Path, work: Path):
    rest_port = free_port()
    grpc_port = free_port()
    while grpc_port == rest_port:
        grpc_port = free_port()
    log_path = work / "ovms.log"
    command = [str(install_dir / "ovms.exe"), "--config_path", str(config_path),
               "--rest_port", str(rest_port), "--port", str(grpc_port), "--log_level", "DEBUG"]
    with log_path.open("wb") as log:
        # pylint: disable-next=consider-using-with
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(install_dir))
    try:
        base_url = f"http://127.0.0.1:{rest_port}"
        try:
            wait_ready(f"{base_url}/v2", process)
            wait_model_ready(base_url, "smoke", process)
        except RuntimeError as error:
            log_tail = ""
            if log_path.is_file():
                log_tail = "\n".join(
                    log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
            raise RuntimeError(f"{error}\nOVMS log tail:\n{log_tail}") from error
        yield base_url, rest_port, grpc_port, log_path
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


def localize_graph(graph_path: Path, model_dir: Path, device_field: str | None, device: str | None) -> str:
    graph = re.sub(r'models_path:.*', f'models_path: "{model_dir.as_posix()}"',
                   graph_path.read_text(encoding="utf-8"))
    if device_field:
        graph = re.sub(rf'^[ \t]*{device_field}:.*$', '', graph, flags=re.MULTILINE)
        graph = re.sub(r'^([ \t]*models_path:.*)$', rf'\1\n        {device_field}: "{device}"',
                       graph, flags=re.MULTILINE)
    return graph


def embeddings_check(component: str, device: str, install_dir: Path) -> str:
    llm_path = resolve_llm_path()
    model_dir = llm_path / "OpenVINO" / "bge-base-en-v1.5-int8-ov"
    if not model_dir.is_dir():
        raise RuntimeError(f"embeddings model directory was not prepared: {model_dir}")

    work = install_dir.parent / "level2"
    work.mkdir(parents=True, exist_ok=True)
    graph = localize_graph(ROOT / "src" / "test" / "embeddings" / "graph_ov.pbtxt", model_dir,
                           "target_device", device)
    graph_path = work / "embeddings.pbtxt"
    graph_path.write_text(graph, encoding="utf-8")

    config = {"model_config_list": [], "mediapipe_config_list": [
        {"name": "smoke", "graph_path": graph_path.as_posix()}]}
    config_path = work / "embeddings.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    body = (FIXTURES / component / "request.json").read_bytes()

    with run_ovms(install_dir, config_path, work) as (url, rest_port, grpc_port, _log_path):
        endpoint = f"{url}/v1/embeddings"
        payload = http_request(endpoint, "POST", body, {"Content-Type": "application/json"})
        composer.validate_response(component, payload, True)
        return (f"Composer-style Level 2 {component} embeddings request passed at {endpoint} "
                f"(REST {rest_port}/gRPC {grpc_port})")


def espeak_check(install_dir: Path) -> str:
    llm_path = resolve_llm_path()
    model_dir = llm_path / "OpenVINO" / "Kokoro-82M-int8-ov"
    if not model_dir.is_dir():
        raise RuntimeError(f"TTS model directory was not prepared: {model_dir}")

    work = install_dir.parent / "level2"
    work.mkdir(parents=True, exist_ok=True)
    graph = localize_graph(ROOT / "src" / "test" / "audio" / "graph_tts.pbtxt", model_dir, None, None)
    graph_path = work / "tts.pbtxt"
    graph_path.write_text(graph, encoding="utf-8")

    config = {"model_config_list": [], "mediapipe_config_list": [
        {"name": "smoke", "graph_path": graph_path.as_posix()}]}
    config_path = work / "tts.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    body = (FIXTURES / "espeak" / "request.json").read_bytes()

    with run_ovms(install_dir, config_path, work) as (url, rest_port, grpc_port, _log_path):
        endpoint = f"{url}/v1/audio/speech"
        payload = http_request(endpoint, "POST", body, {"Content-Type": "application/json"})
        composer.validate_response("espeak", payload, True)
        return f"Composer-style Level 2 espeak TTS request passed at {endpoint} (REST {rest_port}/gRPC {grpc_port})"


def opencv_check(install_dir: Path) -> str:
    model_dir = ROOT / "src" / "test" / "increment_1x3x4x5"
    work = install_dir.parent / "level2"
    work.mkdir(parents=True, exist_ok=True)

    image = b"P6\n1 1\n255\n\x0a\x14\x1e"
    body = struct.pack("<I", len(image)) + image
    header = json.dumps({"inputs": [{"name": "input", "shape": [1], "datatype": "BYTES",
                                     "parameters": {"binary_data_size": len(body)}}]}).encode()
    full_body = header + body

    rest_port = free_port()
    grpc_port = free_port()
    while grpc_port == rest_port:
        grpc_port = free_port()
    log_path = work / "opencv.log"
    command = [str(install_dir / "ovms.exe"), "--model_name", "smoke", "--model_path", str(model_dir),
               "--layout", "NHWC:NCHW", "--rest_port", str(rest_port), "--port", str(grpc_port),
               "--log_level", "DEBUG"]
    with log_path.open("wb") as log:
        # pylint: disable-next=consider-using-with
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(install_dir))
    try:
        base_url = f"http://127.0.0.1:{rest_port}"
        wait_ready(f"{base_url}/v2", process)
        wait_model_ready(base_url, "smoke", process)
        endpoint = f"{base_url}/v2/models/smoke/infer"
        payload = http_request(endpoint, "POST", full_body,
                               {"Content-Type": "application/octet-stream",
                                "Inference-Header-Content-Length": str(len(header))})
        composer.validate_response("opencv", payload, True)
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if "Using OpenCV image decoder:" not in log_text:
            raise RuntimeError("OpenCV decoder was not used")
        return (f"Composer-style Level 2 opencv_mp KServe v2 infer request passed at {endpoint} "
                f"(REST {rest_port}/gRPC {grpc_port})")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


def static_model_check(component: str, config_source: Path, model_dir: Path,
                       install_dir: Path, request_body: bytes | None) -> str:
    if not model_dir.is_dir():
        raise RuntimeError(f"{component} model directory was not prepared: {model_dir}")

    work = install_dir.parent / "level2"
    work.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_source.read_text(encoding="utf-8"))
    for entry in config.get("model_config_list", []):
        entry["config"]["base_path"] = model_dir.as_posix()
    config_path = work / "static_model.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with run_ovms(install_dir, config_path, work) as (url, rest_port, grpc_port, _log_path):
        body = request_body
        if body is None:
            metadata = json.loads(http_request(f"{url}/v2/models/smoke", "GET", timeout=5))
            (tensor,) = metadata["inputs"]
            shape = tensor["shape"]
            if len(shape) != 4 or min(shape) <= 0 or math.prod(shape) > 224 * 224 * 3:
                raise RuntimeError(f"unexpected classifier input shape: {shape}")
            tensor["data"] = [0] * math.prod(shape)
            body = json.dumps({"inputs": [tensor]}).encode()
        endpoint = f"{url}/v2/models/smoke/infer"
        payload = http_request(endpoint, "POST", body, {"Content-Type": "application/json"})
        composer.validate_response(component, payload, True)
        return (f"Composer-style Level 2 {component} inference request passed at {endpoint} "
                f"(REST {rest_port}/gRPC {grpc_port})")


def python_summator_check(install_dir: Path) -> str:
    work = install_dir.parent / "level2"
    work.mkdir(parents=True, exist_ok=True)
    handler = (ROOT / "src" / "test" / "mediapipe" / "python" / "scripts" / "add_two_inputs.py").resolve()
    graph = re.sub(r'handler_path:.*', f'handler_path: "{handler.as_posix()}"',
                   (ROOT / "src" / "test" / "mediapipe" / "graphpythonsummator.pbtxt").read_text(encoding="utf-8"))
    graph_path = work / "summator.pbtxt"
    graph_path.write_text(graph, encoding="utf-8")

    config = {"model_config_list": [], "mediapipe_config_list": [
        {"name": "smoke", "graph_path": graph_path.as_posix()}]}
    config_path = work / "summator.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    body = (FIXTURES / "python" / "request.json").read_bytes()

    with run_ovms(install_dir, config_path, work) as (url, rest_port, grpc_port, _log_path):
        endpoint = f"{url}/v2/models/smoke/infer"
        payload = http_request(endpoint, "POST", body, {"Content-Type": "application/json"})
        composer.validate_response("python", payload, True)
        return (f"Composer-style Level 2 python node summation request passed at {endpoint} "
                f"(REST {rest_port}/gRPC {grpc_port})")


def python_none_check(install_dir: Path) -> str:
    """Level 2 expected-failure check for python_none: OVMS has no Python runtime, so a
    mediapipe Python-node graph must be rejected gracefully (server keeps running, request
    fails with a clear error) instead of crashing or silently succeeding, matching the
    degraded-mode behavior documented in docs/troubleshooting.md."""
    work = install_dir.parent / "level2"
    work.mkdir(parents=True, exist_ok=True)
    handler = (ROOT / "src" / "test" / "mediapipe" / "python" / "scripts" / "add_two_inputs.py").resolve()
    graph = re.sub(r'handler_path:.*', f'handler_path: "{handler.as_posix()}"',
                   (ROOT / "src" / "test" / "mediapipe" / "graphpythonsummator.pbtxt").read_text(encoding="utf-8"))
    graph_path = work / "summator_none.pbtxt"
    graph_path.write_text(graph, encoding="utf-8")

    config = {"model_config_list": [], "mediapipe_config_list": [
        {"name": "smoke", "graph_path": graph_path.as_posix()}]}
    config_path = work / "summator_none.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    body = (FIXTURES / "python" / "request.json").read_bytes()

    rest_port = free_port()
    grpc_port = free_port()
    while grpc_port == rest_port:
        grpc_port = free_port()
    log_path = work / "python_none.log"
    command = [str(install_dir / "ovms.exe"), "--config_path", str(config_path),
               "--rest_port", str(rest_port), "--port", str(grpc_port), "--log_level", "DEBUG"]
    with log_path.open("wb") as log:
        # pylint: disable-next=consider-using-with
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(install_dir))
    try:
        base_url = f"http://127.0.0.1:{rest_port}"
        wait_ready(f"{base_url}/v2", process)

        endpoint = f"{base_url}/v2/models/smoke/infer"
        deadline = time.monotonic() + 60
        last_error = "python node graph never reached a terminal state"
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"OVMS crashed instead of failing gracefully; exit={process.returncode}")
            succeeded = False
            try:
                http_request(endpoint, "POST", body, {"Content-Type": "application/json"})
                succeeded = True
            except RuntimeError as error:
                last_error = str(error)
            if succeeded:
                raise RuntimeError(
                    "python node graph unexpectedly succeeded in python_none mode; expected a "
                    "graceful failure because no Python runtime is installed")
            transient = ("Mediapipe is not loaded yet" in last_error or
                        "Mediapipe graph definition with requested name is not found" in last_error)
            if transient:
                time.sleep(1)
                continue
            break

        if process.poll() is not None:
            raise RuntimeError(f"OVMS crashed instead of failing gracefully; exit={process.returncode}")
        return (f"Expected failure detected: python node graph was correctly rejected at {endpoint} "
                f"in python_none mode while OVMS kept running ({last_error})")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


def level2_component_check(component: str, install_dir: Path) -> str:
    if component == "core":
        llm_path = resolve_llm_path()
        model_dir = llm_path / "mzeglars" / "dummy-cyclic-gpt2-ov"
        if not model_dir.is_dir():
            raise RuntimeError(f"base LLM model directory was not prepared: {model_dir}")

        work = install_dir.parent / "level2"
        work.mkdir(parents=True, exist_ok=True)
        rest_port = free_port()
        grpc_port = free_port()
        while grpc_port == rest_port:
            grpc_port = free_port()

        graph = re.sub(r'models_path:.*', f'models_path: "{model_dir.as_posix()}"',
                       (ROOT / "src" / "test" / "llm" / "lm_cb_regular.pbtxt").read_text(encoding="utf-8"))
        graph_path = work / "llm.pbtxt"
        graph_path.write_text(graph, encoding="utf-8")

        fixture_dir = FIXTURES / "base"
        config = json.loads((fixture_dir / "config.json").read_text(encoding="utf-8"))
        for entry in config.get("mediapipe_config_list", []):
            entry["graph_path"] = graph_path.as_posix()
        config_path = work / "base.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")

        endpoint = f"http://127.0.0.1:{rest_port}/v3/completions"
        body = (fixture_dir / "request.json").read_bytes()
        log_path = work / "core.log"
        command = [str(install_dir / "ovms.exe"), "--config_path", str(config_path),
                   "--rest_port", str(rest_port), "--port", str(grpc_port), "--log_level", "DEBUG"]
        with log_path.open("wb") as log:
            # pylint: disable-next=consider-using-with
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(install_dir))
        try:
            base_url = f"http://127.0.0.1:{rest_port}"
            wait_ready(f"{base_url}/v2", process)
            wait_model_ready(base_url, "smoke", process)
            deadline = time.monotonic() + 90
            payload = None
            last_error = ""
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"OVMS exited before base LLM completion; exit={process.returncode}")
                try:
                    payload = post_json(endpoint, body)
                    break
                except RuntimeError as error:
                    last_error = str(error)
                    transient = ("Mediapipe is not loaded yet" in last_error or
                                "Mediapipe graph definition with requested name is not found" in last_error)
                    if not transient:
                        log_tail = ""
                        if log_path.is_file():
                            log_tail = "\n".join(
                                log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
                        raise RuntimeError(
                            f"base LLM completion request failed: {last_error}\n"
                            f"OVMS log tail:\n{log_tail}") from error
                time.sleep(1)
            if payload is None:
                log_tail = ""
                if log_path.is_file():
                    log_tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
                raise RuntimeError(f"base LLM model did not become ready: {last_error}\nOVMS log tail:\n{log_tail}")
            text = payload.get("choices", [{}])[0].get("text")
            completion_tokens = payload.get("usage", {}).get("completion_tokens", 0)
            if not isinstance(text, str) or not text.strip() or completion_tokens <= 0:
                raise RuntimeError("base LLM completion returned empty text")
            return f"Composer-style Level 2 base LLM completion passed at {endpoint}"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()

    if component == "python_none":
        return python_none_check(install_dir)

    if component in ("python_system", "python_embedded"):
        return python_summator_check(install_dir)

    if component == "gpu":
        if not detect_intel_gpu():
            return "SKIP-ready: Intel GPU hardware not detected"
        return embeddings_check("gpu", "GPU", install_dir)

    if component == "npu":
        if not detect_intel_npu():
            return "SKIP-ready: Intel NPU hardware not detected"
        return embeddings_check("npu", "NPU", install_dir)

    if component == "espeak":
        return espeak_check(install_dir)

    if component == "opencv_mp":
        return opencv_check(install_dir)

    if component == "onnx_frontend":
        model_dir = ROOT / "demos" / "using_onnx_model" / "python" / "workspace" / "resnet50-onnx"
        return static_model_check("onnx", FIXTURES / "onnx" / "config.json", model_dir, install_dir, None)

    if component == "paddle_frontend":
        model_dir = ROOT / "demos" / "classification_using_paddlepaddle_model" / "python" / "model"
        return static_model_check("paddle", FIXTURES / "paddle" / "config.json", model_dir, install_dir, None)

    if component == "tensorflow_frontend":
        body = (FIXTURES / "tensorflow" / "request.json").read_bytes()
        model_dir = ROOT / "src" / "test" / "dummy_tflite"
        return static_model_check("tensorflow", FIXTURES / "tensorflow" / "config.json",
                                  model_dir, install_dir, body)

    return start_and_check(install_dir)


def report_passed(path: Path) -> bool:
    found = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| `"):
            continue
        found = True
        status = line.split("|")[2].strip()
        if status not in ("PASS", "SKIP"):
            return False
    return found


def format_result(passed: bool, detail: str) -> tuple[str, str]:
    status = "PASS" if passed else "FAIL"
    if detail.startswith("SKIP-ready:"):
        status = "SKIP"
        detail = detail.removeprefix("SKIP-ready:").strip()
    return status, " ".join(detail.splitlines()).replace("|", "/")


def main() -> int:
    parser = argparse.ArgumentParser(description="Windows OVMS installer CLI smoke tests")
    parser.add_argument("--installer", type=Path, default=ROOT / "dist" / "windows" / "OVMS-Setup.exe")
    parser.add_argument("--report", type=Path, default=ROOT / "windows_installer_smoke_report.log")
    parser.add_argument("--case", dest="cases", action="append", choices=CASES,
                        help="Run one case; repeat for multiple cases")
    parser.add_argument("--jobs", type=int, default=4,
                        help="Max installer smoke-test cases to run concurrently (default: 4). "
                             "Cases in EXCLUSIVE_CASES always run one at a time regardless of this value.")
    args = parser.parse_args()

    if os.name != "nt":
        parser.error("the Windows installer smoke tests require Windows")

    # Model/fixture preparation is a mandatory part of standard testing, not an opt-in step:
    # the prepare scripts skip any model that is already present, so this is cheap once fixtures
    # have been downloaded (or linked from c:\opt\llm_testing on CI workers).
    # Use .absolute() rather than .resolve(): this path may still be a broken/looping symlink
    # left over from a previous run, and windows_prepare_llm_models.bat (invoked below) is
    # responsible for detecting and self-healing that case before anything tries to follow it.
    prepare_script = ROOT / "tests" / "functional" / "windows_installer_prepare_models.ps1"
    llm_dir = Path(os.environ.get("TEST_LLM_PATH") or ROOT / "src" / "test" / "llm_testing").absolute()
    result = run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                  "-File", str(prepare_script), "-PrepareLLM", "-LLMDir", str(llm_dir)], timeout=3600)
    if result.returncode:
        raise RuntimeError("windows_installer_prepare_models.ps1 failed: " + result.stdout[-2000:])

    try:
        installer = find_installer(args.installer)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2

    cases = args.cases or list(BASE_CASES + COMPONENTS)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8", buffering=1) as report:
        report.write("# Windows Installer Smoke-Test Report\n\n")
        report.write(f"- Installer: `{installer}`\n")
        report.write(f"- Run started: {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S UTC}\n")
        report.write(f"- Cases: `{' '.join(cases)}`\n\n")
        report.write("| Case | Result | Summary |\n| --- | --- | --- |\n")

        jobs = max(1, min(args.jobs, len(cases)))
        print(f"Running installer smoke tests: {' '.join(cases)} (up to {jobs} concurrently; "
              f"{', '.join(sorted(EXCLUSIVE_CASES & set(cases))) or 'none'} run exclusively)", flush=True)
        results_by_case: dict[str, list[tuple[str, bool, str]]] = {}
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            future_to_case = {executor.submit(check_case, case, installer): case for case in cases}
            for future in as_completed(future_to_case):
                case = future_to_case[future]
                results = future.result()
                results_by_case[case] = results
                for level, passed, detail in results:
                    status, summary = format_result(passed, detail)
                    print(f"{status}: {case}{level}: {summary}", flush=True)

        for case in cases:
            for level, passed, detail in results_by_case[case]:
                status, summary = format_result(passed, detail)
                label = f"`{case}`{level}"
                report.write(f"| {label} | {status} | {summary} |\n")

    passed = report_passed(args.report)
    verdict = "Overall result: PASS" if passed else "Overall result: FAIL"
    with args.report.open("a", encoding="utf-8") as report:
        report.write(f"\n{verdict}\n")
    print(verdict)
    print(f"Report written to {args.report}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
