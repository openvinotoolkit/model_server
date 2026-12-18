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

"""Execute trusted documentation examples without the validation repository."""

import json
import csv
import filecmp
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener
from dataclasses import dataclass
from pathlib import Path

from markdown_it import MarkdownIt
import psutil

from tests.functional.utils.ports import probe_port
from tests.functional.utils.process import Process


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_COMMANDS = {"--pull", "--configure", "--add_to_config", "--remove_from_config",
                   "--list_models", "--help", "--version"}
SHELL_COMMAND = re.compile(
    r"^(?:\$\s+)?(?:\.\s+[\w./\\-]+|\.[\\/][\w./\\-]+|(?:\.?[\\/])?(?:(?:[\w.-]+[\\/])+python(?:\.exe)?|[\w./\\-]+\.(?:sh|bat|exe)|"
    r"python[\d.]*|pip[\d.]*|virtualenv|docker|ovms|curl|wget|git|cd|mkdir|chmod|cp|copy|xcopy|"
    r"mv|move|rm|rmdir|del|export|set|echo|printf|cat|type|ls|dir|tree|make|cmake|"
    r"g\+\+|gcc|clang\+\+|cl|bash|sh|source|call|if|for|sudo|tar|unzip|"
    r"ffmpeg|ffplay|mediamtx|winget|nproc|lscpu|stat|sed|apt|apt-get|yum|dnf|"
    r"uv|npx|npm|java|mvn|protoc|optimum-cli|convert_tokenizer|saved_model_cli|"
    r"lm_eval|mteb|aiperf|vllm|huggingface-cli|hf|benchmark_app|perf_analyzer|mcpo))(?:\s|$)"
)


def shell_example(content, windows=False):
    """Separate shell input from output embedded after it in a fenced example."""
    commands = []
    output = []
    continuing = False
    for line in content.splitlines():
        stripped = line.strip()
        if output:
            output.append(line)
        elif not stripped or stripped.startswith(("#", "REM ", "::")):
            commands.append(line)
        elif continuing or SHELL_COMMAND.match(stripped):
            commands.append(re.sub(r"^\$\s+", "", line))
            continuing = stripped.endswith("^" if windows else "\\") or incomplete_quote("\n".join(commands), windows)
        else:
            output.append(line)
    return "\n".join(commands), "\n".join(output)


def incomplete_quote(command, windows=False):
    if windows:
        return re.sub(r"\^.", "", command).count('"') % 2 != 0
    try:
        shlex.split(command)
    except ValueError as error:
        return "quotation" in str(error)
    return False


def shell_commands(content, windows=False):
    """Keep quoted multiline arguments and shell continuations together."""
    pending = []
    for line in content.splitlines():
        if not pending and line.lstrip().startswith(("#", "REM ", "::")):
            yield line.strip()
            continue
        pending.append(line)
        command = "\n".join(pending)
        if line.rstrip().endswith("^" if windows else "\\") or incomplete_quote(command, windows):
            continue
        continuation = r"\^\r?\n\s*" if windows else r"\\\r?\n\s*"
        yield re.sub(continuation, " ", command).strip()
        pending = []
    if pending:
        raise ValueError(f"Incomplete shell example: {' '.join(pending)}")


def face_detections(output):
    filenames = re.findall(r"'([^'\s]+\.jpeg)'", output)
    sections = output.split("saving result")
    if not filenames or len(filenames) != len(sections) - 1:
        raise AssertionError("Face detection output does not contain one result per input image")
    coordinates = re.compile(r"x_min\s+(\d+)\s+y_min\s+(\d+)\s+x_max\s+(\d+)\s+y_max\s+(\d+)")
    return {name: [tuple(map(int, match)) for match in coordinates.findall(section)]
            for name, section in zip(filenames, sections)}


def validate_face_detections(expected, actual):
    expected_images = face_detections(expected)
    actual_images = face_detections(actual)
    for filename, expected_boxes in expected_images.items():
        actual_boxes = list(actual_images.get(filename, []))
        if len(expected_boxes) != len(actual_boxes):
            raise AssertionError(f"Unexpected number of detections for {filename}")
        for expected_box in expected_boxes:
            match = next((box for box in actual_boxes if all(
                abs(actual_coordinate - expected_coordinate) <= 1
                for actual_coordinate, expected_coordinate in zip(box, expected_box))), None)
            if match is None:
                raise AssertionError(f"Incorrect bounding box for {filename}: {expected_box}")
            actual_boxes.remove(match)


@dataclass(frozen=True)
class CodeBlock:
    language: str
    content: str
    line: int
    expected: str = ""
    section: tuple = ()


def code_blocks(path, windows):
    """Select executable fenced blocks, retaining Python and console examples."""
    languages = {"console", "python", "bat" if windows else "bash"}
    text = Path(path).read_text(encoding="utf-8")
    tokens = MarkdownIt().parse(text)
    tab_platform = {}
    tab_os = {}
    tab_device = {}
    directives = []
    selected_platform = None
    host_os = None
    if not windows:
        os_release = {}
        try:
            for entry in Path('/etc/os-release').read_text(encoding='utf-8').splitlines():
                key, separator, value = entry.partition('=')
                if separator:
                    os_release[key] = value.strip('"')
            distro = os_release.get('ID', '').lower()
            version = os_release.get('VERSION_ID', '').split('.')[0]
            if distro == 'ubuntu':
                host_os = f'ubuntu{version}'
            elif distro in {'rhel', 'redhat', 'centos', 'rocky', 'almalinux'}:
                host_os = f'redhat{version}'
        except OSError:
            pass
    for line_number, line in enumerate(text.splitlines()):
        opening = re.match(r"\s*(:{3,})\s*\{([^}]+)\}\s*(.*)", line)
        closing = re.fullmatch(r"\s*(:{3,})\s*", line)
        if opening:
            label = opening.group(3).strip()
            device = (next((name for name in ("CPU", "GPU", "NPU")
                            if re.search(rf"\b{name}\b", label)), None)
                      if opening.group(2) == "tab-item" else None)
            tab_os_name = None
            if opening.group(2) == "tab-item":
                lower_label = label.lower()
                if 'ubuntu 24.04' in lower_label:
                    tab_os_name = 'ubuntu24'
                elif 'ubuntu 26.04' in lower_label:
                    tab_os_name = 'ubuntu26'
                elif 'rhel' in lower_label or 'red hat' in lower_label:
                    tab_os_name = 'redhat9'
            directives.append((len(opening.group(1)), device, tab_os_name))
        elif closing and directives and len(closing.group(1)) >= directives[-1][0]:
            directives.pop()
        tab_device[line_number] = next((device for _, device, _ in reversed(directives) if device), None)
        tab_os[line_number] = next((tab_os_name for _, _, tab_os_name in reversed(directives) if tab_os_name), None)
        match = re.match(r"\s*:+\s*\{tab-item\}\s+(.*)", line)
        if match:
            label = match.group(1).lower()
            if "windows" in label:
                selected_platform = True
            elif any(name in label for name in ("linux", "ubuntu", "redhat", "red hat")):
                selected_platform = False
        tab_platform[line_number] = selected_platform
    blocks = []
    section = []
    heading_depth = None
    for token in tokens:
        if token.type == "heading_open":
            heading_depth = len(token.markup)
        elif token.type == "inline" and heading_depth is not None:
            section = section[:heading_depth - 1] + [token.content]
            heading_depth = None
        language = token.info.strip().lower()
        if token.type == "fence" and language == "{code}":
            platform_matches = tab_platform.get(token.map[0])
            if platform_matches is None or platform_matches != windows:
                continue
            language = "console"
        if token.type == "fence":
            os_matches = tab_os.get(token.map[0])
            if os_matches is not None and host_os is not None and os_matches != host_os:
                continue
        if token.type != "fence" or language not in languages:
            continue
        if language == "python":
            content, expected = token.content, ""
        else:
            content, expected = shell_example(token.content, windows)
        if content.strip():
            device = tab_device.get(token.map[0])
            block_section = (*section, device) if device else tuple(section)
            blocks.append(CodeBlock(language, content, token.map[0] + 1, expected, block_section))
        elif expected and blocks and not re.search(r"[├└]──", expected):
            previous = blocks.pop()
            blocks.append(CodeBlock(previous.language, previous.content, previous.line,
                                    previous.expected + expected, previous.section))
    return blocks


def resolve_binary(location):
    """Accept an executable or an extracted OVMS package directory."""
    if not location:
        raise ValueError("Specify --ovms-binary or OVMS_BINARY for binary documentation tests")
    path = Path(location).expanduser().resolve()
    if path.is_dir():
        candidates = [path / "ovms.exe", path / "ovms", path / "ovms" / "ovms.exe",
                      path / "ovms" / "ovms"]
        path = next((candidate for candidate in candidates if candidate.is_file()), path)
    if not path.is_file():
        raise ValueError(f"OVMS executable not found: {path}")
    return path


class DocumentationRunner:
    """Run one document in isolation and own every server it starts."""

    def __init__(self, work_dir, binary=None, image=None, timeout=1500,
                 export_environment=None, preserve_servers=False, model_cache=None):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.execution_log = self.work_dir / "execution.log"
        self.execution_log.write_text("Documentation execution log\n", encoding="utf-8")
        self.execution_sequence = 0
        self.cwd = self.work_dir
        self.binary = resolve_binary(binary) if binary else None
        self.image = image
        self.timeout = timeout
        self.windows = os.name == "nt"
        default_cache = "C:/models" if self.windows else Path.home() / "models"
        self.model_cache = Path(model_cache or os.environ.get("DOC_MODEL_CACHE") or default_cache).expanduser().resolve()
        self.env = os.environ.copy()
        for name in ("http_proxy", "https_proxy", "no_proxy"):
            if self.env.get(name) and not self.env.get(name.upper()):
                self.env[name.upper()] = self.env[name]
            elif self.env.get(name.upper()) and not self.env.get(name):
                self.env[name] = self.env[name.upper()]
        path_entries = [str(Path(sys.executable).parent), str(self.binary.parent) if self.binary else ""]
        if self.windows and os.environ.get("LOCALAPPDATA"):
            winget_links = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "WinGet" / "Links"
            if (winget_links / "mediamtx.exe").is_file():
                path_entries.append(str(winget_links))
        path_entries.append(self.env.get("PATH", ""))
        self.env["PATH"] = os.pathsep.join(path_entries)
        self.env["PYTHONUTF8"] = "1"
        self.env["PYTHONIOENCODING"] = "utf-8"
        self.env.pop("PYTHONHOME", None)
        self.server_env = self.env.copy()
        self.servers = []
        self.containers = []
        self.log_files = []
        self.server_log_paths = []
        self.counter = 0
        self.server_counter = 0
        self.ports = {}
        self.export_environment = export_environment
        self.preserve_servers = preserve_servers
        self.processes = []
        self.background_commands = []
        self.last_output = ""
        self.device = "AUTO"
        self.available_devices = None
        self.skipped_device_sections = []
        self.sample_video = None
        self.source_path = None
        self.mode = "commands"
        self.include_python = True
        self.container_shell = None
        self.container_cwd = None
        self.client_environment = None
        self.client_python = Path(sys.executable)
        self.container_names = {}
        self.server_containers = set()
        self.cached_docker_directories = set()
        self.cached_models = set()
        self.composed_images = set()
        self.package_binary = None
        if self.binary:
            setup = self.binary.parent / "setupvars.bat"
            if self.windows and setup.is_file():
                result = subprocess.run(
                    f'call "{setup}" >nul && set', shell=True, capture_output=True,
                    text=True, encoding="utf-8", errors="replace", check=True,
                )
                for line in result.stdout.splitlines():
                    key, separator, value = line.partition("=")
                    if separator and key:
                        self.server_env[key.upper()] = value
            elif not self.windows:
                libraries = [self.binary.parent, self.binary.parent / "lib"]
                self.server_env["LD_LIBRARY_PATH"] = os.pathsep.join(
                    [*(str(path) for path in libraries), self.env.get("LD_LIBRARY_PATH", "")]
                )

    def close(self, verify_removal=False):
        """Stop server process trees and containers even after a failed example."""
        for process in reversed(self.servers):
            if process.poll() is None:
                try:
                    parent = psutil.Process(process.pid)
                    processes = parent.children(recursive=True) + [parent]
                    for child in processes:
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    _, alive = psutil.wait_procs(processes, timeout=15)
                    for child in alive:
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                process.wait(timeout=15)
            self._record_execution("OVMS STOP", f"pid={process.pid}",
                                   f"exit status: {process.returncode}")
        for container in self.containers:
            if container in self.server_containers:
                result = subprocess.run(
                    ["docker", "logs", container], capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=60, check=False,
                )
                log_path = self.work_dir / f"docker-{container}.log"
                log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
                self.server_log_paths.append(log_path)
                self._record_execution("OVMS CONTAINER STOP", container,
                                       f"docker logs exit status: {result.returncode}",
                                       stdout=result.stdout, stderr=result.stderr)
            result = subprocess.run(["docker", "rm", "-f", container], capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=60, check=False)
            self._record_execution("CONTAINER REMOVE", container, result.returncode,
                                   stdout=result.stdout, stderr=result.stderr)
            if verify_removal and result.returncode:
                raise AssertionError(f"Failed to remove container {container}: {result.stderr}")
        for log_file in self.log_files:
            log_file.close()
        self.servers.clear()
        self.containers.clear()
        self.log_files.clear()
        for process in self.processes:
            process.kill(force=True, timeout=15)
        for process, command in zip(self.processes, self.background_commands):
            mirror_path = process.get_stdout_mirror_path()
            output = ""
            if mirror_path and Path(mirror_path).is_file():
                output = Path(mirror_path).read_text(encoding="utf-8", errors="replace")
            self._record_execution("BACKGROUND COMPLETE", command,
                                   f"exit status: {process.get_exitcode()}", stdout=output)
        for log_path in self.server_log_paths:
            self._append_server_log(log_path)
        self.processes.clear()
        self.background_commands.clear()
        self.server_log_paths.clear()
        self.server_containers.clear()

    def _record_execution(self, kind, command, status, stdout="", stderr="", cwd=None):
        self.execution_sequence += 1
        with self.execution_log.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n{'=' * 80}\n")
            log_file.write(f"{self.execution_sequence:04d} {kind}\n")
            log_file.write(f"Working directory: {cwd or self.cwd}\n")
            log_file.write(f"Command: {command}\n")
            log_file.write(f"Status: {status}\n")
            log_file.write("--- stdout ---\n")
            log_file.write(stdout if stdout else "(empty)\n")
            if stdout and not stdout.endswith("\n"):
                log_file.write("\n")
            log_file.write("--- stderr ---\n")
            log_file.write(stderr if stderr else "(empty)\n")
            if stderr and not stderr.endswith("\n"):
                log_file.write("\n")

    def _append_server_log(self, log_path):
        content = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        with self.execution_log.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n{'=' * 80}\nCOMPLETE OVMS LOG: {log_path.name}\n")
            log_file.write(content if content else "(empty)\n")
            if content and not content.endswith("\n"):
                log_file.write("\n")

    def _stop_servers(self):
        services = [container for container in self.containers if container not in self.server_containers]
        processes = self.processes
        background_commands = self.background_commands
        self.containers = [container for container in self.containers if container in self.server_containers]
        self.processes = []
        self.background_commands = []
        try:
            self.close()
        finally:
            self.containers = services
            self.processes = processes
            self.background_commands = background_commands

    def _run_container(self, command, name):
        try:
            return self._run(command)
        except AssertionError as error:
            conflict = f'Conflict. The container name "/{name}" is already in use by container '
            if not str(error).startswith("Command failed (125):") or conflict not in self.last_output:
                raise
            self._run(f"docker rm -f {name}")
            return self._run(command)

    def _run(self, command):
        if self.container_shell and not command.startswith("docker "):
            return self._run_in_container(command)
        state_dir = self.work_dir / ".shell-state"
        state_dir.mkdir(exist_ok=True)
        cwd_file = state_dir / "cwd"
        env_file = state_dir / "environment"
        script = state_dir / ("command.cmd" if self.windows else "command.sh")
        if self.windows:
            if re.match(r'(?i)^(?:"[^"]+\.bat"|[^\s]+\.bat)(?:\s|$)', command):
                command = f"call {command}"
            content = (f'@echo off\nchcp 65001 >nul\n{command}\n'
                       'if errorlevel 1 exit /b %errorlevel%\n'
                       f'cd > "{cwd_file}"\nset > "{env_file}"\n')
            invocation = f'call "{script}"'
        else:
            content = (f'set -e\nset -o pipefail\n{command}\n'
                       'status=$?\nif [ "$status" -ne 0 ]; then exit "$status"; fi\n'
                       f'pwd > {shlex.quote(str(cwd_file))}\n'
                       f'env -0 > {shlex.quote(str(env_file))}\n')
            invocation = f'bash {shlex.quote(str(script))}'
        script.write_text(content, encoding="utf-8")
        process = Process()
        process.set_log_silence()
        try:
            return_code, stdout, stderr = process.run(invocation, cwd=str(self.cwd), env=self.env,
                                                       timeout=self.timeout, print_stdout=False)
        except Exception as error:
            self._record_execution("COMMAND", command, f"error: {type(error).__name__}: {error}",
                                   stderr=str(error))
            raise
        finally:
            process.kill(force=True, timeout=15)
            script.unlink(missing_ok=True)
        print(stdout, end="")
        print(stderr, end="", file=sys.stderr)
        self.last_output = stdout + stderr
        self._record_execution("COMMAND", command, return_code, stdout=stdout, stderr=stderr)
        if return_code:
            cwd_file.unlink(missing_ok=True)
            env_file.unlink(missing_ok=True)
            raise AssertionError(
                f"Command failed ({return_code}): {command}\n{stdout}\n{stderr}"
            )
        self.cwd = Path(cwd_file.read_text(encoding="utf-8").strip())
        delimiter = "\n" if self.windows else "\0"
        try:
            for entry in env_file.read_text(encoding="utf-8").split(delimiter):
                key, separator, value = entry.partition("=")
                if separator and key:
                    if self.windows:
                        key = key.upper()
                    self.env[key] = value
                    self.server_env[key] = value
            if re.search(r"(?i)(?:setupvars\.bat|setupvars\.ps1)", command):
                self.env.pop("PYTHONHOME", None)
        finally:
            cwd_file.unlink(missing_ok=True)
            env_file.unlink(missing_ok=True)
        self._refresh_package_binary()
        return stdout

    def _refresh_package_binary(self):
        candidates = (list(self.cwd.glob("*/ovms.exe")) + list(self.cwd.glob("**/ovms/ovms.exe"))
                  + list(self.cwd.glob("**/ovms/bin/ovms")))
        for candidate in candidates:
            if candidate.resolve() == (self.binary.resolve() if self.binary else None):
                continue
            package_root = candidate.parent
            python_dir = package_root / "python"
            python_scripts = python_dir / "Scripts"
            if python_dir.is_dir():
                self.server_env.pop("PYTHONHOME", None)
                self.server_env.pop("PYTHONPATH", None)
                package_path = os.pathsep.join([
                    str(package_root), str(python_dir), str(python_scripts),
                    self.server_env.get("PATH", ""),
                ])
                self.server_env["PATH"] = package_path
            self.package_binary = candidate.resolve()
            self.binary = candidate.resolve()
            return

    def _run_in_container(self, command):
        marker = "__OVMS_DOC_CWD__"
        script = f"set -e; set -o pipefail; {command}\nprintf '\\n{marker}'; pwd"
        invocation = ["docker", "exec", "-w", self.container_cwd, self.container_shell,
                      "bash", "-lc", script]
        result = subprocess.run(invocation, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=self.timeout)
        stdout, separator, directory = result.stdout.rpartition(marker)
        if result.returncode:
            self._record_execution("CONTAINER COMMAND", command, result.returncode,
                                   stdout=result.stdout, stderr=result.stderr)
            raise AssertionError(f"Container command failed: {command}\n{result.stdout}\n{result.stderr}")
        if separator:
            self.container_cwd = directory.strip()
        self.last_output = stdout + result.stderr
        print(self.last_output, end="")
        self._record_execution("CONTAINER COMMAND", command, result.returncode,
                       stdout=stdout, stderr=result.stderr)
        return stdout

    def _background(self, command, ready=None):
        process = Process()
        process.set_log_silence()
        process.async_run(command, cwd=str(self.cwd), env=self.env)
        self.processes.append(process)
        self.background_commands.append(command)
        self._record_execution("BACKGROUND START", command, "started")
        if ready is not None:
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                path = process.get_stdout_mirror_path()
                if path and Path(path).is_file():
                    output = Path(path).read_text(encoding="utf-8", errors="replace")
                    if re.search(ready, output):
                        self.last_output = output
                        self._record_execution("BACKGROUND READY", command, "ready", stdout=output)
                        return process
                if process.get_exitcode() is not None:
                    raise AssertionError(f"Background process exited before readiness: {command}")
                time.sleep(0.5)
            raise AssertionError(f"Background command did not become ready: {command}")
        return process

    def _prepare_scaling(self, command):
        if "lscpu | grep node" in command:
            topology = subprocess.run(["lscpu", "-p=CPU,NODE"], capture_output=True,
                                      text=True, check=True).stdout
            nodes = {row[1] for row in csv.reader(line for line in topology.splitlines()
                                                if not line.startswith("#")) if len(row) == 2}
            match = re.search(r"grep node(\d+)", command)
            if match and match.group(1) not in nodes:
                return None
        match = re.search(r"--device /dev/dri/(renderD\d+)", command)
        if match and not Path("/dev/dri", match.group(1)).exists():
            return None
        if command.startswith("docker run ") and "nginx" in command:
            source = REPO_ROOT / "demos/continuous_batching/scaling/nginx.conf"
            text = source.read_text(encoding="utf-8")
            for original, assigned in self.ports.items():
                text = text.replace(f"localhost:{original};", f"localhost:{assigned};")
            text = "\n".join(line for line in text.splitlines()
                             if "server localhost:" not in line or
                             any(f"localhost:{port};" in line for port in self.ports.values()))
            (self.cwd / "nginx.conf").write_text(text, encoding="utf-8")
        return command

    def _stage_repository(self, command):
        tokens = shlex.split(command, posix=not self.windows)
        url_index = next(index for index, token in enumerate(tokens) if "github.com/" in token)
        destination = tokens[url_index + 1].strip('"') if len(tokens) > url_index + 1 else "model_server"
        target = (self.cwd / destination).resolve()
        def git_output(directory, *args):
            return subprocess.run(["git", "-C", str(directory), *args], capture_output=True,
                                  text=True, check=True, timeout=self.timeout).stdout
        source_revision = git_output(REPO_ROOT, "rev-parse", "HEAD").strip()
        source_files = set(git_output(REPO_ROOT, "ls-files", "-z").split("\0")) - {""}
        if target.exists():
            origin = subprocess.run(["git", "-C", str(target), "remote", "get-url", "origin"],
                                    capture_output=True, text=True, check=False).stdout.strip()
            if not origin or Path(origin).resolve() != REPO_ROOT:
                raise AssertionError(f"Clone destination is not a staged local checkout: {target}")
            target_revision = git_output(target, "rev-parse", "HEAD").strip()
            target_files = set(git_output(target, "ls-files", "-z").split("\0")) - {""}
            stale = source_revision != target_revision
            for filename in source_files | target_files:
                source_file = REPO_ROOT / filename
                target_file = target / filename
                if source_file.is_symlink() or target_file.is_symlink():
                    same = (source_file.is_symlink() and target_file.is_symlink() and
                            os.readlink(source_file) == os.readlink(target_file))
                elif not source_file.is_file() and not target_file.is_file():
                    same = True
                else:
                    same = (source_file.is_file() and target_file.is_file() and
                            filecmp.cmp(source_file, target_file, shallow=False))
                if not same:
                    stale = True
                    break
            if stale:
                raise AssertionError(f"Staged local checkout is stale: {target}; use a fresh --doc-work-dir")
            return source_revision
        subprocess.run(["git", "clone", "--shared", "--no-hardlinks", str(REPO_ROOT), str(target)],
                       capture_output=True, text=True, check=True, timeout=self.timeout)
        deleted = set(git_output(REPO_ROOT, "diff", "HEAD", "--diff-filter=D", "--name-only", "-z").split("\0")) - {""}
        for filename in deleted:
            target_file = target / filename
            if target_file.is_file() or target_file.is_symlink():
                target_file.unlink()
        for filename in source_files:
            source = REPO_ROOT / filename
            if filename and source.is_file() and not source.is_symlink():
                destination_file = target / filename
                destination_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination_file)
        return source_revision

    @staticmethod
    def _local_source(url):
        if "raw.githubusercontent.com/openvinotoolkit/model_server/" not in url:
            return None
        for directory in ("demos", "docs", "src", "tests", "tools", "extras"):
            marker = f"/{directory}/"
            if marker in url:
                path = REPO_ROOT / url[url.index(marker) + 1:]
                if path.is_file() and path.resolve().is_relative_to(REPO_ROOT):
                    return path
        return None

    def _assign_ports(self, command):
        if command.startswith("docker run ") and "bluenviron/mediamtx" in command:
            published_port = re.search(
                r"(?<!\S)(?:-p|--publish)(?:=|\s+)(?P<host>\d+):(?P<container>\d+)", command
            )
            if published_port:
                original = published_port.group("host")
                assigned = self.ports.setdefault(original, str(probe_port(0)))
                return (command[:published_port.start("host")] + assigned +
                        command[published_port.end("host"):])
        if command.startswith(("ovms", "docker run ", "mcpo ")):
            for match in re.finditer(r"--(?:rest_port|port)(?:=|\s+)(\d+)", command):
                original = match.group(1)
                if original not in self.ports:
                    self.ports[original] = str(probe_port(0))
        for original, assigned in self.ports.items():
            command = re.sub(rf"(?<=:)\b{original}\b", assigned, command)
            command = re.sub(rf"((?:--(?:rest_port|port|grpc_port|http_port|rest-port|grpc-port|http-port)|-p)(?:=|\s+)){original}(?=[:\s]|$)",
                             lambda match: match.group(1) + assigned, command)
        return command

    def _run_cached_model(self, command, run, container_root=None):
        source = re.search(r"(?i)--source_model(?:=|\s+)[\"']?(OpenVINO/[\w.-]+-ov)(?=[\"'\s]|$)", command)
        result = run(command)
        repository = re.search(r"(?i)--model_repository_path(?:=|\s+)[\"']?/ovms-doc-cache(?=[\"'\s]|$)", command)
        if source and repository and container_root and container_root.resolve() == self.model_cache:
            self.cached_models.add(source.group(1))
            self._record_execution("MODEL CACHE", source.group(1), "direct", stdout=str(self.model_cache))
        return result

    def _start_cached_binary(self, command):
        source = re.search(r"(?i)--source_model(?:=|\s+)[\"']?(OpenVINO/[\w.-]+-ov)(?=[\"'\s]|$)", command)
        repository = re.search(r'''(?i)(--model_repository_path(?:=|\s+))(?:"([^"]+)"|'([^']+)'|(\S+))''', command)
        task = re.search(r"(?i)--task(?:=|\s+)[\"']?([\w]+)", command)
        unsafe = re.search(r"(?i)--(?:overwrite_models|weight-format|gguf_filename|draft_source_model|revision|lora\S*)\b", command)
        if not source or not repository or unsafe or (task and task.group(1).lower() not in {"text_generation", "image_generation"}):
            return self._start_binary(command)
        repository_path = next(value for value in repository.groups()[1:] if value is not None)
        if not (self.cwd / repository_path).resolve().is_relative_to(self.work_dir):
            return self._start_binary(command)
        self.model_cache.mkdir(parents=True, exist_ok=True)
        quoted_cache = f'"{self.model_cache}"' if self.windows else shlex.quote(str(self.model_cache))
        command = command[:repository.start()] + repository.group(1) + quoted_cache + command[repository.end():]
        self._record_execution("MODEL CACHE", source.group(1), "direct", stdout=str(self.model_cache))
        result = self._start_binary(command)
        self.cached_models.add(source.group(1).replace("\\", "/"))
        return result

    def _isolate_docker_model_mounts(self, command):
        if not command.startswith("docker run ") or not re.search(r"openvino/model_server:", command):
            return command
        source = re.search(r"(?i)--source_model(?:=|\s+)[\"']?OpenVINO/[\w.-]+-ov(?=[\"'\s]|$)", command)
        repository = re.search(r"(?i)--model_repository_path(?:=|\s+)[\"']?/models/?(?=[\"'\s]|$)", command)
        task = re.search(r"(?i)--task(?:=|\s+)[\"']?([\w]+)", command)
        unsafe = re.search(r"(?i)--(?:overwrite_models|weight-format|gguf_filename|draft_source_model|revision|lora\S*)\b", command)
        cacheable = source and repository and not unsafe and (not task or task.group(1).lower() in {"text_generation", "image_generation"})
        if not cacheable and self.cwd not in self.cached_docker_directories:
            return command
        if not self.cwd.resolve().is_relative_to(self.work_dir):
            return command
        pattern = re.compile(
            r'''(?P<flag>(?:-v|--volume)(?:=|\s+))(?P<quote>["']?)'''
            r'''(?:\$\(pwd\)|\$\{PWD\}|\$PWD|\$\{HOME\}|\$HOME)/models'''
            r'''(?P<target>:/[\w./-]+(?::(?:rw|ro))?)(?P=quote)(?=\s|$)'''
        )
        local_config = self.cwd / "models"
        result = pattern.sub(lambda match: match.group("flag") +
                             shlex.quote(str(local_config) + match.group("target")), command)
        if cacheable and result != command:
            self.cached_docker_directories.add(self.cwd)
        if result != command:
            self.model_cache.mkdir(parents=True, exist_ok=True)
            local_config.mkdir(parents=True, exist_ok=True)
            result = result.replace("docker run ",
                                    "docker run -v " + shlex.quote(str(self.model_cache) + ":/ovms-doc-cache") + " ", 1)
            if cacheable:
                result = re.sub(r"(?i)(--model_repository_path(?:=|\s+))([\"']?)/models/?(?=[\"'\s]|$)",
                                r"\g<1>\g<2>/ovms-doc-cache", result)
            path_pattern = re.compile(r'''(?i)(--model_path(?:=|\s+))(?:"([^"]+)"|'([^']+)'|(\S+))''')
            def cached_container_path(match):
                model_path = next(value for value in match.groups()[1:] if value is not None)
                prefix = "/models/"
                if not model_path.startswith(prefix) or model_path[len(prefix):] not in self.cached_models:
                    return match.group(0)
                return f'{match.group(1)}/ovms-doc-cache/{model_path[len(prefix):]}'
            result = path_pattern.sub(cached_container_path, result)
            if "--add_to_config" in result:
                def shared_container_path(match):
                    model_path = next(value for value in match.groups()[1:] if value is not None)
                    normalized = model_path.replace("\\", "/")
                    if normalized not in self.cached_models:
                        return match.group(0)
                    return f'{match.group(1)}/ovms-doc-cache/{normalized}'
                result = path_pattern.sub(shared_container_path, result)
        return result

    def _docker_model_root(self, command):
        tokens = shlex.split(command)
        for index, token in enumerate(tokens):
            if token in {"-v", "--volume"} and index + 1 < len(tokens):
                volume = tokens[index + 1]
            elif token.startswith("--volume="):
                volume = token[len("--volume="):]
            else:
                continue
            host, separator, suffix = volume.rpartition(":/ovms-doc-cache")
            if separator and suffix in {"", ":rw", ":ro"}:
                return Path(host)
        return None

    def _available_devices(self):
        if self.available_devices is not None:
            return self.available_devices
        devices = {"CPU"}
        if self.windows:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "$ErrorActionPreference='Stop'; Get-PnpDevice -PresentOnly | "
                 "Where-Object { $_.Manufacturer -match 'Intel' -and "
                 "($_.Class -eq 'Display' -or $_.FriendlyName -match 'NPU|Neural Processing') } | "
                 "Select-Object Class,FriendlyName | ConvertTo-Json -Compress"],
                capture_output=True, text=True, check=True, timeout=30,
            )
            entries = json.loads(result.stdout) if result.stdout.strip() else []
            if isinstance(entries, dict):
                entries = [entries]
            for kind in ("GPU", "NPU"):
                count = sum((entry.get("Class") == "Display") == (kind == "GPU") for entry in entries)
                if count:
                    devices.add(kind)
                    devices.update(f"{kind}.{index}" for index in range(count))
        else:
            for kind, directory, pattern in (("GPU", Path("/dev/dri"), "renderD*"),
                                             ("NPU", Path("/dev/accel"), "accel*")):
                count = sum(path.is_char_device() for path in directory.glob(pattern))
                if count:
                    devices.add(kind)
                    devices.update(f"{kind}.{index}" for index in range(count))
        self.available_devices = devices
        return devices

    def _prepare_command(self, command):
        command = re.sub(r"^(?:[\w.:/\\-]+[/\\])ovms(?:\.exe)?(?=\s)", "ovms", command)
        install_pattern = r"(^|(?:&&|;)\s*)((?:sudo\s+)?apt-get(?:\s+-[^\s]+)*\s+install)(?=\s|$)"
        def noninteractive_install(match):
            arguments = re.split(r"\s*(?:&&|;)\s*", command[match.end():], maxsplit=1)[0]
            options = shlex.split(match.group(2)) + shlex.split(arguments)
            flags = []
            if not any(option == "--fix-broken" or re.fullmatch(r"-[a-zA-Z]*f[a-zA-Z]*", option)
                       for option in options):
                flags.append("-f")
            if not any(option in {"--yes", "--assume-yes"} or re.fullmatch(r"-[a-zA-Z]*y[a-zA-Z]*", option)
                       for option in options):
                flags.append("-y")
            return match.group(0) + (" " + " ".join(flags) if flags else "")
        command = re.sub(install_pattern, noninteractive_install, command)
        docker = re.match(r"^docker\s+(build|run)\s+", command)
        if docker:
            option = "--build-arg" if docker.group(1) == "build" else "-e"
            tokens = shlex.split(command, posix=not self.windows)
            proxy_options = []
            for name in ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
                if not self.env.get(name):
                    continue
                existing = {f"{option}={name}", f"--env={name}", f"-e{name}"}
                prefixes = (f"{option}={name}=", f"--env={name}=", f"-e{name}=")
                if any(token in existing or token.startswith(prefixes) or
                       (index > 0 and tokens[index - 1] in {option, "--env"} and
                        (token == name or token.startswith(f"{name}=")))
                       for index, token in enumerate(tokens)):
                    continue
                proxy_options.extend((option, name))
            if proxy_options:
                command = command[:docker.end()] + " ".join(proxy_options) + " " + command[docker.end():]
        command = self._assign_ports(command)
        command = self._isolate_docker_model_mounts(command)
        if (not self.windows and self.device == "AUTO" and command.startswith("docker run ") and
                (re.search(r"(?<![\w./-])openvino/model_server(?::[\w.-]+)?(?=\s|$)", command) or
                 self.composed_images.intersection(shlex.split(command)))):
            device_options = []
            groups = set()
            for directory, pattern in ((Path("/dev/dri"), "renderD*"), (Path("/dev/accel"), "accel*")):
                nodes = [node for node in directory.glob(pattern) if node.is_char_device()]
                if not nodes or re.search(rf"--device(?:=|\s+){re.escape(str(directory))}(?:[:/\s]|$)", command):
                    continue
                device_options.extend(("--device", str(directory)))
                groups.update(node.stat().st_gid for node in nodes)
            for group in sorted(groups):
                device_options.extend(("--group-add", str(group)))
            if device_options:
                command = command.replace("docker run ", "docker run " + " ".join(device_options) + " ", 1)
        if not command.startswith("docker "):
            path_pattern = re.compile(r'''(?i)(--model_path(?:=|\s+))(?:"([^"]+)"|'([^']+)'|(\S+))''')
            def cached_local_path(match):
                model_path = next(value for value in match.groups()[1:] if value is not None)
                path = Path(model_path.replace("\\", "/"))
                try:
                    relative = path.resolve().relative_to((self.work_dir / "models").resolve()).as_posix()
                except ValueError:
                    return match.group(0)
                if relative not in self.cached_models:
                    return match.group(0)
                return f'{match.group(1)}"{self.model_cache / Path(relative)}"'
            command = path_pattern.sub(cached_local_path, command)
        if "--add_to_config" in command and not command.startswith("docker "):
            path_pattern = re.compile(r'''(?i)(--model_path(?:=|\s+))(?:"([^"]+)"|'([^']+)'|(\S+))''')
            def shared_model_path(match):
                model_path = next(value for value in match.groups()[1:] if value is not None)
                normalized = model_path.replace("\\", "/")
                if normalized not in self.cached_models:
                    return match.group(0)
                return f'{match.group(1)}"{self.model_cache / Path(normalized)}"'
            command = path_pattern.sub(shared_model_path, command)
        if (re.search(r"\bdownload_ir_with_tokenizer\.py\b", command)
            and not re.search(r"(?:^|\s)--output_dir(?:\s|=)", command)):
            command += f' --output_dir "{self.work_dir / "models"}"'
        if (self.source_path == REPO_ROOT / "docs/pull_optimum_cli.md" and
                command.startswith(("ovms ", "ovms.exe ", "docker run ")) and
                re.search(r"(?:^|\s)--pull(?:\s|$)", command) and
                not re.search(r"(?:^|\s)--log_level(?:\s|=)", command)):
            command += " --log_level DEBUG"
        if (command.startswith(("ovms ", "ovms.exe ", "docker run "))
            and re.search(r"--source_model(?:\s|=)", command)
            and "--target_device" not in command and "--config_path" not in command
            and self.device in {"CPU", "GPU", "NPU"}):
            command += f" --target_device {self.device}"
        if re.match(r"docker (?:stop|logs|exec|rm)\s", command):
            for original, assigned in self.container_names.items():
                command = re.sub(rf"(?<=\s){re.escape(original)}(?=\s|$)", assigned, command)
        if self.client_environment and re.match(r"^(?:pip3?\s|python3?\s+-m\s+pip\s)", command):
            self.client_python = Path(self.client_environment())
            self.env["PATH"] = str(self.client_python.parent) + os.pathsep + self.env["PATH"]
        for match in re.finditer(r"https://raw\.githubusercontent\.com/[^\s\"']+", command):
            source = self._local_source(match.group())
            if source and command.startswith(("pip", "python")):
                command = command.replace(match.group(), f'"{source}"')
        if self.export_environment and re.search(r"(?:export_model\.py|optimum-cli|convert_tokenizer)", command):
            activate = Path(self.export_environment())
            interpreter = activate.parent / ("python.exe" if self.windows else "python")
            self.env["PATH"] = str(activate.parent) + os.pathsep + self.env["PATH"]
        else:
            interpreter = self.client_python
        command = re.sub(r"^pip3?\s+", lambda match: f'"{interpreter}" -m pip ', command)
        command = re.sub(r"^python3?\s+", lambda match: f'"{interpreter}" ', command)
        if ("person_vehicle_bike_detection.py" in command
                and "--limit_frames" not in command):
            command += " --limit_frames 30"
        if "person_vehicle_bike_detection.py" in command and "--no_show" not in command:
            command += " --no_show"
        if self.windows:
            if (re.match(r"(?i)^curl(?:\.exe)?(?:\s|$)", command)
                    and not re.search(r"(?:^|\s)--ca-native(?:\s|$)", command)):
                command = re.sub(r"(?i)^(curl(?:\.exe)?)", r"\1 --ca-native", command, count=1)
            command = re.sub(r"'(rtsp://[^']+)'", r'"\1"', command)
        if re.search(r"(?:client(?:_stream|_unary)?\.py).*--(?:input_stream|input_video)", command):
            if "--limit_stream_duration" not in command and "--limit_frames" not in command:
                command += " --limit_stream_duration 30"
        if re.search(r"(?:benchmark(?:_serving|_embeddings)?\.py|lm_eval|lmms_eval|aiperf)", command):
            for option in ("--limit", "--num-prompts", "--num_prompts", "--batch_size", "--synthetic_length"):
                command = re.sub(rf"({re.escape(option)}\s+)(\d+)",
                                 lambda match: f"{match.group(1)}{min(int(match.group(2)), 2)}", command)
        return command

    def _wait_for_server(self, command, process=None):
        rest_match = re.search(r"--rest_port(?:=|\s+)(\d+)", command)
        match = rest_match or re.search(r"--port(?:=|\s+)(\d+)", command)
        if not match:
            raise ValueError(f"Server example has no --rest_port or --port: {command}")
        port = int(match.group(1))
        model_match = re.search(r"--model_name(?:=|\s+)([^\s]+)", command)
        model = model_match.group(1).strip('"\'') if model_match else None
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                raise AssertionError(f"OVMS exited ({process.returncode}); see server logs")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    if rest_match:
                        if self._rest_ready(port, "--source_model" in command, model):
                            return
                    else:
                        import tritonclient.grpc as grpcclient
                        from tritonclient.utils import InferenceServerException
                        try:
                            with grpcclient.InferenceServerClient(f"localhost:{port}") as client:
                                if client.is_server_ready(client_timeout=1) and (
                                        not model or client.is_model_ready(model, client_timeout=1)):
                                    return
                        except InferenceServerException as error:
                            if error.status() not in {"StatusCode.UNAVAILABLE", "StatusCode.DEADLINE_EXCEEDED"}:
                                raise
            except OSError:
                time.sleep(0.5)
                continue
            time.sleep(0.5)
        raise AssertionError(f"OVMS did not listen on port {port} within {self.timeout}s")

    @staticmethod
    def _rest_ready(port, require_model, model=None):
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{port}/v2/health/ready", timeout=2) as response:
                if response.status != 200:
                    return False
            if model:
                with opener.open(f"http://127.0.0.1:{port}/v2/models/{quote(model, safe='')}/ready",
                                 timeout=2) as response:
                    if response.status != 200:
                        return False
            if require_model:
                with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                    return bool(json.load(response).get("data"))
            return True
        except (HTTPError, URLError, OSError):
            return False

    def _start_binary(self, command):
        if self.binary is None:
            raise ValueError("This document requires --ovms-binary or OVMS_BINARY")
        if not self.preserve_servers and not CONFIG_COMMANDS.intersection(command.split()):
            self._stop_servers()
        match = re.match(r"(?:\.?[\\/])?ovms(?:\.exe)?\s+(.*)", command, re.DOTALL)
        arguments = match.group(1)
        port_matches = re.findall(r"--(?:rest_port|port)(?:=|\s+)(\d+)", arguments)
        for port in port_matches:
            if probe_port(int(port)) is None:
                raise AssertionError(f"Port {port} is already in use")
        log_path = self.work_dir / f"ovms-{self.server_counter}.log"
        self.server_counter += 1
        log_file = log_path.open("w", encoding="utf-8")
        self.log_files.append(log_file)
        self.server_log_paths.append(log_path)
        if self.windows:
            invocation = f'"{self.binary}" {arguments}'
        else:
            invocation = [str(self.binary), *shlex.split(arguments)]
        process = subprocess.Popen(
            invocation, cwd=self.cwd, env=self.server_env, stdout=log_file, stderr=subprocess.STDOUT,
            start_new_session=not self.windows,
        )
        self.servers.append(process)
        self._record_execution("OVMS START", command,
                               f"started (pid={process.pid}; full log={log_path.name})")
        if port_matches:
            try:
                self._wait_for_server(command, process)
                self._record_execution("OVMS READY", command, "ready")
            except AssertionError as error:
                self._record_execution("OVMS STARTUP ERROR", command, "failed", stderr=str(error))
                raise AssertionError(f"{error}\n{log_path.read_text(encoding='utf-8')}") from error
        else:
            process.wait(timeout=self.timeout)
            self.last_output = log_path.read_text(encoding="utf-8")
            self._record_execution("OVMS EXIT", command, process.returncode, stdout=self.last_output)
            assert process.returncode == 0, self.last_output

    def run_block(self, block):
        """Execute a code block; output/text/JSON blocks are never shell input."""
        print(f"\nDocumentation line {block.line} ({block.language}):\n{block.content}")
        self._record_execution("DOCUMENTATION BLOCK",
                       f"line {block.line} ({block.language})",
                       "selected", stdout=block.content)
        if block.language == "python":
            script = self.work_dir / f"example-{self.counter}.py"
            self.counter += 1
            script.write_text(self._assign_ports(block.content), encoding="utf-8")
            self._run(f'"{self.client_python}" "{script}"')
            return
        output = []
        for command in shell_commands(block.content, self.windows):
            if not command or command.startswith(("#", "REM ", "::")):
                continue
            command = re.sub(r"^\$\s+", "", command)
            if self.windows:
                conditional = re.fullmatch(
                    r'(?i)if\s+not\s+exist\s+("[^"]+"|\S+)\s+mkdir\s+("[^"]+"|\S+)\s*', command)
                paths = [value.strip('"') for value in conditional.groups()] if conditional else []
                if paths and all(re.match(r"(?i)^c:[\\/]models(?:[\\/]|$)", path) for path in paths):
                    directories = [self.work_dir / "models" / Path(path[9:].replace("\\", "/").lstrip("/"))
                                   for path in paths]
                    command = f'if not exist "{directories[0]}" mkdir "{directories[1]}"'
                else:
                    command = re.sub(r"\bc:[\\/]models(?=[\\/\"'\s]|$)",
                                     lambda match: (self.work_dir / "models").as_posix(),
                                     command, flags=re.IGNORECASE)
                    command = re.sub(r"(?i)(--model_repository_path(?:=|\s+))/models(?=\s|$)",
                                     lambda match: f'{match.group(1)}"{self.work_dir / "models"}"', command)
            if self.windows:
                if (re.match(r"(?i)^winget(?:\.exe)?\s+install\s+mediamtx(?:\s|$)", command)
                        and shutil.which("mediamtx", path=self.env["PATH"])):
                    self._record_execution("COMMAND", command, "skipped; MediaMTX already installed")
                    continue
                if re.search(r"(?i)(?:^|[\s\\/\"&|])(?:winget(?:\.exe)?\s+install\b|"
                             r"install_ovms_service(?:\.bat)?\b)", command):
                    raise ValueError("System installation commands require an isolated privileged host")
            if command.startswith("git clone ") and "github.com/openvinotoolkit/model_server" in command:
                self.container_shell = None
                revision = self._stage_repository(command)
                print(f"Staged local repository from {REPO_ROOT} at {revision}")
                self._record_execution("COMMAND", command, "staged local repository",
                                       stdout=f"{REPO_ROOT} at {revision}")
                continue
            if command.startswith("git clone ") and "intel-iot-devkit/sample-videos" in command and self.sample_video:
                directory = self.cwd / "sample-videos"
                directory.mkdir(exist_ok=True)
                video = self.sample_video()
                shutil.copy2(video, directory / video.name)
                self._record_execution("COMMAND", command, "reused local sample video",
                                       stdout=str(directory / video.name))
                continue
            if command.startswith("curl "):
                tokens = shlex.split(command, posix=not self.windows)
                source = next((self._local_source(token.strip('"')) for token in tokens
                               if self._local_source(token.strip('"'))), None)
                if source:
                    destination = tokens[tokens.index("-o") + 1].strip('"') if "-o" in tokens else source.name
                    target = self.cwd / destination
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    self._record_execution("COMMAND", command, "reused local source",
                                           stdout=f"{source} -> {target}")
                    continue
            command = self._prepare_command(command)
            if self.mode == "scaling":
                command = self._prepare_scaling(command)
                if command is None:
                    self._record_execution("COMMAND", "scaling command", "skipped by topology")
                    continue
            if re.match(r"^(?:\.?[\\/])?ovms(?:\.exe)?\s+", command):
                self._start_cached_binary(command)
            elif command.startswith("docker run ") and (
                    re.search(r"(?<![\w./-])openvino/model_server(?::[\w.-]+)?(?=\s|$)", command)
                    or self.composed_images.intersection(shlex.split(command, posix=not self.windows))):
                if re.search(r"(?<![\w./-])openvino/model_server(?::[\w.-]+)?(?=\s|$)", command):
                    if not self.image:
                        raise ValueError("Docker documentation examples require --ovms-image")
                    command = re.sub(r"(?<![\w./-])openvino/model_server(?::[\w.-]+)?(?=\s|$)",
                                     lambda match: self.image, command)
                if CONFIG_COMMANDS.intersection(shlex.split(command, posix=not self.windows)):
                    model_root = self._docker_model_root(command)
                    if model_root:
                        self._run_cached_model(command, self._run, model_root)
                    else:
                        self._run(command)
                    output.append(self.last_output)
                    continue
                if not self.preserve_servers:
                    self._stop_servers()
                name = f"ovms-doc-{os.getpid()}-{len(self.containers)}"
                original_name = re.search(r"\s--name(?:=|\s+)(\S+)", command)
                if original_name:
                    self.container_names[original_name.group(1)] = name
                    command = command[:original_name.start()] + command[original_name.end():]
                command = re.sub(r"\s(?:-d|-it|-i|-t)(?=\s|$)", "", command)
                command = re.sub(r"\s--rm(?=\s|$)", "", command)
                command = command.replace("docker run ", f"docker run -d --name {name} ", 1)
                self.containers.append(name)
                self.server_containers.add(name)
                def start_container(container_command):
                    self._run_container(container_command, name)
                    self._wait_for_server(container_command)
                model_root = self._docker_model_root(command)
                if model_root:
                    self._run_cached_model(command, start_container, model_root)
                else:
                    start_container(command)
            elif command.startswith("docker run "):
                name = f"ovms-doc-service-{os.getpid()}-{len(self.containers)}"
                original_name = re.search(r"\s--name(?:=|\s+)(\S+)", command)
                if original_name:
                    self.container_names[original_name.group(1)] = name
                command = re.sub(r"\s--name(?:=|\s+)\S+", "", command)
                self.containers.append(name)
                if self.mode == "capi" and re.search(r"\s-it\s", command):
                    command = re.sub(r"\s-it\s", " -d -t ", command)
                    command = command.replace("docker run ", f"docker run --name {name} ", 1)
                    self._run_container(command, name)
                    self.container_cwd = self._run(f"docker exec {name} pwd").strip()
                    self.container_shell = name
                elif re.search(r"\s-d\b", command):
                    command = command.replace("docker run ", f"docker run --name {name} ", 1)
                    self._run_container(command, name)
                else:
                    self.containers.remove(name)
                    command = re.sub(r"\s(?:-it|-i|-t)(?=\s|$)", "", command)
                    self._run(command)
            elif command.startswith("mcpo "):
                port_match = re.search(r"--port(?:=|\s+)(\d+)", command)
                if not port_match:
                    raise ValueError("The mcpo example requires an explicit --port")
                process = self._background(command)
                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    if process.get_exitcode() is not None:
                        raise AssertionError(f"mcpo exited before readiness: {command}")
                    try:
                        with socket.create_connection(("127.0.0.1", int(port_match.group(1))), timeout=1):
                            break
                    except OSError:
                        time.sleep(0.5)
                else:
                    raise AssertionError(f"mcpo did not become ready: {command}")
            elif command.startswith("mediamtx"):
                if not shutil.which("mediamtx", path=self.env["PATH"]):
                    raise ValueError("The existing RTSP scenario requires mediamtx on PATH")
                port = self.ports.setdefault("8554", str(probe_port(0)))
                configuration = self.work_dir / "mediamtx.yml"
                configuration.write_text(f"rtspAddress: :{port}\nrtspTransports: [tcp]\n"
                                         "paths:\n  all_others:\n", encoding="utf-8")
                command += f' "{configuration}"'
                self._background(command)
                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    try:
                        with socket.create_connection(("127.0.0.1", int(port)), timeout=1):
                            break
                    except OSError:
                        time.sleep(0.5)
                else:
                    raise AssertionError("MediaMTX did not become ready")
            elif command.startswith("ffmpeg ") and "rtsp://" in command:
                command = re.sub(r"-t\s+\d+", "-t 30", command)
                self._background(command)
            elif command.startswith("cd ") and "&&" not in command:
                directory = command[3:].strip().strip('"')
                self.cwd = (self.cwd / directory).resolve()
                if not self.cwd.is_dir():
                    raise AssertionError(f"Working directory does not exist: {self.cwd}")
                self._record_execution("COMMAND", command, "0", stdout=str(self.cwd))
            elif command.startswith("mkdir ") and "&&" not in command:
                directory = command[6:].removeprefix("-p ").strip().strip('"')
                directory = os.path.expandvars(directory)
                (self.cwd / directory).mkdir(parents=True, exist_ok=True)
                self._record_execution("COMMAND", command, "0", stdout=str(self.cwd / directory))
            else:
                self._run(command)
                if re.search(r"\bcompose\.py(?:\s|$)", command):
                    output_name = re.search(r'''(?:--output-name|-o)(?:=|\s+)(?:"([^"]+)"|'([^']+)'|(\S+))''', command)
                    self.composed_images.add(next(value for value in output_name.groups() if value is not None)
                                             if output_name else "ovms-custom")
            output.append(self.last_output)
        if block.expected:
            actual = "\n".join(output).replace("\\", "/")
            if self.mode == "capi" and "Incorrect result of inference" in actual:
                raise AssertionError("C API example returned incorrect inference results")
            if "classification_using_paddlepaddle_model.py" in block.content:
                prediction = re.compile(r"(?m)^probability:\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*=>\s*(\S+)\s*$")
                expected_predictions = prediction.findall(block.expected)
                actual_predictions = prediction.findall(actual)
                if (not expected_predictions or len(actual_predictions) != len(expected_predictions) or
                        actual_predictions[0][1] != expected_predictions[0][1] or
                        any(float(current[0]) < float(next_prediction[0])
                            for current, next_prediction in zip(actual_predictions, actual_predictions[1:]))):
                    raise AssertionError(f"Unexpected PaddlePaddle classification output:\n{actual}")
                return
            if "face_detection.py" in block.content and "--help" not in block.content:
                validate_face_detections(block.expected, actual)
                if "--output_dir" in block.content:
                    paths = re.findall(r"saving result to\s+([^\r\n]+)", actual)
                    if not paths or any(not (self.cwd / path.strip()).is_file() for path in paths):
                        raise AssertionError("Face detection did not create its documented result images")
                return
            for expected in block.expected.splitlines():
                expected = " ".join(expected.split()).replace("\\", "/")
                if not expected or expected in {"optional arguments:", "options:"}:
                    continue
                classification = re.fullmatch(r"(.+) classified as (\d+) (.+)", expected)
                if classification:
                    image, label_id, label = classification.groups()
                    mismatch = (rf"(?m)^{re.escape(image)} classified as \d+ .+?,? should be "
                                rf"{re.escape(label_id)} {re.escape(label)}\s*$")
                    if re.search(mismatch, actual):
                        continue
                expected = re.sub(r'''(?i)(\bversion\b["']?\s*:\s*["']?)\d+(?:\.[\w-]+)+''',
                                  r'\1__OVMS_VERSION__', expected)
                pattern = re.escape(expected)
                pattern = pattern.replace("__OVMS_VERSION__", r"\d+(?:\.[\w-]+)+")
                pattern = pattern.replace(r"\.\.\.", ".*")
                pattern = re.sub(r"\d+(?:\\\.\d+)?", r"[0-9.]+", pattern)
                pattern = pattern.replace(r"\ ", r"\s+")
                pattern = pattern.replace(r"\)", r"\s*\)")
                if not re.search(pattern, actual):
                    raise AssertionError(f"Expected output not found: {expected}\nActual output:\n{actual}")

    def run_document(self, path):
        self.source_path = Path(path)
        self._record_execution("DOCUMENT", str(self.source_path), "started")
        blocks = code_blocks(path, self.windows)
        executed = 0
        skipped_section = None
        missing = set()
        scaling_section = None
        for block in blocks:
            if block.language == "python" and not self.include_python:
                continue
            devices = set()
            for heading in reversed(block.section):
                devices = {device for device in ("CPU", "GPU", "NPU")
                           if re.search(rf"\b{device}\b", heading)}
                if devices:
                    break
            target_device = re.search(
                r"--target_device(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))",
                block.content,
            )
            if target_device:
                value = next(group for group in target_device.groups() if group is not None)
                devices.update(re.findall(r"\b(?:CPU|GPU|NPU)\b", value.upper()))
            if self.device == "AUTO":
                if block.section != skipped_section:
                    missing = set()
                if target_device:
                    required = set(re.findall(r"\b(?:CPU|GPU|NPU)(?:\.\d+)?\b", value.upper()))
                    available = self._available_devices() if required - {"CPU"} else {"CPU"}
                    if value.upper().startswith("AUTO:") and required & available:
                        missing = set()
                    else:
                        missing = required - available
                    skipped_section = block.section if missing else None
                if missing:
                    reason = f"Unavailable device(s): {', '.join(sorted(missing))}"
                    print(f"Skipping documentation line {block.line}: {reason}")
                    self._record_execution("DOCUMENTATION BLOCK", f"line {block.line} ({block.language})",
                                           f"skipped; {reason}")
                    self.skipped_device_sections.append((block.line, reason))
                    continue
            if devices and self.device != "AUTO" and self.device not in devices:
                continue
            if self.mode == "scaling":
                section = block.section[:2]
                if scaling_section is not None and section != scaling_section:
                    self.close(verify_removal=True)
                    self.ports.clear()
                    self.container_names.clear()
                scaling_section = section
            if self.mode == "scaling" and block.expected:
                block = CodeBlock(block.language, block.content, block.line, section=block.section)
            self.run_block(block)
            executed += 1
        return executed