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

"""Fast, offline checks for the documentation execution layer."""

import os
import re
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from .runner import (REPO_ROOT, CodeBlock, DocumentationRunner, code_blocks, resolve_binary,
                     shell_commands, shell_example, validate_face_detections)
from .coverage import coverage_mode
from .conftest import discover_documents
from .fixtures import client_python
from tests.functional.constants.paths import Paths


def test_discover_repository_documents(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    for filename in ("README.md", "docs/guide.md", "demos/demo/README.md", "ignored/private.md",
                     "external/nested.md", ".github/template.md",
                     "documentation_tests/package/thirdparty-licenses/README.md",
                     "custom-work/output/README.md"):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Document\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path / "external")], check=True)
    assert discover_documents(tmp_path, tmp_path / "custom-work") == [
        "README.md", "demos/demo/README.md", "docs/guide.md"]


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_ci_selects_changed_documentation_and_demos(tmp_path, platform):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash is required for the Jenkins page selector")
    repo = tmp_path / "work tree"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for filename in ("docs/changed.md", "docs/deleted.md", "docs/unchanged.md",
                     "demos/example/README.md", "demos/example/python/client.py",
                     "demos/other/README.md"):
        path = repo / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original\n", encoding="utf-8")
    git = ["git", "-C", str(repo)]
    commit = git + ["-c", "user.name=Documentation Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-q", "-m"]
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(commit + ["base"], check=True)
    (repo / "docs/changed.md").write_text("changed prose\n", encoding="utf-8")
    (repo / "docs/deleted.md").unlink()
    (repo / "demos/example/README.md").write_text("changed demo page\n", encoding="utf-8")
    (repo / "demos/example/python/client.py").write_text("changed demo\n", encoding="utf-8")
    (repo / "demos/new").mkdir()
    (repo / "demos/new/README.md").write_text("new page\n", encoding="utf-8")
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(commit + ["changes"], check=True)
    selector = REPO_ROOT / "ci/check_md_code_changes.sh"
    changed = subprocess.run(git + ["diff", "--name-only", "HEAD^", "HEAD"],
                             capture_output=True, text=True, check=True).stdout
    result = subprocess.run([bash, str(selector), platform], cwd=repo, input=changed,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["demos/example/README.md", "demos/new/README.md", "docs/changed.md"]
    empty = subprocess.run([bash, str(selector), platform], cwd=repo,
                           input="docs/deleted.md\nsrc/server.cpp\n", capture_output=True, text=True, check=False)
    assert empty.returncode == 0, empty.stderr
    assert not empty.stdout
    invalid = subprocess.run([bash, str(selector), "invalid-platform"], cwd=repo, input=changed,
                             capture_output=True, text=True, check=False)
    assert invalid.returncode != 0


def test_platform_selection(tmp_path):
    page = tmp_path / "README.md"
    page.write_text("```bash\necho linux\n```\n```bat\necho windows\n```\n"
                    "```console\necho both\n```\n```python\nprint('client')\n```\n"
                    "```text\nnot executable\n```\n", encoding="utf-8")
    assert [block.language for block in code_blocks(page, True)] == ["bat", "console", "python"]
    assert [block.language for block in code_blocks(page, False)] == ["bash", "console", "python"]
    assert code_blocks(page, True)[0].line == 4


def test_myst_platform_blocks(tmp_path):
    page = tmp_path / "README.md"
    page.write_text(":::{tab-item} Ubuntu\n```{code}\necho linux\n```\n:::\n"
                    ":::{tab-item} Windows\n```{code}\necho windows\n```\n:::\n", encoding="utf-8")
    assert code_blocks(page, True)[0].content == "echo windows"
    assert code_blocks(page, False)[0].content == "echo linux"


def test_named_containers_follow_up_commands(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.container_names["ovms"] = "owned-container"
    assert runner._prepare_command("docker stop ovms") == "docker stop owned-container"


def test_server_replacement_preserves_supporting_services(tmp_path, monkeypatch):
    class Background:
        def kill(self, **kwargs):
            raise AssertionError("Supporting process must survive an OVMS replacement")

    runner = DocumentationRunner(tmp_path)
    runner.containers = ["model", "mcp"]
    runner.server_containers = {"model"}
    background = Background()
    runner.processes = [background]
    commands = []
    monkeypatch.setattr(
        subprocess, "run",
        lambda command, **kwargs: (commands.append(command) or
                                   subprocess.CompletedProcess(command, 0, stdout="container log\n", stderr="")),
    )
    runner._stop_servers()
    assert commands == [["docker", "logs", "model"], ["docker", "rm", "-f", "model"]]
    assert runner.containers == ["mcp"]
    assert runner.processes == [background]
    assert "container log" in (tmp_path / "docker-model.log").read_text(encoding="utf-8")


def test_scaling_scenarios_cleanup_servers_and_ports(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Scaling\n## CPU scenario\n### Servers\n```bash\necho cpu\n```\n"
                    "### Load balancer\n```bash\necho nginx\n```\n"
                    "## GPU scenario\n### Servers\n```bash\necho gpu\n```\n"
                    "## Multi GPU scenario\n```bash\necho multi\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path, preserve_servers=True)
    runner.mode = "scaling"
    events = []

    def run_block(block):
        value = block.content.strip()
        events.append(value)
        if value == "echo cpu":
            runner.containers.append("cpu-server")
            runner.server_containers.add("cpu-server")
            runner.ports["8003"] = "38739"
        elif value == "echo nginx":
            assert runner.containers == ["cpu-server"]
            runner.containers.append("nginx")
        elif value == "echo gpu":
            assert not runner.containers
            assert not runner.ports
            runner.containers.append("gpu-server")
            runner.server_containers.add("gpu-server")
            runner.ports["8003"] = "38740"
        elif value == "echo multi":
            assert not runner.containers
            assert not runner.ports

    def close(verify_removal=False):
        assert verify_removal
        events.append(("close", tuple(runner.containers)))
        runner.containers.clear()
        runner.server_containers.clear()

    monkeypatch.setattr(runner, "run_block", run_block)
    monkeypatch.setattr(runner, "close", close)
    assert runner.run_document(page) == 4
    assert events == ["echo cpu", "echo nginx", ("close", ("cpu-server", "nginx")),
                      "echo gpu", ("close", ("gpu-server",)), "echo multi"]


def test_scaling_scenario_stops_when_container_removal_fails(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Scaling\n## CPU scenario\n```bash\necho cpu\n```\n"
                    "## GPU scenario\n```bash\necho gpu\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path, preserve_servers=True)
    runner.mode = "scaling"
    events = []

    def run_block(block):
        events.append(block.content.strip())
        runner.containers.append("cpu-server")
        runner.server_containers.add("cpu-server")

    def run(command, **kwargs):
        if command[1] == "rm":
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="removal denied")
        return subprocess.CompletedProcess(command, 0, stdout="server log", stderr="")

    monkeypatch.setattr(runner, "run_block", run_block)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(AssertionError, match="removal denied"):
        runner.run_document(page)
    assert events == ["echo cpu"]
    assert runner.containers == ["cpu-server"]


def test_scaling_readme_isolates_cpu_and_gpu_groups(tmp_path, monkeypatch):
    page = REPO_ROOT / "demos/continuous_batching/scaling/README.md"
    runner = DocumentationRunner(tmp_path, preserve_servers=True)
    runner.mode = "scaling"
    runner.available_devices = {"CPU", "GPU", "GPU.0", "GPU.1"}
    removed = []
    assigned = []

    def run_block(block):
        if "docker run --cpuset-cpus" in block.content:
            assigned.append(runner._assign_ports("docker run -p 8003:8003 image --rest_port 8003"))
            runner.containers.append("cpu-server")
            runner.server_containers.add("cpu-server")
        elif "docker run --device /dev/dri/renderD128" in block.content:
            assert removed == ["cpu-server", "cpu-nginx"]
            assigned.append(runner._assign_ports("docker run -p 8003:8003 image --rest_port 8003"))
            runner.containers.append("gpu-server")
            runner.server_containers.add("gpu-server")
        elif "docker run -v $(pwd)/nginx.conf" in block.content:
            runner.containers.append("cpu-nginx" if "cpu-server" in runner.containers else "gpu-nginx")

    def run(command, **kwargs):
        if command[1] == "rm":
            removed.append(command[-1])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(runner, "run_block", run_block)
    monkeypatch.setattr(subprocess, "run", run)
    ports = iter([38739, 38740])
    monkeypatch.setattr("tests.documentation.runner.probe_port", lambda port: next(ports))

    assert runner.run_document(page)
    assert ["--rest_port 38739" in assigned[0], "--rest_port 38740" in assigned[1]] == [True, True]
    assert removed == ["cpu-server", "cpu-nginx", "gpu-server", "gpu-nginx"]


def test_embedded_output_is_not_executed(tmp_path):
    page = tmp_path / "README.md"
    page.write_text("```console\npython client.py --help\nusage: client.py [-h]\n"
                    "options:\n  -h show help\n```", encoding="utf-8")
    block = code_blocks(page, True)[0]
    assert block.content == "python client.py --help"
    assert block.expected.startswith("usage:")
    assert shell_example("[INFO] server loaded")[0] == ""


def test_directory_tree_is_not_command_output(tmp_path):
    page = tmp_path / "README.md"
    page.write_text("```console\nmkdir model\n```\nDirectory structure:\n"
                    "```console\nmodel\n└── 1\n    └── model.xml\n```\n", encoding="utf-8")
    blocks = code_blocks(page, True)
    assert len(blocks) == 1
    assert not blocks[0].expected


def test_windows_xcopy_is_a_command():
    content = "xcopy /s /e /q /y ..\\source .\\destination\\"
    assert shell_example(content, windows=True)[0] == content
    assert list(shell_commands(content + "\necho done", windows=True)) == [content, "echo done"]


def test_windows_quoted_directory_with_trailing_backslash():
    command = 'if not exist "c:\\models\\audio\\" mkdir "c:\\models\\audio"'
    assert list(shell_commands(command + "\necho done", windows=True)) == [command, "echo done"]
    assert shell_example(command + "\necho done", windows=True)[0] == command + "\necho done"


def test_windows_embedded_python_is_a_command():
    command = r"ovms\python\python -m pip install -r requirements.txt"
    assert shell_example(command, windows=True) == (command, "")


def test_mcpo_is_recognized_as_command():
    content = "pip install mcpo\npip install mcp_weather_server\nmcpo --port 9000 -- python -m mcp_weather_server"
    assert shell_example(content, windows=True) == (content, "")


def test_export_examples_keep_options_on_windows():
    page = REPO_ROOT / "demos/common/export_models/README.md"
    blocks = code_blocks(page, windows=True)
    for option in ("--truncate", "--num_streams 2", "--max_resolution 2048x2048"):
        assert any("export_model.py" in block.content and option in block.content and
                   "--source_model" in block.content for block in blocks)


def test_mcpo_runs_as_managed_background_service(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    commands = []

    class ProcessStub:
        def get_exitcode(self):
            return None

    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(runner, "_background", lambda command: commands.append(command) or ProcessStub())
    monkeypatch.setattr("tests.documentation.runner.socket.create_connection", lambda *args, **kwargs: Connection())
    runner.run_block(CodeBlock("console", "mcpo --port 9000 -- python -m mcp_weather_server", 1))
    assert len(commands) == 1
    assert f'--port {runner.ports["9000"]}' in commands[0]


@pytest.mark.skipif(os.name != "nt", reason="Windows shell environment")
def test_windows_shell_path_updates_server_environment(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner._run('set "PATH=C:\\doc-test;%PATH%"')
    assert runner.env["PATH"].startswith("C:\\doc-test;")
    assert runner.server_env["PATH"] == runner.env["PATH"]
    assert "Path" not in runner.server_env


@pytest.mark.skipif(os.name != "nt", reason="Windows shell environment")
def test_windows_setupvars_path_does_not_duplicate_environment_key(tmp_path):
    binary = tmp_path / "ovms.exe"
    binary.touch()
    (tmp_path / "setupvars.bat").write_text('@echo off\nset "PATH=C:\\old-package;%PATH%"\n', encoding="utf-8")
    runner = DocumentationRunner(tmp_path, binary=binary)
    assert [key for key in runner.server_env if key.upper() == "PATH"] == ["PATH"]
    runner._run('set "PATH=C:\\new-package;%PATH%"')
    assert [key for key in runner.server_env if key.upper() == "PATH"] == ["PATH"]
    assert runner.server_env["PATH"].startswith("C:\\new-package;")


def test_existing_coverage_is_preserved():
    assert coverage_mode("demos/continuous_batching/scaling/README.md", True) == "sanity"
    assert coverage_mode("demos/continuous_batching/scaling/README.md", False) == "scaling"
    assert coverage_mode("demos/audio/README.md", True) == "audio"
    assert coverage_mode("demos/continuous_batching/accuracy/README.md", False) == "sanity"
    assert coverage_mode("demos/omni/README.md", False) == "sanity"
    assert coverage_mode("docs/developer_guide.md", False) == "sanity"
    assert coverage_mode("docs/image_generation/reference.md", False) == "manual"
    assert coverage_mode("docs/windows_service.md", True) == "manual"
    assert coverage_mode("docs/windows_developer_guide.md", True) == "manual"
    assert coverage_mode("docs/deploying_server_baremetal.md", True) == "manual"
    assert coverage_mode("extras/llama_swap/README.md", True) == "manual"
    assert coverage_mode("demos/embeddings/README.md", True) == "manual"
    assert coverage_mode("demos/real_time_stream_analysis/python/README.md", True) == "manual"
    assert coverage_mode("docs/test_optimum/ovms/thirdparty-licenses/protobuf-README.md", True) == "excluded"


def test_optimum_requirements_use_repository_root():
    assert Path(Paths.LLM_EXPORT_MODELS_REQUIREMENTS).resolve() == (
        REPO_ROOT / "demos/common/export_models/requirements.txt"
    ).resolve()


def test_windows_model_paths_stay_in_workspace(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.windows = True
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    runner.run_block(CodeBlock("console", "echo C:/models/config.json c:\\models\\config.json c:/models-other", 1))
    assert commands == [f"echo {(tmp_path / 'models').as_posix()}/config.json "
                        f"{(tmp_path / 'models').as_posix()}\\config.json c:/models-other"]


@pytest.mark.skipif(os.name != "nt", reason="Windows cmd syntax")
@pytest.mark.parametrize("suffix", ["", r"\cache", r"\cache\nested"])
def test_windows_conditional_model_directory_handles_spaces(tmp_path, suffix):
    runner = DocumentationRunner(tmp_path / "work directory")
    runner.run_block(CodeBlock("bat", f'if not exist c:\\models{suffix} mkdir c:\\models{suffix}', 1))
    assert (runner.work_dir / "models" / suffix.lstrip("\\")).is_dir()


@pytest.mark.skipif(os.name != "nt", reason="Windows cmd syntax")
def test_image_generation_npu_block_creates_cache_directory(tmp_path, monkeypatch):
    page = REPO_ROOT / "demos/image_generation/README.md"
    block = next(block for block in code_blocks(page, windows=True)
                 if "--target_device \"NPU NPU NPU\"" in block.content)
    runner = DocumentationRunner(tmp_path / "work directory")
    commands = []
    monkeypatch.setattr(runner, "_start_binary", commands.append)
    runner.run_block(block)
    assert (runner.work_dir / "models" / "cache").is_dir()
    assert len(commands) == 1
    assert '--target_device "NPU NPU NPU"' in commands[0]


def test_image_generation_local_model_uses_fresh_configuration():
    page = REPO_ROOT / "demos/image_generation/README.md"
    for windows in (True, False):
        blocks = code_blocks(page, windows=windows)
        block = next(block for block in blocks if "Option 2. Serving a pre-downloaded model" in block.section
                     and "--model_path" in block.content)
        assert "--task image_generation" in block.content


def test_image_generation_blend_examples_are_self_contained(monkeypatch):
    page = REPO_ROOT / "demos/image_generation/README.md"
    requests = []
    class Client:
        def __init__(self, **kwargs):
            self.images = self

        def generate(self, **kwargs):
            requests.append(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=Client))
    for windows in (True, False):
        blocks = code_blocks(page, windows=windows)
        deployment = next(block for block in blocks if "--source_loras" in block.content)
        assert "blend=@xray:0.5+@ukiyo:0.4" in deployment.content
        examples = [block for block in blocks if block.language == "python" and 'model="blend"' in block.content]
        assert len(examples) == 2
        for block in examples:
            exec(compile(block.content, str(page), "exec"), {})
    assert len(requests) == 4
    assert all(request["model"] == "blend" for request in requests)


def test_windows_windows_pull_path_is_not_unix(tmp_path):
    page = Path(REPO_ROOT) / "docs/pull_optimum_cli.md"
    text = page.read_text(encoding="utf-8")
    windows_section = text[text.index("## Pulling the models"):text.index("Check [parameters page")]
    concrete_paths = re.findall(r"(?m)^ovms .*model_repository_path ([^\s]+)", windows_section)
    concrete_paths = [path for path in concrete_paths if not path.startswith("<")]
    assert concrete_paths
    assert "/models" not in concrete_paths
    assert all(path.lower().startswith("c:") for path in concrete_paths)


def test_windows_unix_style_repository_path_is_isolated(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.windows = True
    commands = []
    monkeypatch.setattr(runner, "_start_binary", commands.append)
    runner.run_block(CodeBlock("bat", "ovms --pull --model_repository_path /models --source_model model", 1))
    assert f'--model_repository_path "{tmp_path / "models"}"' in commands[0]


@pytest.mark.parametrize("command", ["winget install mediamtx --silent", r".\ovms\install_ovms_service.bat"])
def test_windows_system_installation_is_not_run(tmp_path, monkeypatch, command):
    runner = DocumentationRunner(tmp_path)
    runner.windows = True
    monkeypatch.setattr(runner, "_run", lambda value: pytest.fail(f"Executed installer: {value}"))
    if "winget install mediamtx" in command:
        monkeypatch.setattr("tests.documentation.runner.shutil.which", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="isolated privileged host"):
        runner.run_block(CodeBlock("bat", command, 1))


def test_preinstalled_mediamtx_needs_no_installer(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.windows = True
    monkeypatch.setattr("tests.documentation.runner.shutil.which", lambda *args, **kwargs: "mediamtx.exe")
    monkeypatch.setattr(runner, "_run", lambda value: pytest.fail(f"Executed installer: {value}"))
    runner.run_block(CodeBlock("bat", "winget install mediamtx --silent", 1))


def test_existing_benchmark_smoke_limits(tmp_path):
    runner = DocumentationRunner(tmp_path)
    command = runner._prepare_command("python benchmark_serving.py --num-prompts 6000 --limit 100")
    assert "--num-prompts 2" in command
    assert "--limit 2" in command
    command = runner._prepare_command("python benchmark.py text2speech --batch_size 1 --synthetic_length 10")
    assert "--batch_size 1" in command
    assert "--synthetic_length 2" in command


def test_embeddings_commands_use_test_workspace(tmp_path):
    runner = DocumentationRunner(tmp_path)
    command = runner._prepare_command("python download_ir_with_tokenizer.py --model_id thenlper/gte-small")
    assert f'--output_dir "{tmp_path / "models"}"' in command
    explicit = runner._prepare_command("python download_ir_with_tokenizer.py --output_dir custom")
    assert explicit.count("--output_dir") == 1
    assert shell_example("mteb run -m model -t task")[0] == "mteb run -m model -t task"


def test_device_sections_are_selected(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Demo\n## CPU\n```console\necho cpu\n```\n"
                    "## GPU\n```console\necho gpu\n```", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.device = "CPU"
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)
    runner.run_document(page)
    assert len(blocks) == 1
    assert "echo cpu" in blocks[0].content


def test_nearest_device_heading_overrides_mixed_title(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# CPU and GPU scaling\n## CPU deployment\n### Start server\n"
                    "```bash\necho cpu\n```\n## Multi GPU deployment\n### Start server\n"
                    "```bash\necho gpu\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.device = "CPU"
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)
    assert runner.run_document(page) == 1
    assert blocks[0].content.strip() == "echo cpu"


def test_device_tabs_are_selected(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Demo\n::::{tab-set}\n::: {tab-item} GPU\n```bash\necho gpu\n```\n:::\n"
                    ":::{tab-item} NPU\n```bash\necho npu\n```\n:::\n::::\n"
                    "```bash\necho common\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.device = "GPU"
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)
    assert runner.run_document(page) == 2
    assert [block.content.strip() for block in blocks] == ["echo gpu", "echo common"]


def test_device_tabs_with_platform_labels_are_selected(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Demo\n::::{tab-set}\n::: {tab-item} Docker (Linux) - GPU\n"
                    "```bash\necho gpu\n```\n:::\n::::\n```bash\necho common\n```\n",
                    encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.device = "CPU"
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)

    assert runner.run_document(page) == 1
    assert [block.content.strip() for block in blocks] == ["echo common"]


def test_os_tabs_are_selected_for_host(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Demo\n::::{tab-set}\n::: {tab-item} Ubuntu 24.04\n"
                    "```bash\necho ubuntu24\n```\n:::\n"
                    ":::{tab-item} Ubuntu 26.04\n```bash\necho ubuntu26\n```\n:::\n"
                    ":::{tab-item} Red Hat Enterprise Linux 9\n```bash\necho redhat9\n```\n:::\n::::\n",
                    encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)

    assert runner.run_document(page) == 1
    assert [block.content.strip() for block in blocks] == ["echo ubuntu24"]


def test_target_device_commands_are_selected(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("```bash\ndocker run image --target_device GPU\n```\n"
                    "```bash\necho common\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.device = "CPU"
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)

    assert runner.run_document(page) == 1
    assert [block.content.strip() for block in blocks] == ["echo common"]


def test_auto_skips_unavailable_explicit_device_and_following_section_commands(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Demo\n```bash\necho setup\n```\n"
                    "## NPU\n```bash\novms --target_device NPU\n```\n"
                    "```bash\necho npu client\n```\n"
                    "## GPU\n```bash\novms --target_device GPU\n```\n"
                    "```bash\necho gpu client\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.available_devices = {"CPU", "GPU"}
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)

    assert runner.run_document(page) == 3
    assert [block.content.strip() for block in blocks] == [
        "echo setup", "ovms --target_device GPU", "echo gpu client"]
    assert len(runner.skipped_device_sections) == 2
    assert "NPU" in runner.skipped_device_sections[0][1]


def test_auto_preserves_commands_before_unavailable_target_in_same_section(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("# Demo\n```bash\necho setup\n```\n"
                    "```bash\novms --target_device NPU\n```\n"
                    "```bash\necho npu client\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.available_devices = {"CPU"}
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)

    assert runner.run_document(page) == 1
    assert [block.content.strip() for block in blocks] == ["echo setup"]


def test_auto_target_with_cpu_fallback_is_not_skipped(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("```bash\novms --target_device AUTO:GPU,CPU\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.available_devices = {"CPU"}
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)

    assert runner.run_document(page) == 1
    assert not runner.skipped_device_sections


def test_auto_skips_missing_indexed_device(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("```bash\novms --target_device HETERO:GPU.0,GPU.1\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.available_devices = {"CPU", "GPU", "GPU.0"}
    monkeypatch.setattr(runner, "run_block", lambda block: pytest.fail("Missing GPU.1 was used"))

    assert runner.run_document(page) == 0
    assert "GPU.1" in runner.skipped_device_sections[0][1]


def test_linux_device_inventory_counts_accelerators(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.windows = False
    node = types.SimpleNamespace(is_char_device=lambda: True)
    monkeypatch.setattr(Path, "glob", lambda path, pattern: iter(
        [node, node] if str(path) == "/dev/dri" else [node] if str(path) == "/dev/accel" else []))

    assert runner._available_devices() == {"CPU", "GPU", "GPU.0", "GPU.1", "NPU", "NPU.0"}


def test_windows_device_inventory_counts_accelerators(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.windows = True
    result = types.SimpleNamespace(stdout='[{"Class":"Display"},{"Class":"ComputeAccelerator"}]')
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)

    assert runner._available_devices() == {"CPU", "GPU", "GPU.0", "NPU", "NPU.0"}


def test_auto_exposes_host_accelerators_to_ovms_containers(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.env = {key: value for key, value in runner.env.items() if not key.lower().endswith("_proxy")}
    render = types.SimpleNamespace(is_char_device=lambda: True, stat=lambda: types.SimpleNamespace(st_gid=123))
    accelerator = types.SimpleNamespace(is_char_device=lambda: True, stat=lambda: types.SimpleNamespace(st_gid=456))
    monkeypatch.setattr(Path, "glob", lambda path, pattern: iter(
        [render] if str(path) == "/dev/dri" else [accelerator] if str(path) == "/dev/accel" else []))

    command = runner._prepare_command("docker run openvino/model_server:latest --source_model example")
    assert "--device /dev/dri" in command
    assert "--device /dev/accel" in command
    assert "--group-add 123" in command
    assert "--group-add 456" in command
    assert "--target_device" not in command
    explicit = runner._prepare_command("docker run --device /dev/dri openvino/model_server:latest")
    assert explicit.count("--device /dev/dri") == 1


def test_existing_illustrative_python_exclusion(tmp_path, monkeypatch):
    page = tmp_path / "README.md"
    page.write_text("```console\necho command\n```\n```python\nillustrative_code()\n```\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.include_python = False
    blocks = []
    monkeypatch.setattr(runner, "run_block", blocks.append)
    assert runner.run_document(page) == 1
    assert blocks[0].language == "console"


def test_local_source_resolution():
    from .runner import REPO_ROOT
    source = DocumentationRunner._local_source(
        "https://raw.githubusercontent.com/openvinotoolkit/model_server/main/"
        "demos/common/export_models/export_model.py")
    assert source == REPO_ROOT / "demos/common/export_models/export_model.py"


def test_staged_repository_does_not_reuse_stale_local_changes(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    demo = source / "demo.py"
    demo.write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "add", "demo.py"], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "initial"], check=True)
    monkeypatch.setattr("tests.documentation.runner.REPO_ROOT", source)
    runner = DocumentationRunner(tmp_path / "work")
    command = "git clone https://github.com/openvinotoolkit/model_server.git"
    runner._stage_repository(command)
    assert (runner.work_dir / "model_server/demo.py").read_text(encoding="utf-8") == "original\n"
    runner._stage_repository(command)
    demo.write_text("updated\n", encoding="utf-8")

    with pytest.raises(AssertionError, match="stale"):
        runner._stage_repository(command)


def test_staged_repository_uses_detached_checkout_and_local_changes(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source"
    source.mkdir()
    git = ["git", "-C", str(source)]
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "demo.py").write_text("committed\n", encoding="utf-8")
    (source / "removed.py").write_text("removed\n", encoding="utf-8")
    subprocess.run(git + ["add", "."], check=True)
    commit = git + ["-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm"]
    subprocess.run(commit + ["initial"], check=True)
    (source / "future.py").write_text("newer branch commit\n", encoding="utf-8")
    subprocess.run(git + ["add", "future.py"], check=True)
    subprocess.run(commit + ["newer commit"], check=True)
    subprocess.run(git + ["checkout", "-q", "--detach", "HEAD^"], check=True)
    (source / "demo.py").write_text("local changes\n", encoding="utf-8")
    (source / "added.py").write_text("new demo\n", encoding="utf-8")
    subprocess.run(git + ["add", "added.py"], check=True)
    subprocess.run(git + ["rm", "-q", "removed.py"], check=True)
    revision = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    monkeypatch.setattr("tests.documentation.runner.REPO_ROOT", source)
    runner = DocumentationRunner(tmp_path / "work")
    block = CodeBlock("bash", "git clone https://github.com/openvinotoolkit/model_server.git", 1)

    runner.run_block(block)
    staged = runner.work_dir / "model_server"
    assert (staged / "demo.py").read_text(encoding="utf-8") == "local changes\n"
    assert (staged / "added.py").read_text(encoding="utf-8") == "new demo\n"
    assert not (staged / "removed.py").exists()
    assert not (staged / "future.py").exists()
    assert subprocess.run(["git", "-C", str(staged), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip() == revision
    assert revision in capsys.readouterr().out
    assert revision in runner.execution_log.read_text(encoding="utf-8")
    runner.run_block(block)

    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(commit + ["updated"], check=True)
    with pytest.raises(AssertionError, match="stale"):
        runner.run_block(block)


def test_docker_pull_is_synchronous(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    runner.env = {key: value for key, value in runner.env.items() if not key.lower().endswith("_proxy")}
    runner.device = "CPU"
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    runner.run_block(CodeBlock("bash", "docker run --rm openvino/model_server:latest --pull "
                              "--source_model OpenVINO/model", 1))
    assert commands == ["docker run --rm local/ovms:test --pull --source_model OpenVINO/model --target_device CPU"]
    assert not runner.containers


def test_docker_proxy_forwarding(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.env.update({"http_proxy": "http://proxy:3128", "https_proxy": "http://proxy:3128",
                       "no_proxy": "localhost"})
    runner.env = {key: value for key, value in runner.env.items() if key not in
                  {"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"}}
    assert runner._prepare_command("docker build --build-arg http_proxy=custom -t client .") == (
        "docker build --build-arg https_proxy --build-arg no_proxy --build-arg http_proxy=custom -t client ."
    )
    assert runner._prepare_command("docker run --env=no_proxy=custom client") == (
        "docker run -e http_proxy -e https_proxy --env=no_proxy=custom client"
    )


@pytest.mark.parametrize("command,expected", [
    ("sudo apt-get install build-essential", "sudo apt-get install -f -y build-essential"),
    ("apt-get install --yes package", "apt-get install -f --yes package"),
    ("apt-get install -f -y package", "apt-get install -f -y package"),
    ("apt-get -yf install package", "apt-get -yf install package"),
    ("apt-get update && sudo apt-get install package", "apt-get update && sudo apt-get install -f -y package"),
    ("apt-get update", "apt-get update"),
])
def test_apt_get_install_is_noninteractive(tmp_path, command, expected):
    assert DocumentationRunner(tmp_path)._prepare_command(command) == expected


def test_managed_ovms_container_is_retained_for_log_collection(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    monkeypatch.setattr(runner, "_wait_for_server", lambda command: None)

    runner.run_block(CodeBlock(
        "bash", "docker run --rm -d -p 9000:9000 openvino/model_server:latest --port 9000", 1
    ))

    assert len(commands) == 1
    assert "--rm" not in commands[0]
    assert commands[0].startswith("docker run -d --name ovms-doc-")
    assert runner.containers == [commands[0].split("--name ", 1)[1].split()[0]]


@pytest.mark.parametrize("image", ["openvino/model_server:latest", "example/service:latest"])
def test_container_name_conflict_removes_and_retries(tmp_path, monkeypatch, image):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    commands = []

    def run(command):
        commands.append(command)
        if len(commands) == 1:
            name = command.split("--name ", 1)[1].split()[0]
            runner.last_output = (f'docker: Error response from daemon: Conflict. The container name "'
                                  f'/{name}" is already in use by container "old-id".')
            raise AssertionError(f"Command failed (125): {command}\n{runner.last_output}")

    monkeypatch.setattr(runner, "_run", run)
    monkeypatch.setattr(runner, "_wait_for_server", lambda command: None)
    runner.run_block(CodeBlock("bash", f"docker run -d {image}", 1))

    assert commands == [commands[0], f"docker rm -f {runner.containers[0]}", commands[0]]


def test_container_other_docker_failure_is_not_retried(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    commands = []

    def run(command):
        commands.append(command)
        runner.last_output = "docker: invalid reference format"
        raise AssertionError(f"Command failed (125): {command}\n{runner.last_output}")

    monkeypatch.setattr(runner, "_run", run)
    with pytest.raises(AssertionError, match="invalid reference format"):
        runner.run_block(CodeBlock("bash", "docker run -d openvino/model_server:latest", 1))
    assert len(commands) == 1


@pytest.mark.parametrize("remove_fails", [True, False])
def test_container_name_conflict_recovery_stops_on_failure(tmp_path, monkeypatch, remove_fails):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    commands = []

    def run(command):
        commands.append(command)
        if command.startswith("docker rm "):
            if remove_fails:
                raise AssertionError("container removal failed")
            return
        name = command.split("--name ", 1)[1].split()[0]
        runner.last_output = f'Conflict. The container name "/{name}" is already in use by container "old-id".'
        raise AssertionError(f"Command failed (125): {command}\n{runner.last_output}")

    monkeypatch.setattr(runner, "_run", run)
    with pytest.raises(AssertionError):
        runner.run_block(CodeBlock("bash", "docker run -d openvino/model_server:latest", 1))
    assert len(commands) == (2 if remove_fails else 3)
    assert commands[1] == f"docker rm -f {runner.containers[0]}"


def test_container_name_conflict_for_another_name_is_not_removed(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    commands = []

    def run(command):
        commands.append(command)
        runner.last_output = 'Conflict. The container name "/another-name" is already in use by container "old-id".'
        raise AssertionError(f"Command failed (125): {command}\n{runner.last_output}")

    monkeypatch.setattr(runner, "_run", run)
    with pytest.raises(AssertionError, match="another-name"):
        runner.run_block(CodeBlock("bash", "docker run -d openvino/model_server:latest", 1))
    assert len(commands) == 1


def test_untagged_ovms_container_is_managed(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    commands = []
    readiness = []
    monkeypatch.setattr(runner, "_run", commands.append)
    monkeypatch.setattr(runner, "_wait_for_server", readiness.append)

    runner.run_block(CodeBlock("bash", "docker run --rm -it openvino/model_server --port 9000", 1))

    assert commands[0].startswith("docker run -d --name ovms-doc-")
    assert "local/ovms:test --port" in commands[0]
    assert readiness == commands
    assert runner.server_containers


@pytest.mark.parametrize("image", ["openvino/model_server:weekly", "openvino/model_server:latest-py", "local/ovms:test"])
def test_python_enabled_documentation_uses_exact_image_override(tmp_path, monkeypatch, image):
    runner = DocumentationRunner(tmp_path, image=image)
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    monkeypatch.setattr(runner, "_wait_for_server", lambda command: None)

    runner.run_block(CodeBlock(
        "bash", "docker run -d openvino/model_server:latest-py --rest_port 8000", 1
    ))

    assert f"{image} --rest_port" in commands[0]


def test_composed_image_is_managed_without_overriding_tag(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path, image="openvino/model_server:weekly")
    commands = []
    readiness = []
    monkeypatch.setattr(runner, "_run", commands.append)
    monkeypatch.setattr(runner, "_wait_for_server", readiness.append)
    runner.run_block(CodeBlock("bash", "python compose.py --output-name ovms-python:custom", 1))
    runner.run_block(CodeBlock("bash", "docker run -d --rm ovms-python:custom --rest_port 8000", 2))
    assert runner.composed_images == {"ovms-python:custom"}
    assert "ovms-python:custom --rest_port" in commands[1]
    assert "openvino/model_server:weekly" not in commands[1]
    assert readiness == [commands[1]]
    assert runner.server_containers


def test_optimum_pull_document_enables_conversion_diagnostics(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.source_path = REPO_ROOT / "docs/pull_optimum_cli.md"
    runner.composed_images.add("ovms-python:custom")
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)

    runner.run_block(CodeBlock(
        "bash", "docker run --rm ovms-python:custom --pull --source_model Qwen/Qwen3-4B "
        "--task text_generation --weight-format int8", 1))

    assert len(commands) == 1
    assert "--log_level DEBUG" in commands[0]


def test_optimum_pull_diagnostics_preserve_explicit_log_level(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.source_path = REPO_ROOT / "docs/pull_optimum_cli.md"
    command = "ovms --pull --source_model Qwen/Qwen3-4B --log_level=INFO"
    assert runner._prepare_command(command) == command
    runner.source_path = REPO_ROOT / "README.md"
    command = "ovms --pull --source_model Qwen/Qwen3-4B"
    assert runner._prepare_command(command) == command


def test_shell_state_survives_commands(tmp_path):
    runner = DocumentationRunner(tmp_path)
    (tmp_path / "subdirectory").mkdir()
    assignment = "set DOC_VALUE=retained" if runner.windows else "export DOC_VALUE=retained"
    runner._run(f"cd subdirectory && {assignment}")
    runner.run_block(CodeBlock("python", "import os\nassert os.environ['DOC_VALUE'] == 'retained'", 1))
    assert runner.cwd == tmp_path / "subdirectory"
    assert not (tmp_path / ".shell-state/environment").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell invocation")
def test_shell_reports_failed_and_list(tmp_path):
    runner = DocumentationRunner(tmp_path)
    with pytest.raises(AssertionError, match="Command failed"):
        runner._run("false && true")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows batch invocation")
def test_batch_file_returns_to_runner(tmp_path):
    script = tmp_path / "setup.bat"
    script.write_text("@echo off\nset DOC_BATCH_VALUE=ready\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner._run("setup.bat")
    assert runner.env["DOC_BATCH_VALUE"] == "ready"


def test_multiline_shell_arguments():
    content = "curl http://localhost:8000 -d '{\n  \"input\": \"hello\"\n}'\necho done"
    commands = list(shell_commands(content))
    assert len(commands) == 2
    assert '"input"' in commands[0]


def test_shell_example_recognizes_local_executable():
    assert shell_example("./grpc_server_live --help\nUsage: grpc_server_live") == (
        "./grpc_server_live --help", "Usage: grpc_server_live")


def test_shell_example_recognizes_perf_analyzer():
    assert shell_example("perf_analyzer") == ("perf_analyzer", "")


def test_shell_example_recognizes_virtualenv():
    assert shell_example("virtualenv .venv") == ("virtualenv .venv", "")


def test_shell_example_recognizes_posix_dot_activation():
    assert shell_example(". .venv/bin/activate") == (". .venv/bin/activate", "")


@pytest.mark.parametrize("language", ["cpp", "go", "java"])
def test_kserve_client_examples_are_discovered(language):
    blocks = code_blocks(REPO_ROOT / "client" / language / "kserve-api" / "README.md", False)
    assert any("grpc_server_live" in block.content and "--help" in block.content for block in blocks)
    assert any("grpc_infer_dummy" in block.content and "--help" not in block.content for block in blocks)


def test_shell_comment_with_unmatched_quote():
    content = "# replace to 'redhat` if using UBI base image\nexport BASE_OS=ubuntu24\nmake cpu_extension"
    assert list(shell_commands(content)) == ["# replace to 'redhat` if using UBI base image",
                                             "export BASE_OS=ubuntu24", "make cpu_extension"]


def test_output_mismatch_fails(tmp_path):
    runner = DocumentationRunner(tmp_path)
    with pytest.raises(AssertionError, match="Expected output not found"):
        runner.run_block(CodeBlock("console", "echo actual", 1, "expected"))


def test_paddlepaddle_classification_checks_top_prediction(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    expected = "probability: 0.76 => Labrador_retriever\nprobability: 0.01 => pug"
    block = CodeBlock("console", "python classification_using_paddlepaddle_model.py", 1, expected)
    output = ["probability: 0.74 => Labrador_retriever\nprobability: 0.01 => schipperke"]
    monkeypatch.setattr(runner, "_run", lambda command: setattr(runner, "last_output", output[0]))
    runner.run_block(block)
    for invalid in ("probability: 0.74 => other\nprobability: 0.01 => schipperke",
                    "probability: 0.74 => Labrador_retriever",
                    "probability: 0.01 => Labrador_retriever\nprobability: 0.74 => schipperke",
                    "probability: 0.74 => Labrador_retriever\nprobability: 1.1 => schipperke"):
        output[0] = invalid
        with pytest.raises(AssertionError, match="Unexpected PaddlePaddle classification output"):
            runner.run_block(block)


def test_expected_output_whitespace(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.run_block(CodeBlock("console", "echo usage: client.py [-h]", 1,
                              "usage: client.py [-h]\noptional arguments:"))


def test_expected_server_version_accepts_other_releases(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.run_block(CodeBlock("console", "echo 'name:\"OpenVINO Model Server\"  version:\"2027.0.0.e51cc088a\"'", 1,
                              'name:"OpenVINO Model Server" version:"2022.3.8fb11b33"'))
    runner.run_block(CodeBlock("console", "echo \"{'name': 'OpenVINO Model Server', 'version': '2027.0.0.e51cc088a'}\"", 1,
                              "{'name': 'OpenVINO Model Server', 'version': '2022.2.c290da85'}"))


def test_expected_output_ellipsis_abbreviates_trailing_data(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.run_block(CodeBlock(
        "console", "echo \"{'name': 'resnet', 'rt_info': {'labels': 'many'}}\"", 1,
        "{'name': 'resnet', ..."
    ))


def test_classification_accepts_reported_expected_label(tmp_path):
    runner = DocumentationRunner(tmp_path)
    expected = "image.jpeg classified as 207 golden retriever"
    runner.run_block(CodeBlock("console", "echo 'image.jpeg classified as 216 clumber, should be 207 golden retriever'",
                              1, expected))
    runner.run_block(CodeBlock("console", "echo 'image.jpeg classified as 216 clumber should be 207 golden retriever'",
                              1, expected))
    with pytest.raises(AssertionError, match="Expected output not found"):
        runner.run_block(CodeBlock("console", "echo 'image.jpeg classified as 216 clumber, should be 1 other'",
                                  1, expected))


def test_expected_output_windows_paths(tmp_path):
    runner = DocumentationRunner(tmp_path)
    command = "echo results\\1_0.jpg" if runner.windows else "printf 'results\\\\1_0.jpg\\n'"
    runner.run_block(CodeBlock("console", command, 1, "results/1_0.jpg"))


def test_expected_help_parenthesis_can_wrap(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    outputs = iter(["/ovms/config.json\n    )", "/ovms/config.json"])
    def run(command):
        runner.last_output = next(outputs)
    monkeypatch.setattr(runner, "_run", run)
    block = CodeBlock("console", "echo help", 1, "/ovms/config.json)")
    runner.run_block(block)
    with pytest.raises(AssertionError, match="Expected output not found"):
        runner.run_block(block)


def test_expected_array_column_padding(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.run_block(CodeBlock("console", "echo detection 9 0.56628066 0.13994816", 1,
                              "detection 9    0.566281   0.13994813"))


def test_capi_incorrect_inference_results_are_rejected(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    runner.mode = "capi"
    def run(command):
        runner.last_output = "Incorrect result of inference\nmain() exit"
    monkeypatch.setattr(runner, "_run", run)
    with pytest.raises(AssertionError, match="incorrect inference results"):
        runner.run_block(CodeBlock("console", "./main_capi", 1, "main() exit"))


def test_face_detection_boxes_are_checked():
    expected = "['one.jpeg']\nx_min 1\ny_min 2\nx_max 5\ny_max 6\nsaving result to result.jpg"
    validate_face_detections(expected, expected)
    validate_face_detections(expected, expected.replace("y_min 2", "y_min 3"))
    validate_face_detections(expected, expected.replace("x_max 5", "x_max 4"))
    with pytest.raises(AssertionError, match="Incorrect bounding box"):
        validate_face_detections(expected, expected.replace("x_min 1", "x_min 4"))


def test_face_detection_checks_output_files(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    output = "['one.jpeg']\nx_min 1\ny_min 2\nx_max 5\ny_max 6\nsaving result to result.jpg"

    def run(command):
        runner.last_output = output

    monkeypatch.setattr(runner, "_run", run)
    block = CodeBlock("console", "python face_detection.py --output_dir results", 1, output)
    with pytest.raises(AssertionError, match="result images"):
        runner.run_block(block)
    (tmp_path / "result.jpg").touch()
    runner.run_block(block)


def test_ports_are_shared_with_clients(tmp_path):
    runner = DocumentationRunner(tmp_path)
    server = runner._assign_ports("docker run -p 8000:8000 ovms --rest_port 8000 --max_prompt_len 8000")
    client = runner._assign_ports("curl http://localhost:8000/v1/models")
    assert f'-p {runner.ports["8000"]}:{runner.ports["8000"]}' in server
    assert f'--rest_port {runner.ports["8000"]}' in server
    assert "--max_prompt_len 8000" in server
    assert f'localhost:{runner.ports["8000"]}' in client
    http_client = runner._assign_ports("./http_server_live --http_port 8000")
    assert f'--http_port {runner.ports["8000"]}' in http_client


def test_mediamtx_docker_host_port_is_dynamic_and_shared(tmp_path):
    runner = DocumentationRunner(tmp_path)
    server = runner._assign_ports(
        "docker run --rm -d -p 8554:8554 bluenviron/mediamtx:latest"
    )
    client = runner._assign_ports("ffmpeg -i rtsp://localhost:8554/channel1")
    assigned = runner.ports["8554"]

    assert f"-p {assigned}:8554" in server
    assert f"rtsp://localhost:{assigned}/channel1" in client


def test_docker_flags_do_not_change_shell_arguments(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path, image="local/ovms:test")
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    monkeypatch.setattr(runner, "_wait_for_server", lambda command: None)
    runner.run_block(CodeBlock("bash", "docker run -d --cpuset-cpus $(lscpu | grep node0 | cut -d: -f2) "
                              "openvino/model_server:latest --rest_port 8000", 1))
    assert "cut -d: -f2" in commands[0]
    assert commands[0].count(" -d ") == 1


def test_synchronous_docker_run_does_not_require_tty(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    runner.run_block(CodeBlock("bash", "docker run -it -u 0 image mo --batch 1", 1))
    assert len(commands) == 1
    assert commands[0].endswith(" -u 0 image mo --batch 1")
    assert " -it " not in commands[0]


def test_inline_python_uses_assigned_ports(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.ports["8000"] = "12345"
    runner.run_block(CodeBlock("python", "url = 'http://localhost:8000/v1'\n"
                              "assert url.endswith(':12345/v1')", 1))


def test_python_execution_and_failure(tmp_path):
    runner = DocumentationRunner(tmp_path)
    try:
        runner.run_block(CodeBlock("python", "from pathlib import Path\nPath('ran').touch()", 1))
        assert (tmp_path / "ran").is_file()
        with pytest.raises(AssertionError, match="Command failed"):
            runner.run_block(CodeBlock("python", "raise RuntimeError('example failure')", 1))
    finally:
        runner.close()


def test_refreshes_extracted_python_package(tmp_path):
    package = tmp_path / "ovms"
    package.mkdir()
    python_dir = package / "python"
    (python_dir / "Lib" / "site-packages").mkdir(parents=True)
    (python_dir / "Scripts").mkdir()
    binary = package / "ovms.exe"
    binary.touch()
    (package / "setupvars.bat").write_text("@echo off\n", encoding="utf-8")
    runner = DocumentationRunner(tmp_path)
    runner.binary = tmp_path / "supplied.exe"
    runner.cwd = tmp_path
    runner.server_env["PYTHONHOME"] = "old-package"
    runner.server_env["PYTHONPATH"] = "old-package"
    runner._refresh_package_binary()
    assert runner.binary == binary
    assert runner.package_binary == binary
    assert "PYTHONHOME" not in runner.server_env
    assert "PYTHONPATH" not in runner.server_env
    assert str(package / "python" / "Scripts") in runner.server_env["PATH"]


def test_refreshes_extracted_python_package_without_setupvars(tmp_path):
    package = tmp_path / "ovms"
    python_dir = package / "python"
    (python_dir / "Lib" / "site-packages").mkdir(parents=True)
    (python_dir / "Scripts").mkdir()
    binary = package / "ovms.exe"
    binary.touch()

    runner = DocumentationRunner(tmp_path)
    runner.binary = tmp_path / "supplied.exe"
    runner.cwd = tmp_path
    runner._refresh_package_binary()

    assert runner.binary == binary
    assert runner.package_binary == binary
    assert "PYTHONHOME" not in runner.server_env


def test_binary_directory(tmp_path):
    binary = tmp_path / "ovms.exe"
    binary.touch()
    assert resolve_binary(tmp_path) == binary
    with pytest.raises(ValueError, match="not found"):
        resolve_binary(tmp_path / "missing")


def test_virtual_environment_commands(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    runner.run_block(CodeBlock("console", "pip install openai\npython client.py", 1))
    assert commands == [f'"{sys.executable}" -m pip install openai',
                        f'"{sys.executable}" client.py']


def test_demo_installs_are_isolated(tmp_path):
    runner = DocumentationRunner(tmp_path)
    interpreter = tmp_path / "client/python.exe"
    runner.client_environment = lambda: interpreter
    assert runner._prepare_command("pip install numpy") == f'"{interpreter}" -m pip install numpy'
    assert runner.client_python == interpreter
    assert runner._prepare_command("python client.py") == f'"{interpreter}" client.py'


def test_client_python_override():
    from .runner import REPO_ROOT
    page = REPO_ROOT / "demos/image_classification_with_string_output/README.md"
    assert client_python(page, "custom-python") == "custom-python"


def test_extracted_linux_package_binary_is_discovered(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.windows = False
    binary = tmp_path / "ovms" / "bin" / "ovms"
    binary.parent.mkdir(parents=True)
    binary.touch()
    runner._refresh_package_binary()
    assert runner.package_binary == binary.resolve()
    assert runner.binary == binary.resolve()


@pytest.mark.parametrize("executable", ["curl", "curl.exe", "CURL.EXE"])
@pytest.mark.parametrize("windows", [False, True])
def test_curl_uses_native_ca_only_on_windows(tmp_path, executable, windows):
    runner = DocumentationRunner(tmp_path)
    runner.windows = windows
    command = f"{executable} -fL https://example.com/model.bin -o model.bin"
    expected = command.replace(executable, executable + " --ca-native", 1) if windows else command
    assert runner._prepare_command(command) == expected
    assert runner._prepare_command(expected) == expected


def test_selected_device_is_used_for_direct_models(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner.device = "GPU"
    assert runner._prepare_command("ovms --source_model OpenVINO/model").endswith("--target_device GPU")
    assert runner._prepare_command("ovms --config_path config.json") == "ovms --config_path config.json"
    assert runner._prepare_command("ovms --model_path models/exported-graph") == "ovms --model_path models/exported-graph"
    command = "docker run openvino/model_server:latest --model_path /model --rest_port 8000"
    assert "--target_device" not in runner._prepare_command(command)


def test_automatic_device_selection_is_not_overridden(tmp_path):
    runner = DocumentationRunner(tmp_path)
    assert runner.device == "AUTO"
    assert runner._prepare_command("ovms --source_model OpenVINO/model") == (
        "ovms --source_model OpenVINO/model"
    )


def test_person_vehicle_demo_is_bounded_for_documentation(tmp_path):
    runner = DocumentationRunner(tmp_path)
    command = runner._prepare_command(
        'python person_vehicle_bike_detection.py -n model -l data -o output -d 1024 -c 0'
    )
    assert command.endswith("--limit_frames 30 --no_show")


@pytest.mark.skipif(os.name != "nt", reason="Windows WinGet layout")
def test_winget_mediamtx_link_is_added_to_runner_path(tmp_path, monkeypatch):
    links = tmp_path / "Microsoft" / "WinGet" / "Links"
    links.mkdir(parents=True)
    (links / "mediamtx.exe").touch()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    runner = DocumentationRunner(tmp_path / "work")

    assert str(links) in runner.env["PATH"].split(os.pathsep)
    assert shutil.which("mediamtx", path=runner.env["PATH"]).lower() == str(
        links / "mediamtx.exe"
    ).lower()


@pytest.mark.skipif(os.name != "nt", reason="Windows batch invocation")
def test_package_python_home_is_server_only(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    setupvars = tmp_path / "setupvars.bat"
    setupvars.write_text("@echo off\nset PYTHONHOME=embedded-package-python\n", encoding="utf-8")
    runner._run(f'call "{setupvars}"')
    assert "PYTHONHOME" not in runner.env
    assert runner.server_env["PYTHONHOME"] == "embedded-package-python"


def test_client_python_home_is_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHOME", "embedded-python")
    runner = DocumentationRunner(tmp_path)
    assert "PYTHONHOME" not in runner.env
    runner.server_env["PYTHONHOME"] = "server-python"
    runner.run_block(CodeBlock("python", "print('isolated client')", 1))


def test_process_cleanup(tmp_path):
    runner = DocumentationRunner(tmp_path)
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                               start_new_session=sys.platform != "win32")
    runner.servers.append(process)
    runner.close()
    assert process.poll() is not None


def test_execution_log_records_commands_and_output(tmp_path):
    runner = DocumentationRunner(tmp_path)
    runner._run("echo transcript output")

    transcript = runner.execution_log.read_text(encoding="utf-8")
    assert "0001 COMMAND" in transcript
    assert "Command: echo transcript output" in transcript
    assert "Status: 0" in transcript
    assert "transcript output" in transcript


def test_execution_log_includes_complete_server_log_on_close(tmp_path):
    runner = DocumentationRunner(tmp_path)
    server_log = tmp_path / "ovms-0.log"
    server_log.write_text("OVMS startup\nOVMS shutdown\n", encoding="utf-8")
    runner.server_log_paths.append(server_log)

    runner.close()

    transcript = runner.execution_log.read_text(encoding="utf-8")
    assert "COMPLETE OVMS LOG: ovms-0.log" in transcript
    assert "OVMS startup\nOVMS shutdown" in transcript


def make_cached_model(directory):
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "openvino_model.xml").write_text("<model/>", encoding="utf-8")
    (directory / "openvino_model.bin").write_bytes(b"model weights")
    (directory / "graph.pbtxt").write_text("shared graph", encoding="utf-8")


def test_generative_cache_uses_shared_repository_directly(tmp_path, monkeypatch):
    cache = tmp_path / "shared models"
    cached = cache / "OpenVINO" / "model-int4-ov"
    make_cached_model(cached)
    runner = DocumentationRunner(tmp_path / "work", model_cache=cache)
    commands = []
    monkeypatch.setattr(runner, "_start_binary", commands.append)
    runner._start_cached_binary("ovms --pull --source_model OpenVINO/model-int4-ov "
                                "--task text_generation --model_repository_path models")
    assert str(cache) in commands[0]
    assert not (runner.work_dir / "models").exists()
    assert "Status: direct" in runner.execution_log.read_text(encoding="utf-8")
    followup = runner._prepare_command(
        r"ovms --add_to_config --config_path models\config.json --model_path OpenVINO\model-int4-ov --model_name model"
    )
    assert str(cached) in followup
    assert r"models\config.json" in followup


def test_image_generation_cache_uses_shared_repository_and_local_model(tmp_path, monkeypatch):
    cache = tmp_path / "shared models"
    runner = DocumentationRunner(tmp_path / "work", model_cache=cache)
    runner.windows = True
    commands = []
    monkeypatch.setattr(runner, "_start_binary", commands.append)
    runner.run_block(CodeBlock("bat", r"ovms --source_model OpenVINO/model-ov --task image_generation "
                               r"--model_repository_path c:\models --source_loras example", 1))
    runner.run_block(CodeBlock("bat", r"ovms --model_path c:\models\OpenVINO\model-ov "
                               r"--task image_generation", 2))
    assert f'--model_repository_path "{cache}"' in commands[0]
    assert f'--model_path "{cache / "OpenVINO" / "model-ov"}"' in commands[1]
    assert not (runner.work_dir / "models" / "OpenVINO").exists()


def test_docker_image_generation_cache_handles_lora_and_local_model(tmp_path):
    cache = tmp_path / "shared models"
    runner = DocumentationRunner(tmp_path / "work", model_cache=cache)
    runner.windows = False
    command = ("docker run -v $(pwd)/models:/models/:rw openvino/model_server:latest "
               "--source_model OpenVINO/model-ov --task image_generation "
               "--model_repository_path /models/ --source_loras example")
    prepared = runner._prepare_command(command)
    assert str(cache) in prepared
    assert "--model_repository_path /ovms-doc-cache" in prepared
    runner._run_cached_model(prepared, lambda command: None, cache)
    followup = runner._prepare_command(
        "docker run -v $(pwd)/models:/models:rw openvino/model_server:latest "
        "--model_path /models/OpenVINO/model-ov --task image_generation")
    assert "--model_path /ovms-doc-cache/OpenVINO/model-ov" in followup


def test_generative_cache_reuses_same_repository_across_pages(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    first = DocumentationRunner(tmp_path / "first", model_cache=cache)
    cached = cache / "OpenVINO" / "model-int4-ov"
    commands = []
    def first_start(command):
        commands.append(command)
        make_cached_model(cached)
    monkeypatch.setattr(first, "_start_binary", first_start)
    command = "ovms --pull --source_model OpenVINO/model-int4-ov --model_repository_path models"
    first._start_cached_binary(command)
    second = DocumentationRunner(tmp_path / "second", model_cache=cache)
    monkeypatch.setattr(second, "_start_binary", commands.append)
    second._start_cached_binary(command)
    assert len(commands) == 2
    assert all(str(cache) in executed for executed in commands)
    assert cached.joinpath("graph.pbtxt").read_text(encoding="utf-8") == "shared graph"
    assert not (first.work_dir / "models").exists()
    assert not (second.work_dir / "models").exists()


def test_generative_cache_does_not_redirect_overwrite(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cached = cache / "OpenVINO" / "model-int4-ov"
    make_cached_model(cached)
    runner = DocumentationRunner(tmp_path / "work", model_cache=cache)
    commands = []
    monkeypatch.setattr(runner, "_start_binary", commands.append)
    base = "ovms --pull --source_model OpenVINO/model-int4-ov --model_repository_path models"
    runner._start_cached_binary(base + " --overwrite_models")
    assert commands == [base + " --overwrite_models"]
    assert not (runner.work_dir / "models").exists()
    assert cached.joinpath("graph.pbtxt").read_text(encoding="utf-8") == "shared graph"


@pytest.mark.parametrize("mount", ["${HOME}/models", "$(pwd)/models", "$PWD/models"])
def test_docker_generative_cache_uses_shared_mount_and_local_config(tmp_path, monkeypatch, mount):
    cache = tmp_path / "shared models"
    cached = cache / "OpenVINO" / "model-int4-ov"
    make_cached_model(cached)
    runner = DocumentationRunner(tmp_path / "page with spaces", image="local/ovms:test", model_cache=cache)
    runner.windows = False
    commands = []
    monkeypatch.setattr(runner, "_run", commands.append)
    runner.run_block(CodeBlock("bash", f"docker run --rm -v {mount}:/models:rw "
                               "openvino/model_server:latest --pull --task text_generation "
                               "--source_model OpenVINO/model-int4-ov --model_repository_path /models", 1))
    assert not (runner.work_dir / "models" / "OpenVINO").exists()
    assert str(runner.work_dir / "models") in commands[0]
    assert str(cache) in commands[0]
    assert cached.joinpath("graph.pbtxt").read_text(encoding="utf-8") == "shared graph"
    followup = runner._prepare_command(f"docker run -v {mount}:/models openvino/model_server:latest "
                                       "--add_to_config --config_path /models/config.json "
                                       "--model_path OpenVINO/model-int4-ov --model_name model")
    assert str(runner.work_dir / "models") in followup
    assert str(cache) in followup
    assert "--config_path /models/config.json" in followup
    assert "--model_path /ovms-doc-cache/OpenVINO/model-int4-ov" in followup
    other_model = runner._prepare_command(f"docker run -v {mount}:/models openvino/model_server:latest "
                                          "--pull --source_model OpenVINO/other-ov "
                                          "--model_repository_path /models --task embeddings")
    assert "--model_repository_path /models" in other_model
    runner._run_cached_model(other_model, commands.append, cache)
    assert "OpenVINO/other-ov" not in runner.cached_models
    other_config = runner._prepare_command(f"docker run -v {mount}:/models openvino/model_server:latest "
                                           "--add_to_config --config_path /models/config.json "
                                           "--model_path OpenVINO/other-ov --model_name other")
    assert "--model_path OpenVINO/other-ov" in other_config
    serving = runner._prepare_command(f'docker run -v "{mount}:/workspace:ro" '
                                      'openvino/model_server:latest --rest_port 8000 '
                                      '--config_path /workspace/config.json')
    assert str(runner.work_dir / "models") + ":/workspace:ro" in serving
    assert str(cache) + ":/ovms-doc-cache" in serving
    assert "--config_path /workspace/config.json" in serving


def test_unrelated_docker_model_mount_is_not_rewritten(tmp_path):
    runner = DocumentationRunner(tmp_path)
    command = "docker run -v ${HOME}/models:/models openvino/model_server:latest --model_path /models/model"
    assert runner._prepare_command(command).endswith(command.removeprefix("docker run"))


def test_rest_readiness_requires_models():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            assert DocumentationRunner._rest_ready(server.server_port, False)
            assert not DocumentationRunner._rest_ready(server.server_port, True)
        finally:
            server.shutdown()
            thread.join()


def test_rest_readiness_uses_rest_port(tmp_path, monkeypatch):
    runner = DocumentationRunner(tmp_path)
    visited = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def connect(address, timeout):
        visited.append(address)
        return Connection()

    monkeypatch.setattr("tests.documentation.runner.socket.create_connection", connect)
    monkeypatch.setattr(runner, "_rest_ready", lambda port, require_model, model: port == 8000)
    runner._wait_for_server("ovms --port 9000 --rest_port 8000")
    assert visited == [("127.0.0.1", 8000)]


@pytest.mark.parametrize("method,status", [
    ("is_server_ready", "StatusCode.UNAVAILABLE"),
    ("is_model_ready", "StatusCode.DEADLINE_EXCEEDED"),
])
def test_grpc_readiness_retries_transient_errors(tmp_path, monkeypatch, method, status):
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException

    runner = DocumentationRunner(tmp_path)
    attempts = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Client(Connection):
        def __init__(self, url):
            pass

        def is_server_ready(self, client_timeout):
            return self.check("is_server_ready")

        def is_model_ready(self, model, client_timeout):
            assert model == "resnet"
            return self.check("is_model_ready")

        def check(self, current_method):
            if current_method == method:
                attempts.append(current_method)
                if len(attempts) == 1:
                    raise InferenceServerException("not ready", status=status)
            return True

    monkeypatch.setattr("tests.documentation.runner.socket.create_connection", lambda *args, **kwargs: Connection())
    monkeypatch.setattr("tests.documentation.runner.time.sleep", lambda seconds: None)
    monkeypatch.setattr(grpcclient, "InferenceServerClient", Client)
    runner._wait_for_server("ovms --port 9000 --model_name resnet")
    assert len(attempts) == 2


def test_grpc_readiness_propagates_non_transient_errors(tmp_path, monkeypatch):
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException

    runner = DocumentationRunner(tmp_path)

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Client(Connection):
        def __init__(self, url):
            pass

        def is_server_ready(self, client_timeout):
            raise InferenceServerException("denied", status="StatusCode.PERMISSION_DENIED")

    monkeypatch.setattr("tests.documentation.runner.socket.create_connection", lambda *args, **kwargs: Connection())
    monkeypatch.setattr(grpcclient, "InferenceServerClient", Client)
    with pytest.raises(InferenceServerException, match="PERMISSION_DENIED"):
        runner._wait_for_server("ovms --port 9000")


def test_grpc_readiness_times_out_on_repeated_transient_errors(tmp_path, monkeypatch):
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException

    runner = DocumentationRunner(tmp_path, timeout=1)
    clock = iter([0, 0, 2])

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Client(Connection):
        def __init__(self, url):
            pass

        def is_server_ready(self, client_timeout):
            raise InferenceServerException("not ready", status="StatusCode.UNAVAILABLE")

    monkeypatch.setattr("tests.documentation.runner.socket.create_connection", lambda *args, **kwargs: Connection())
    monkeypatch.setattr("tests.documentation.runner.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("tests.documentation.runner.time.sleep", lambda seconds: None)
    monkeypatch.setattr(grpcclient, "InferenceServerClient", Client)
    with pytest.raises(AssertionError, match="within 1s"):
        runner._wait_for_server("ovms --port 9000")


def test_rest_readiness_checks_named_model():
    requested_paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested_paths.append(self.path)
            self.send_response(404 if "/models/" in self.path else 200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            assert not DocumentationRunner._rest_ready(server.server_port, False, "age_gender")
            assert "/v2/models/age_gender/ready" in requested_paths
        finally:
            server.shutdown()
            thread.join()