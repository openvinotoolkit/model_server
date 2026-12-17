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

"""Documentation-only options; no functional-test plugins are loaded."""

import os
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("TT_OVMS_C_REPO_PATH", str(Path(__file__).resolve().parents[2]))

from .runner import REPO_ROOT, DocumentationRunner
from .coverage import NO_PYTHON_EXAMPLES, coverage_mode, device_skip_reason

pytest_plugins = ["tests.functional.fixtures.params", "tests.documentation.fixtures"]


def pytest_addoption(parser):
    group = parser.getgroup("documentation")
    group.addoption("--doc-file", action="append", default=[],
                    help="Repository-relative Markdown path; repeat to select multiple pages")
    group.addoption("--ovms-binary", default=os.environ.get("OVMS_BINARY"),
                    help="OVMS executable or extracted package directory")
    group.addoption("--ovms-image", default=os.environ.get("TT_OVMS_IMAGE_NAME"),
                    help="Docker image used by Linux server examples")
    group.addoption("--doc-command-timeout", type=int, default=1500,
                    help="Timeout in seconds for commands and server startup")
    group.addoption("--doc-work-dir", help="Keep downloads and server logs in this directory")
    group.addoption("--doc-model-cache", default=os.environ.get("DOC_MODEL_CACHE"),
                    help="Shared pre-exported generative-model cache (default: C:/models or ~/models)")
    group.addoption("--doc-all", action="store_true", help="Select repository Markdown documents")
    group.addoption("--doc-sanity-only", action="store_true",
                    help="Select only existing no-command sanity checks")
    group.addoption("--doc-device", action="append", choices=("AUTO", "CPU", "GPU", "NPU"),
                    default=[], help="Existing target-device matrix; repeat to select multiple devices")
    group.addoption("--doc-sample-videos", help="Reuse a local sample-videos directory")
    group.addoption("--doc-client-python", help="Python executable for isolated documentation clients")


def discover_documents(repo_root, work_dir=None):
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.md"],
        cwd=repo_root, capture_output=True, check=True,
    )
    paths = set()
    excluded_roots = [(repo_root / "documentation_tests").resolve()]
    if work_dir:
        excluded_root = Path(work_dir).resolve()
        if excluded_root != repo_root.resolve():
            excluded_roots.append(excluded_root)
    for raw_path in result.stdout.split(b"\0"):
        if not raw_path:
            continue
        relative = Path(os.fsdecode(raw_path))
        if any(part in {".github", ".venv", ".cache", ".pytest_cache"} for part in relative.parts):
            continue
        path = repo_root / relative
        if not path.is_file() or not path.resolve().is_relative_to(repo_root.resolve()):
            continue
        if any(path.resolve().is_relative_to(root) for root in excluded_roots):
            continue
        if any((parent / ".git").exists() for parent in path.parents if parent != repo_root and
               parent.is_relative_to(repo_root)):
            continue
        paths.add(relative.as_posix())
    return sorted(paths)


def pytest_generate_tests(metafunc):
    if "doc_file" not in metafunc.fixturenames:
        return
    files = metafunc.config.getoption("doc_file")
    if not files and metafunc.config.getoption("doc_all"):
        files = discover_documents(REPO_ROOT, metafunc.config.getoption("doc_work_dir"))
    files = files or ["README.md"]
    paths = []
    for filename in files:
        path = (REPO_ROOT / filename).resolve()
        if not path.is_relative_to(REPO_ROOT) or not path.is_file() or path.suffix != ".md":
            raise pytest.UsageError(f"Not a repository Markdown file: {filename}")
        paths.append(path)
    if metafunc.config.getoption("doc_sanity_only"):
        paths = [path for path in paths if coverage_mode(path.relative_to(REPO_ROOT).as_posix(),
                                                         os.name == "nt") == "sanity"]
        if not paths:
            raise pytest.UsageError("No selected documents have no-command sanity coverage")
    devices = metafunc.config.getoption("doc_device") or ["AUTO"]
    metafunc.parametrize("doc_file,doc_device", [(path, device) for path in paths for device in devices],
                         ids=[f"U-{path.relative_to(REPO_ROOT).as_posix()}-{device}"
                              for path in paths for device in devices])


@pytest.fixture
def documentation_runner(request, tmp_path, doc_file, doc_device):
    path = doc_file.relative_to(REPO_ROOT).as_posix()
    reason = device_skip_reason(path, doc_device, os.name == "nt")
    if reason:
        pytest.skip(reason)
    work_dir = request.config.getoption("doc_work_dir")
    if work_dir:
        work_dir = Path(work_dir) / doc_file.relative_to(REPO_ROOT).with_suffix("") / doc_device
    runner = DocumentationRunner(
        work_dir or tmp_path,
        binary=request.config.getoption("ovms_binary"),
        image=request.config.getoption("ovms_image"),
        timeout=request.config.getoption("doc_command_timeout"),
        export_environment=lambda: request.getfixturevalue("documentation_export_environment")(),
        preserve_servers=coverage_mode(path, os.name == "nt") == "scaling",
        model_cache=request.config.getoption("doc_model_cache"),
    )
    runner.client_environment = lambda: request.getfixturevalue("documentation_client_environment")()
    runner.device = doc_device
    runner.sample_video = lambda: request.getfixturevalue("documentation_samples")()
    runner.source_path = doc_file
    runner.mode = coverage_mode(path, os.name == "nt")
    runner.include_python = path not in NO_PYTHON_EXAMPLES
    try:
        yield runner
    finally:
        runner.close()