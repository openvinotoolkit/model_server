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

"""Resources for existing command scenarios; reuse local functional-test helpers."""

import os
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import venv

from filelock import FileLock
import pytest

from tests.functional.fixtures.docker_compose import download_file

from .runner import REPO_ROOT


def client_python(doc_file, configured):
    if configured:
        return configured
    if doc_file.relative_to(REPO_ROOT).as_posix() != "demos/image_classification_with_string_output/README.md":
        return sys.executable
    if os.name == "nt":
        launcher = shutil.which("py")
        if launcher:
            result = subprocess.run([launcher, "-3.10", "-c", "import sys; print(sys.executable)"],
                                    capture_output=True, text=True, check=False)
            if result.returncode == 0:
                return result.stdout.strip()
    else:
        executable = shutil.which("python3.10")
        if executable:
            return executable
    pytest.skip("The string-output demo requires Python 3.10; use --doc-client-python")


@pytest.fixture
def documentation_client_environment(doc_file, request):
    python = client_python(doc_file, request.config.getoption("doc_client_python"))
    key = hashlib.sha256(f"{doc_file.relative_to(REPO_ROOT)}:{python}".encode("utf-8")).hexdigest()[:16]
    directory = REPO_ROOT / "tests/.venv/documentation-clients" / key

    def get_interpreter():
        interpreter = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        with FileLock(str(directory) + ".lock"):
            if not interpreter.is_file():
                if python == sys.executable:
                    venv.EnvBuilder(with_pip=True).create(directory)
                else:
                    subprocess.run([python, "-m", "venv", str(directory)], check=True)
        return interpreter

    directory.parent.mkdir(parents=True, exist_ok=True)
    return get_interpreter


@pytest.fixture
def documentation_export_environment(request, monkeypatch):
    def get_environment():
        with monkeypatch.context() as context:
            context.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
            return request.getfixturevalue("optimum_cli_activate_path")

    return get_environment


@pytest.fixture(scope="session")
def documentation_samples(request):
    directory = request.config.getoption("doc_sample_videos")
    directory = Path(directory).resolve() if directory else REPO_ROOT / "tests/.venv/documentation-assets"
    directory.mkdir(parents=True, exist_ok=True)

    def get_video():
        filename = "person-bicycle-car-detection.mp4"
        path = directory / filename
        with FileLock(str(path) + ".lock"):
            if not path.is_file() or path.stat().st_size == 0:
                temporary = path.with_suffix(".download")
                try:
                    download_file(f"https://raw.githubusercontent.com/intel-iot-devkit/"
                                  f"sample-videos/master/{filename}", temporary)
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
        return path

    return get_video