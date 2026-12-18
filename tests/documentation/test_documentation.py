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

"""Run the executable examples in selected repository Markdown pages."""

import os

import pytest

from .coverage import coverage_mode
from .runner import REPO_ROOT, code_blocks


def test_documentation_commands(doc_file, doc_device, request):
    mode = coverage_mode(doc_file.relative_to(REPO_ROOT).as_posix(), os.name == "nt")
    if mode == "excluded":
        pytest.skip("Excluded by the existing documentation command suite")
    if mode == "manual":
        pytest.skip("Reference examples or privileged installation workflows require manual setup")
    if mode == "sanity":
        if doc_device not in {"AUTO", "CPU"}:
            pytest.skip("Existing no-command sanity checks cover CPU only")
        assert not [block for block in code_blocks(doc_file, os.name == "nt")
                    if block.language != "python"], "Unexpected executable commands in a no-command page"
        return
    if mode == "commands" and doc_device in {"GPU", "NPU"}:
        blocks = code_blocks(doc_file, os.name == "nt")
        if not any(f" {doc_device}" in block.content for block in blocks):
            pytest.skip(f"Existing command test has no {doc_device} example")
    documentation_runner = request.getfixturevalue("documentation_runner")
    executed = documentation_runner.run_document(doc_file)
    if not executed and documentation_runner.skipped_device_sections:
        pytest.skip(documentation_runner.skipped_device_sections[0][1])
    assert executed, "No applicable executable commands found"