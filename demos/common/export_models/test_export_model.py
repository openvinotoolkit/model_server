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
"""Unit tests for add_servable_to_config in export_model.py.

Run with: python -m unittest -v test_export_model
"""

import ast
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path


def _load_add_servable_to_config():
    """Load add_servable_to_config without executing top-level CLI logic."""
    script_path = Path(__file__).with_name("export_model.py")
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "add_servable_to_config"
    )
    func_source = ast.get_source_segment(source, func_node)
    if func_source is None:
        raise RuntimeError("Could not extract add_servable_to_config from export_model.py")

    module_source = "import json\nimport os\nfrom pathlib import Path\n\n" + func_source + "\n"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_module_path = Path(tmp_dir) / "_export_model_helper.py"
        tmp_module_path.write_text(module_source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("_export_model_helper", tmp_module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.add_servable_to_config


class AddServableToConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.add_servable_to_config = staticmethod(_load_add_servable_to_config())

    def _write_config(self, directory, data):
        config_path = os.path.join(directory, "config.json")
        with open(config_path, "w", encoding="utf-8") as config_file:
            json.dump(data, config_file, indent=4)
        return config_path

    def _read_config(self, config_path):
        with open(config_path, "r", encoding="utf-8") as config_file:
            return json.load(config_file)

    def test_creates_new_config_without_mediapipe_config_list(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = os.path.join(tmp_dir, "config.json")
            self.add_servable_to_config(config_path, "new_llm", "models/new_llm")

            actual = self._read_config(config_path)
            self.assertEqual(
                actual,
                {
                    "model_config_list": [
                        {"config": {"name": "new_llm", "base_path": "models/new_llm"}}
                    ]
                },
            )

    def test_preserves_mediapipe_config_list_without_base_path(self):
        initial_mp_list = [
            {"name": "graph_a", "graph_path": "graphs/a/graph.pbtxt"},
            {
                "name": "graph_b",
                "graph_path": "graphs/b/graph.pbtxt",
                "subconfig": "graphs/b/subconfig.json",
            },
        ]
        initial = {
            "model_config_list": [
                {"config": {"name": "resnet", "base_path": "models/resnet"}}
            ],
            "mediapipe_config_list": initial_mp_list,
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = self._write_config(tmp_dir, initial)
            self.add_servable_to_config(config_path, "new_llm", "models/new_llm")

            actual = self._read_config(config_path)
            total = len(actual["model_config_list"]) + len(actual.get("mediapipe_config_list", []))
            self.assertEqual(total, 4)
            self.assertEqual(actual["mediapipe_config_list"], initial_mp_list)
            self.assertEqual(
                actual["model_config_list"],
                [
                    {"config": {"name": "resnet", "base_path": "models/resnet"}},
                    {"config": {"name": "new_llm", "base_path": "models/new_llm"}},
                ],
            )

    def test_preserves_mediapipe_config_list_with_base_path_and_extra_fields(self):
        initial_mp_list = [
            {
                "name": "chat_graph",
                "base_path": "graphs/chat",
                "graph_path": "graphs/chat/custom.pbtxt",
                "subconfig": "graphs/chat/subconfig.json",
                "idle_unload_timeout_seconds": 60,
                "group_name": "llm_group",
            }
        ]
        initial = {"model_config_list": [], "mediapipe_config_list": initial_mp_list}
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = self._write_config(tmp_dir, initial)
            self.add_servable_to_config(config_path, "new_llm", "models/new_llm")

            actual = self._read_config(config_path)
            self.assertEqual(actual["mediapipe_config_list"], initial_mp_list)
            self.assertEqual(
                actual["model_config_list"],
                [{"config": {"name": "new_llm", "base_path": "models/new_llm"}}],
            )

    def test_preserves_mediapipe_config_list_on_model_suffix_collision(self):
        initial_mp_list = [{"name": "foo", "base_path": "graphs/foo"}]
        initial = {
            "model_config_list": [
                {"config": {"name": "foo_model", "base_path": "models/foo_model"}}
            ],
            "mediapipe_config_list": initial_mp_list,
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = self._write_config(tmp_dir, initial)
            self.add_servable_to_config(config_path, "new_llm", "models/new_llm")

            actual = self._read_config(config_path)
            total = len(actual["model_config_list"]) + len(actual.get("mediapipe_config_list", []))
            self.assertEqual(total, 3)
            self.assertEqual(actual["mediapipe_config_list"], initial_mp_list)

    def test_updates_existing_model_without_modifying_other_sections(self):
        initial_mp_list = [{"name": "graph_a"}]
        initial_loaders = [
            {"config": {"loader_name": "custom", "library_path": "/opt/libcustom.so"}}
        ]
        initial = {
            "custom_loader_config_list": initial_loaders,
            "model_config_list": [
                {"config": {"name": "existing", "base_path": "models/old_path"}}
            ],
            "mediapipe_config_list": initial_mp_list,
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = self._write_config(tmp_dir, initial)
            self.add_servable_to_config(config_path, "existing", "models/new_path")

            actual = self._read_config(config_path)
            self.assertEqual(actual["custom_loader_config_list"], initial_loaders)
            self.assertEqual(actual["mediapipe_config_list"], initial_mp_list)
            self.assertEqual(
                actual["model_config_list"],
                [{"config": {"name": "existing", "base_path": "models/new_path"}}],
            )

    def test_adds_model_when_model_config_list_missing(self):
        initial_mp_list = [{"name": "graph_a", "graph_path": "graphs/a.pbtxt"}]
        initial = {"mediapipe_config_list": initial_mp_list}
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = self._write_config(tmp_dir, initial)
            self.add_servable_to_config(config_path, "new_llm", "models/new_llm")

            actual = self._read_config(config_path)
            self.assertEqual(actual["mediapipe_config_list"], initial_mp_list)
            self.assertEqual(
                actual["model_config_list"],
                [{"config": {"name": "new_llm", "base_path": "models/new_llm"}}],
            )

    def test_normalizes_base_path_to_posix(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = os.path.join(tmp_dir, "config.json")
            self.add_servable_to_config(config_path, "new_llm", os.path.join("models", "new_llm"))

            actual = self._read_config(config_path)
            self.assertEqual(actual["model_config_list"][0]["config"]["base_path"], "models/new_llm")


if __name__ == "__main__":
    unittest.main()
