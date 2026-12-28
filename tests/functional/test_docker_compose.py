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

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from docker.errors import DockerException, ImageNotFound

from tests.functional import docker_compose_demo_probe as probe
from tests.functional.constants.components import OvmsComponents
from tests.functional.constants.os_type import OsType
from tests.functional.constants.ovms_type import OvmsType
from tests.functional.constants.target_device import TargetDevice
from tests.functional.utils.docker import DockerClient
from tests.functional.utils.http.base import HttpMethod

pytest_plugins = ("tests.functional.fixtures.docker_compose",)


ARTIFACTS = {
    "base": (),
    "gpu": ("libopenvino_intel_gpu_plugin.so*",),
    "npu": ("libopenvino_intel_npu_plugin.so*", "libopenvino_intel_npu_compiler.so*"),
    "opencv": ("libopencv*.so*",),
    "python": ("libovmspython.so*",),
    "tensorflow": ("libopenvino_tensorflow_frontend.so*",),
    "paddle": ("libopenvino_paddle_frontend.so*",),
    "onnx": ("libopenvino_onnx_frontend.so*",),
    "espeak": ("libespeak-ng.so*", "/ovms/share/espeak-ng-data/phontab"),
}
CASES = [(component, "both") for component in ARTIFACTS if component not in ("gpu", "npu")]
CASES += [(component, level) for component in ("gpu", "npu") for level in ("smoke", "demo")]


def run_smoke(context, full_image, component, image, container, work_dir, device_args):
    features = {component} - {"base"}
    features.add("python")
    if component in ("gpu", "npu"):
        features.add("onnx")
    flags = [f"--{name}" for name in ARTIFACTS if name in features]
    composer = probe.ROOT / "compose.py"
    command = [sys.executable, str(composer), "--full-image", full_image, "--output-name", image,
               "--work-dir", str(work_dir), "--skip-pull", *flags]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=900)
    if result.returncode:
        output = "\n".join(part for part in (result.stdout, result.stderr) if part)
        raise RuntimeError(
            f"Composer exited with status {result.returncode}: {' '.join(command)}\n{output[-8000:]}"
        )
    print(result.stdout, end="", flush=True)
    print(result.stderr, end="", file=sys.stderr, flush=True)

    target_device = "GPU" if component == "gpu" and device_args else "CPU"
    server_args = ["--model_path", "/models/dummy.xml", "--model_name", "dummy", "--target_device", target_device]
    mounts = probe.mount(probe.ROOT / "src/test/dummy/1", "/models")
    with probe.server(
        context, container, image, mounts, device_args, server_args, target_device
    ) as (ovms, client, port):
        probe.wait_ready(port, "dummy")
        for feature in features:
            for artifact in ARTIFACTS[feature]:
                pattern = Path(artifact if artifact.startswith("/") else f"/ovms/lib/{artifact}")
                exit_code, output = ovms.execute_command(["find", str(pattern.parent), "-maxdepth", "1",
                                                          "-name", pattern.name, "-print", "-quit"])
                assert exit_code == 0 and output.strip(), f"missing component artifact: {pattern}"
        body = json.dumps({"inputs": [{"name": "b", "shape": [1, 10], "datatype": "FP32",
                                       "data": list(range(10))}]}).encode()
        response = client.request(
            HttpMethod.POST,
            "v2/models/dummy/infer",
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=15,
        )
        assert response.get("outputs"), "dummy inference response did not contain outputs"


@pytest.mark.api_on_commit
@pytest.mark.priority_high
@pytest.mark.components(OvmsComponents.OVMS)
@pytest.mark.timeout(1800)
@pytest.mark.ovms_types_supported_for_test(OvmsType.DOCKER, OvmsType.DOCKER_CMD_LINE)
@pytest.mark.devices_supported_for_test(TargetDevice.CPU)
@pytest.mark.os_types_supported_for_test(OsType.Ubuntu22, OsType.Ubuntu24, OsType.Ubuntu26)
@pytest.mark.skipif(os.name == "nt", reason="Docker image composition requires Linux")
class TestDockerCompose:
    @pytest.mark.parametrize("component,level", CASES, ids=lambda value: value)
    def test_composed_image(self, context, composer_model, tmp_path, component, level):
        if context.ovms_type not in (OvmsType.DOCKER, OvmsType.DOCKER_CMD_LINE):
            pytest.skip("Docker image composition requires a Docker runtime")
        if context.target_device != TargetDevice.CPU:
            pytest.skip("Composer tests use the CPU source image")
        if context.base_os not in (OsType.Ubuntu22, OsType.Ubuntu24, OsType.Ubuntu26):
            pytest.skip("Docker image composition requires an Ubuntu image")
        device_args = {}
        if component == "gpu":
            render_nodes = sorted(Path("/dev/dri").glob("renderD*"))
            render_node = next((node for node in render_nodes if node.is_char_device()), None)
            if render_node is not None:
                device_args = {"devices": ["/dev/dri:/dev/dri"], "group_add": [str(render_node.stat().st_gid)]}
            elif level == "demo":
                pytest.skip("GPU Level 2 requires a host render device")
        if component == "npu" and level == "demo" and not Path("/dev/accel/accel0").is_char_device():
            pytest.skip("NPU Level 2 requires a host NPU device")

        unique_id = uuid.uuid4().hex
        image = f"ovms-compose-smoke:{component}-{unique_id}"
        container = f"ovms-compose-smoke-{component}-{unique_id}"
        try:
            run_smoke(context, context.ovms_image, component, image, container, tmp_path, device_args)
            if level != "smoke":
                model_dir = composer_model(component)
                probe.run_demo(context, component, probe.FIXTURES, image, container, tmp_path, device_args, model_dir)
        finally:
            try:
                DockerClient().images.remove(image, force=True)
            except ImageNotFound:
                pass
            except DockerException as error:
                print(f"Could not remove {image}: {error}", flush=True)
