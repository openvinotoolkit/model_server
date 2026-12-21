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

"""Container lifecycle and Level 2 requests for composer functional tests."""

import json
import math
import re
import struct
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from tests.functional.constants.ovms_type import OvmsType
from tests.functional.constants.target_device import TargetDevice
from tests.functional.fixtures.server import start_ovms
from tests.functional.object_model.inference_helpers import check_model_readiness
from tests.functional.object_model.ovms_docker import OvmsDockerParams
from tests.functional.utils.docker import DockerClient, DockerContainer
from tests.functional.utils.http.base import HttpMethod
from tests.functional.utils.http.client_auth.auth import NoAuthConfigurationProvider
from tests.functional.utils.http.http_client_factory import HttpClientFactory
from tests.functional.utils.inference.communication import REST
from tests.functional.utils.inference.inference_client_factory import InferenceClientFactory
from tests.functional.utils.inference.serving.kf import KFS

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/docker_compose_fixtures"


def mount(source, destination):
    return DockerContainer.volume(str(source), destination)


@contextmanager
def server(context, container, image, volumes, device_args, server_args, target_device):
    port = context.port_manager_rest.get_port()
    params = OvmsDockerParams(name=container, image=image, models=[], rest_port=port, grpc_port=0,
                              target_device=target_device)
    docker_kwargs = {"volumes": volumes, "devices": device_args.get("devices", []),
                     "group_add": device_args.get("group_add", []), "network": None, "privileged": False,
                     "ports": {f"{port}/tcp": ("127.0.0.1", port)}}
    instance_params = {
        "image": DockerClient().images.get(image),
        "command": [*server_args, "--rest_port", str(port), "--rest_workers", "2"],
        "name": container,
        "docker_kwargs": docker_kwargs,
        "instance_kwargs": {"container_folder": None, "rest_port": port, "grpc_port": None,
                            "target_device": target_device},
    }
    instance = None
    previous_objects = len(context.test_objects)
    try:
        result = start_ovms(context, params, ensure_started=False, ovms_type_to_start=OvmsType.DOCKER,
                    ovms_instance_params=instance_params)
        instance = result.ovms
        instance.ensure_started(result.models, timeout=60, os_type=context.base_os)
        client = HttpClientFactory.get(NoAuthConfigurationProvider.get(url=f"http://127.0.0.1:{port}", proxies={}))
        yield instance, client, port
    finally:
        if instance is None and len(context.test_objects) > previous_objects:
            instance = context.test_objects[-1]
        if instance is not None:
            instance.cleanup()
            context.test_objects.remove(instance)
        else:
            context.port_manager_rest.release_port(port)


def wait_ready(port, model):
    model_info = SimpleNamespace(name=model, version=None)
    check_model_readiness(model_info, port, InferenceClientFactory.get_client(KFS, REST), timeout=60)


def validate_wav(payload):
    if payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise ValueError("not a WAV")
    offset = 12
    frame_size = audio_size = 0
    while offset + 8 <= len(payload):
        chunk, size = struct.unpack_from("<4sI", payload, offset)
        offset += 8
        if offset + size > len(payload):
            raise ValueError("truncated WAV chunk")
        if chunk == b"fmt ":
            if size < 16:
                raise ValueError("invalid WAV format chunk")
            encoding, _, _, _, frame_size, _ = struct.unpack_from("<HHIIHH", payload, offset)
            if encoding not in (1, 3) or frame_size <= 0:
                raise ValueError("unsupported WAV format")
        elif chunk == b"data":
            audio_size = size
        offset += size + (size % 2)
    if not frame_size or audio_size < frame_size or audio_size % frame_size:
        raise ValueError("missing WAV samples")


def validate_response(component, payload, repo_fixture):
    if component == "espeak":
        validate_wav(payload)
        return
    result = json.loads(payload)
    if component == "base":
        text = result["choices"][0]["text"]
        if not isinstance(text, str) or not text.strip() or result["usage"]["completion_tokens"] <= 0:
            raise ValueError("empty CPU text completion")
        return
    outputs = result["outputs"]
    if not outputs or not all(output.get("data") for output in outputs):
        raise ValueError("empty inference output")
    if component == "opencv":
        data = outputs[0]["data"]
        if len(data) != 60 or set(data) != {11, 21, 31}:
            raise ValueError("incorrect decoded pixels")
    elif component == "python" and repo_fixture:
        (output,) = outputs
        expected = {"name": "out", "datatype": "FP32", "shape": [1, 3], "data": [11, 22, 33]}
        if any(output.get(key) != value for key, value in expected.items()):
            raise ValueError(f"incorrect tensor from Python node: {outputs}")


def model_mounts(component, work_dir, model_dir):
    if component == "python":
        handler = "src/test/mediapipe/python/scripts/add_two_inputs.py"
        return (mount(ROOT / "src/test/mediapipe/graphpythonsummator.pbtxt", "/summator.pbtxt")
            | mount(ROOT / handler, f"/ovms/{handler}"))
    graph_path = None
    if component in ("base", "espeak"):
        if component == "base":
            graph_path = ROOT / "src/test/llm/lm_cb_regular.pbtxt"
        else:
            graph_path = ROOT / "src/test/audio/graph_tts.pbtxt"
    if model_dir is None or not model_dir.is_dir():
        raise RuntimeError(f"missing model directory for {component}: {model_dir}")
    args = mount(model_dir, "/model")
    if graph_path is not None:
        graph = graph_path.read_text()
        graph = re.sub(r'models_path:.*', 'models_path: "/model"', graph)
        graph_name = {"base": "llm.pbtxt", "espeak": "tts.pbtxt"}.get(component, "embeddings.pbtxt")
        if component == "base":
            graph = re.sub(r'^[ \t]*device:.*$', '', graph, flags=re.MULTILINE)
            graph = re.sub(r'^([ \t]*models_path:.*)$', r'\1\n        device: "CPU"',
                           graph, flags=re.MULTILINE)
        path = work_dir / graph_name
        path.write_text(graph)
        args.update(mount(path, f"/{graph_name}"))
    return args


def demo_request(component, fixture, endpoint, repo_fixture):
    if component == "opencv":
        image = b"P6\n1 1\n255\n\x0a\x14\x1e"
        body = struct.pack("<I", len(image)) + image
        header = json.dumps({"inputs": [{"name": "input", "shape": [1], "datatype": "BYTES",
                                         "parameters": {"binary_data_size": len(body)}}]}).encode()
        return header + body, len(header)
    if repo_fixture and component in ("onnx", "paddle"):
        return None, None
    binary = fixture / "request.bin"
    if endpoint.startswith("/v2/") and binary.is_file():
        length = (fixture / "header-length").read_text().strip()
        if not re.fullmatch(r"[1-9][0-9]*", length):
            raise ValueError("header-length must be a positive integer")
        return binary.read_bytes(), int(length)
    return (fixture / "request.json").read_bytes(), None


def run_demo(context, component, fixtures, image, container, work_dir, device_args, model_dir):
    model_component = "onnx" if component in ("gpu", "npu") else component
    endpoint = {"base": "/v3/completions", "espeak": "/v1/audio/speech"}.get(
        component, "/v2/models/smoke/infer")
    fixture = (fixtures / model_component).resolve()
    repo_fixture = fixture == FIXTURES / model_component
    volumes = {}
    target_device = TargetDevice.CPU
    docker_devices = dict(device_args)
    if component == "gpu":
        target_device = TargetDevice.GPU
    if component == "npu":
        device = Path("/dev/accel/accel0")
        if not device.is_char_device():
            raise RuntimeError(f"missing host NPU device {device}")
        docker_devices = {"devices": ["/dev/accel:/dev/accel"], "group_add": [str(device.stat().st_gid)]}
        target_device = TargetDevice.NPU
    if component == "opencv":
        volumes.update(mount(ROOT / "src/test/increment_1x3x4x5", "/ir"))
        server_args = ["--model_name", "smoke", "--model_path", "/ir", "--layout", "NHWC:NCHW"]
    else:
        config = fixture / "config.json"
        if not config.is_file():
            raise RuntimeError(f"missing composer test fixture: {config}")
        if component in ("gpu", "npu"):
            config_data = json.loads(config.read_text())
            config_data["model_config_list"][0]["config"]["target_device"] = component.upper()
            config = work_dir / "config.json"
            config.write_text(json.dumps(config_data))
            volumes.update(mount(config, "/demo/config.json"))
        else:
            volumes.update(mount(fixture, "/demo"))
        if repo_fixture:
            volumes.update(model_mounts(model_component, work_dir, model_dir))
        server_args = ["--config_path", "/demo/config.json"]
    body, header_length = demo_request(model_component, fixture, endpoint, repo_fixture)
    with server(context, container, image, volumes, docker_devices, server_args, target_device) as (ovms, client, port):
        wait_ready(port, "smoke")
        if body is None:
            response = client.request(HttpMethod.GET, "v2/models/smoke", timeout=10)
            (tensor,) = response["inputs"]
            shape = tensor["shape"]
            if len(shape) != 4 or min(shape) <= 0 or math.prod(shape) > 224 * 224 * 3:
                raise ValueError(f"unexpected classifier input shape: {shape}")
            tensor["data"] = [0] * math.prod(shape)
            body = json.dumps({"inputs": [tensor]}).encode()
        headers = {"Content-Type": "application/json"}
        if header_length is not None:
            headers = {
                "Content-Type": "application/octet-stream",
                "Inference-Header-Content-Length": str(header_length),
            }
        response = client.request(HttpMethod.POST, endpoint.lstrip("/"), data=body, headers=headers,
                                  timeout=30, raw_response=True)
        validate_response(model_component, response.content, repo_fixture)
        if component == "opencv":
            if "Using OpenCV image decoder:" not in ovms.get_logs_as_txt():
                raise RuntimeError("OpenCV decoder was not used")
    return f"{endpoint} returned the expected response."
