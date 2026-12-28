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

import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import pytest
import requests
from filelock import FileLock
from huggingface_hub import snapshot_download

from tests.functional import config


ONNX_URL = ("https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
            "classification/resnet/model/resnet50-caffe2-v1-9.onnx")
PADDLE_URL = "https://paddle-imagenet-models-name.bj.bcebos.com/dygraph/inference/MobileNetV3_large_x1_0_infer.tar"
HF_MODELS = {
    "base": "mzeglars/dummy-cyclic-gpt2-ov",
    "espeak": "OpenVINO/Kokoro-82M-int8-ov",
}
MODEL_FILES = {
    "base": ("openvino_model.xml", "openvino_model.bin", "openvino_tokenizer.xml", "openvino_tokenizer.bin",
             "openvino_detokenizer.xml", "openvino_detokenizer.bin"),
    "espeak": ("openvino_model.xml", "openvino_model.bin", "voices/af_alloy.bin"),
    "onnx": ("1/resnet50-caffe2-v1-9.onnx",),
    "paddle": ("1/inference.pdmodel", "1/inference.pdiparams"),
}


def download_file(url, destination):
    with requests.get(url, stream=True, timeout=(10, 120)) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            for block in response.iter_content(chunk_size=1024 * 1024):
                output.write(block)


def download_model(component, destination):
    if component in HF_MODELS:
        snapshot_download(repo_id=HF_MODELS[component], local_dir=destination, token=config.huggingface_token)
    elif component == "onnx":
        version_dir = destination / "1"
        version_dir.mkdir()
        download_file(ONNX_URL, version_dir / "resnet50-caffe2-v1-9.onnx")
    elif component == "paddle":
        archive_path = destination / "model.tar"
        download_file(PADDLE_URL, archive_path)
        version_dir = destination / "1"
        version_dir.mkdir()
        with tarfile.open(archive_path) as archive:
            for name in ("inference.pdmodel", "inference.pdiparams"):
                member = archive.getmember(f"./MobileNetV3_large_x1_0_infer/{name}")
                if not member.isfile():
                    raise ValueError(f"Invalid Paddle model archive member: {name}")
                with archive.extractfile(member) as source, (version_dir / name).open("wb") as output:
                    shutil.copyfileobj(source, output)
        archive_path.unlink()


def model_complete(path, component):
    return all(
        (path / name).is_file() and (path / name).stat().st_size > 0 for name in MODEL_FILES[component]
    )


def prepare_model(component, cache_dir):
    model_key = HF_MODELS.get(component, component)
    model_dir = cache_dir / model_key
    if model_complete(model_dir, component):
        return model_dir
    if config.airplane_mode:
        raise RuntimeError(f"Composer model is missing or incomplete in offline mode: {model_dir}")
    with tempfile.TemporaryDirectory(prefix=f"{model_key.replace('/', '-')}-", dir=cache_dir) as temporary_dir:
        staging_dir = Path(temporary_dir) / "model"
        staging_dir.mkdir()
        download_model(component, staging_dir)
        if not model_complete(staging_dir, component):
            raise RuntimeError(f"Composer model download is missing or incomplete: {model_key}")
        for path in (staging_dir, *staging_dir.rglob("*")):
            if not path.is_symlink():
                path.chmod(0o755 if path.is_dir() else 0o644)
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        if model_dir.exists():
            shutil.rmtree(model_dir)
        os.replace(staging_dir, model_dir)
    return model_dir


@pytest.fixture
def composer_model(request):
    cache_dir = Path(os.environ.get("TEST_LLM_PATH") or Path(config.ovms_c_repo_path) / "src/test/llm_testing")
    lock = None

    def get_model(component):
        nonlocal lock
        if component == "tensorflow":
            return Path(config.ovms_c_repo_path) / "src/test/dummy_tflite"
        if component in ("gpu", "npu"):
            component = "onnx"
        if component in MODEL_FILES:
            if lock is None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                lock = FileLock(str(cache_dir / ".model-cache.lock"))
                lock.acquire()
                request.addfinalizer(lock.release)
            return prepare_model(component, cache_dir)
        return None

    return get_model
