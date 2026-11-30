# Composing a Custom Model Server Image {#ovms_docs_composer}

The image composer creates a smaller release image from an existing OpenVINO Model Server image without recompiling the server. By default, the composed image supports CPU inference with OpenVINO IR models. Feature flags retain optional components from the source image and install required system packages; they cannot add OVMS components that the source image does not contain.

## Prerequisites

- An OVMS source checkout and Python 3.
- Docker Engine with Buildx.
- An OVMS source image based on Ubuntu 22.04, 24.04, or 26.04. Check the source image's Ubuntu version before using a rolling tag such as `latest` or `weekly`.

## Compose an Image

From the repository root, build an image with ONNX model loading and OpenCV, then check that the server starts:

```text
git clone https://github.com/openvinotoolkit/model_server
cd model_server
python3 compose.py --full-image openvino/model_server:weekly --gpu --output-name ovms-custom:gpu
docker run --rm ovms-custom:gpu --help
```

Use the resulting image tag in the [Docker deployment guide](deploying_server_docker.md). For an ONNX serving example, see the [ONNX demo](../demos/using_onnx_model/python/README.md).

## Features

| Flag | Feature |
| --- | --- |
| `--gpu` | Intel GPU inference, including GPU drivers. |
| `--npu` | Intel NPU inference, including the compiler and drivers. |
| `--opencv` | OpenCV shared libraries for server-side OpenCV features. |
| `--python` | Python runtime and Python custom nodes. |
| `--tensorflow` | Direct loading of TensorFlow and TensorFlow Lite models. |
| `--paddle` | Direct loading of PaddlePaddle models. |
| `--onnx` | Direct loading of ONNX models. |
| `--espeak` | eSpeak library and data for Kokoro text-to-speech. |

Combine flags as needed. If the source executable depends on Python or OpenCV, the composer requires the corresponding flag rather than removing those libraries. GPU and NPU use requires compatible hardware and [device access for the container](accelerators.md).

## Options

- `--full-image` selects the source image. The default is `openvino/model_server:weekly`, which is pulled on each run unless `--skip-pull` is set. A tag or digest can be used.
- `--output-name` or `-o` sets the resulting image name; the default is `ovms-custom`.
- `--base-image` overrides the base image selected from the source image.
- `--gpu-driver-version` selects the version passed to the GPU driver installer.
- `--work-dir` selects the generated Dockerfile and build context directory; the default is the current directory.
- `--dry-run` inspects the source image and generates `Dockerfile.compose` without building the image.

Run `python3 compose.py --help` for the full option list.