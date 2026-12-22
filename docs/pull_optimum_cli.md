# OVMS Pull mode with optimum cli {#ovms_docs_pull_optimum}

This document describes how to leverage OpenVINO Model Server (OVMS) pull feature to automate deployment of generative models from HF with conversion and quantization in runtime.

Use a custom Docker image with `optimum-cli` and its Python dependencies, or
install additional Python dependencies in the bare-metal package. The standard
OVMS image does not include these extra packages.

> **Note:** This procedure might increase memory usage during the model conversion and requires downloading the original model. Expect memory usage at least to the level of original model size during the conversion.

## Build the Custom Docker Image

Clone the repository and use the [image composer](image_composer.md) to add the
extra Python requirements and retain the ONNX frontend needed for conversion:

```bash
git clone https://github.com/openvinotoolkit/model_server.git
cd model_server
python3 compose.py --full-image openvino/model_server:weekly --onnx \
	--python_requrements https://raw.githubusercontent.com/openvinotoolkit/model_server/refs/heads/main/demos/python_demos/requirements.txt \
	--output-name ovms-python:custom --work-dir .compose-python
```

The resulting `ovms-python:custom` image is used by the Docker commands below.
This build is not needed when following the bare-metal instructions.

## Prepare models folder

```console
mkdir models
```

## Add optimum-cli to OVMS installation on windows

```bat
curl -L https://github.com/openvinotoolkit/model_server/releases/download/v2026.5.1/ovms_windows.zip -o ovms.zip
tar -xf ovms.zip
ovms\python\python -m pip install -r https://raw.githubusercontent.com/openvinotoolkit/model_server/refs/heads/main/demos/common/export_models/requirements.txt
set "PATH=%CD%\ovms;%CD%\ovms\python\Scripts;%PATH%"
```
Then use the ovms cli commands described in `Pulling the models` section

## Pulling the models

Using `--pull` parameter, we can use OVMS to download the model, quantize and compress to required format. The model will be prepared to the deployment in the configured `--model_repository_path`. Without `--pull` parameter, OVMS will start serving immediately after the model is prepared.

::::{tab-set}
:::{tab-item} With Docker
:sync: docker
**Required:** Docker Engine installed

```text
docker run -u $(id -u):$(id -g) --rm -v <model_repository_path>:/models:rw ovms-python:custom --pull --source_model <model_name_in_HF> --model_repository_path /models --model_name <external_model_name> --target_device <DEVICE> --weight-format int8 --task <task> [TASK_SPECIFIC_PARAMETERS]
```
:::

:::{tab-item} On Baremetal Host
:sync: baremetal
```text
ovms --pull --source_model <model_name_in_HF> --model_repository_path <model_repository_path> --model_name <external_model_name> --target_device <DEVICE> --weight-format int8 --task <task> [TASK_SPECIFIC_PARAMETERS]
```
:::
::::

Example for pulling `Qwen/Qwen3-4B`:

```bat
ovms --pull --source_model "Qwen/Qwen3-4B" --model_repository_path c:\models --model_name Qwen3-4B --target_device CPU --task text_generation --weight-format int8
```
::::{tab-set}
:::{tab-item} With Docker
:sync: docker
**Required:** Docker Engine installed

```bash
mkdir -p models
docker run -u $(id -u):$(id -g) -e HF_HOME=/tmp -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor --rm -v $(pwd)/models:/models:rw ovms-python:custom --pull --source_model "Qwen/Qwen3-4B" --model_repository_path /models --model_name Qwen3-4B --task text_generation --weight-format int8
```
:::

:::{tab-item} On Baremetal Host
:sync: baremetal
**Required:** OpenVINO Model Server package - see [deployment instructions](./deploying_server_baremetal.md) for details.

```bat
ovms --pull --source_model "Qwen/Qwen3-4B" --model_repository_path c:\models --model_name Qwen3-4B --task text_generation --weight-format int8
```
:::
::::


Check [parameters page](./parameters.md) for detailed descriptions of configuration options and parameter usage.


## Additional considerations

When using pull mode you need both read and write access rights to local models repository.

You may need read permissions to the source model in Hugging Face Hub. Pass the access token via environment variable just like with hf_cli application.

You can mount the HuggingFace cache to avoid downloading the original model in case it was pulled earlier.

Below is an example pull command with optimum model cache directory sharing for model download:

```bash
docker run -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e HF_HOME=/hf_home/cache --user $(id -u):$(id -g) --group-add=$(id -g) -v ${HOME}/.cache/huggingface/:/hf_home/cache -v $(pwd)/models:/models:rw ovms-python:custom --pull --model_repository_path /models --source_model meta-llama/Llama-3.2-1B-Instruct --task text_generation --weight-format int8
```

or deploy without caching the model files with passed HF_TOKEN for authorization:
```text
docker run -p 8000:8000 -e HF_TOKEN=$HF_TOKEN ovms-python:custom --model_repository_path /tmp --source_model meta-llama/Llama-3.2-1B-Instruct --task text_generation --weight-format int8 --target_device CPU --rest_port 8000
```