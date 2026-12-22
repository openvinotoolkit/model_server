# OVMS Pull mode {#ovms_docs_pull}

This document describes how to use the OpenVINO Model Server (OVMS) pull feature to automate deployment configuration for Generative AI models. When pulling models from [Hugging Face Hub](https://huggingface.co/) in IR or GGUF format, no additional setup is required. However, when pulling models in PyTorch format, you need additional Python dependencies on a bare-metal host so that `optimum-cli` is available to the OVMS executable. In summary, you have three options:

- pull pre-configured models in IR format (recommended)
- pull GGUF models from Hugging Face
- pull models with automatic conversion and quantization via `optimum-cli` (described in [pulling with conversion](./pull_optimum_cli.md))
- pull GGUF models from OCI registries (described in [pulling OCI models](./pull_oci_models.md))

> **Note:** Models in IR format must be exported using `optimum-cli`, including tokenizer and detokenizer files (also in IR format), if applicable. If they are missing, add them with `convert_tokenizer --with-detokenizer`.

## Pulling pre-configured models

There is a special OVMS mode that pulls a model from Hugging Face without starting the service. It is triggered by the `--pull` parameter. The application exits after the model is downloaded. Without `--pull`, the model is deployed and the server starts.

::::{tab-set}
:::{tab-item} With Docker
:sync: docker
**Required:** Docker Engine installed
```text
docker run --user $(id -u):$(id -g) --rm -v <model_repository_path>:/models:rw openvino/model_server:latest-gpu --pull --source_model <model_name_in_HF> --model_repository_path /models --model_name <external_model_name> --target_device <DEVICE> [--gguf_filename SPECIFIC_QUANTIZATION_FILENAME.gguf] --task <task> [TASK_SPECIFIC_PARAMETERS]
```
:::

:::{tab-item} On Bare-metal Host
:sync: baremetal
**Required:** OpenVINO Model Server package - see [deployment instructions](./deploying_server_baremetal.md) for details.

```text
ovms --pull --source_model <model_name_in_HF> --model_repository_path <model_repository_path> --model_name <external_model_name> --target_device <DEVICE> [--gguf_filename SPECIFIC_QUANTIZATION_FILENAME.gguf] --task <task> [TASK_SPECIFIC_PARAMETERS]
```
:::
::::

> **Note:** GGUF models are supported only with `--task text_generation`. For a list of supported models, see the [blog](https://blog.openvino.ai/blog-posts/openvino-genai-supports-gguf-models).

Example for pulling `OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov`:

::::{tab-set}
:::{tab-item} With Docker
:sync: docker
**Required:** Docker Engine installed

```text
docker run --user $(id -u):$(id -g) --rm -v <model_repository_path>:/models:rw openvino/model_server:latest-gpu --pull --source_model "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov" --model_repository_path /models --model_name Phi-3-mini-FastDraft-50M-int8-ov --task text_generation
```
:::

:::{tab-item} On Bare-metal Host
:sync: baremetal
**Required:** OpenVINO Model Server package - see [deployment instructions](./deploying_server_baremetal.md) for details.

```text
ovms --pull --source_model "OpenVINO/Phi-3-mini-FastDraft-50M-int8-ov" --model_repository_path /models --model_name Phi-3-mini-FastDraft-50M-int8-ov --task text_generation
```
:::
::::

Example for pulling the GGUF model `unsloth/Llama-3.2-1B-Instruct-GGUF` with Q4_K_M quantization:

::::{tab-set}
:::{tab-item} With Docker
:sync: docker
**Required:** Docker Engine installed

```text
docker run --user $(id -u):$(id -g) --rm -v <model_repository_path>:/models:rw openvino/model_server:latest --pull --source_model "unsloth/Llama-3.2-1B-Instruct-GGUF" --model_repository_path /models --model_name unsloth/Llama-3.2-1B-Instruct-GGUF --task text_generation --gguf_filename Llama-3.2-1B-Instruct-Q4_K_M.gguf
```
:::

:::{tab-item} On Bare-metal Host
:sync: baremetal
**Required:** OpenVINO Model Server package - see [deployment instructions](./deploying_server_baremetal.md) for details.
```text
ovms --pull --source_model "unsloth/Llama-3.2-1B-Instruct-GGUF" --model_repository_path /models --model_name unsloth/Llama-3.2-1B-Instruct-GGUF --task text_generation --gguf_filename Llama-3.2-1B-Instruct-Q4_K_M.gguf
```
:::
::::

## Pulling models outside OpenVINO organization

It is possible to pull models outside the OpenVINO organization.

Example for pulling `Echo9Zulu/phi-4-int4_asym-awq-ov`:

```text
ovms --pull --source_model Echo9Zulu/phi-4-int4_asym-awq-ov --model_repository_path /models --model_name phi-4-int4_asym-awq-ov --target_device CPU --task text_generation
```

> **Note:** These models are NOT tested by OpenVINO team, and their accuracy or performance is not guaranteed.

Check [parameters page](./parameters.md) for detailed descriptions of configuration options and parameter usage.

If you want to set up a model and start the server in one step, follow the [instructions](./starting_server.md).

> **Note:** When using pull mode, you need both read and write permissions for the model repository.

## Pulling Image Generation Models with LoRA Adapters

For image generation tasks, you can additionally specify LoRA adapters to be downloaded alongside the base model using the `--source_loras` parameter:

```text
ovms --rest_port 8000 \
  --model_repository_path /models/ \
  --task image_generation \
  --source_model stabilityai/stable-diffusion-xl-base-1.0 \
  --source_loras "xray=DoctorDiffusion/doctor-diffusion-s-xray-xl-lora@DD-xray-v1.safetensors,ukiyo=KappaNeuro/ukiyo-e-art@Ukiyo-e Art.safetensors"
```

The `--source_loras` format is a comma-separated list of `alias=source[:alpha]` entries. Supported source types:
- Hugging Face repository: `alias=org/repo` or `alias=org/repo@filename.safetensors`
- Direct URL: `alias=https://url/to/file.safetensors`
- Local file (Linux): `alias=/path/to/file.safetensors`
- Local file (Windows): `alias=C:\path\to\file.safetensors`
- Relative local file: `alias=./path/to/file.safetensors`

Each adapter can optionally specify a default alpha weight: `alias=source:0.7` (default: `1.0`).

For more details, see the [LoRA Adapters documentation](./image_generation/reference.md#lora-adapters).

## Pull revisions and repository selection

Hugging Face repositories can be pinned to a branch, tag, or commit with `--source_revision`. The default remains `main`. Repositories are listed through the provider API and downloaded through HTTP without invoking Git. Use `--source_include` and `--source_exclude` to select repository-relative source files or glob patterns, and `--source_subfolder` to expose a repository subfolder as the model root.

```text
ovms --pull --source_model OpenVINO/gemma-4-12B-it-int4-ov --source_revision main --source_include 'openvino_*.xml' --source_include 'openvino_*.bin' --model_repository_path /models --task text_generation
```

Use `--download_workers` to limit concurrent file transfers. `--pull` downloads a missing destination and synchronizes differences in an existing downloaded snapshot automatically, so `--update_models` is not needed. `--overwrite_models` remains the explicit destructive replacement mode.

Without `--port` or `--rest_port`, `--pull` downloads or updates the model and exits after graph configuration is created. When `--port` or `--rest_port` is set together with `--pull`, OVMS synchronizes the model and starts the server in the same invocation.

ModelScope is supported through its native file-list API when `HF_ENDPOINT` points to `modelscope.ai` or `www.modelscope.cn`. The default ModelScope revision is `master`. Hugging Face repositories use `Link` headers for paginated tree listings and pin mutable revisions to the commit returned by the Hub API.

OCI model references use `oci://` and currently support a single GGUF weight from OCI model manifests. Docker Hub Bearer authentication and generic registry Bearer challenges are supported. OCI manifests that are indexes select a matching `linux/amd64` or `linux/arm64` descriptor. Private registries can use `OCI_TOKEN`; `HF_TOKEN` is never used as an OCI credential. Unsupported or ambiguous media types and platform descriptors return an explicit error.

```text
ovms --pull --source_model oci://docker.io/ai/gemma3:latest --model_repository_path /models --task text_generation
```

## Resuming an interrupted pull

HTTP snapshot pulls use staged files, `.ovms_part` partial downloads, `.ovms-pull.transaction` journals and a `.ovms-pull.json` manifest.

- `.ovms_part` is kept beside the staged file until the transfer completes. The next pull retries the file and requests the remaining byte range when the server supports HTTP `Range`.
- If the server ignores `Range`, OVMS restarts that file from byte zero.
- `.ovms-pull.json` records the source, pinned revision, selected file paths, sizes and available content identities.
- `.ovms-pull.transaction` and `.ovms-pull.backup` record in-progress update state. After an interrupted or forced termination, OVMS restores the previous snapshot before a new pull begins.
- Completed files are published only after transfer and available size/digest checks pass.

Existing `.lfswip` and `.lfs_part` state left by legacy libgit2 pulls is not used by the HTTP snapshot provider. Re-run with `--overwrite_models` to replace an existing legacy checkout.

Pressing **Ctrl+C** or sending `SIGINT`/`SIGTERM` requests orderly server shutdown. Partial files and transaction state remain on disk for the next pull invocation.

> **Note:** Range resume depends on the remote server honoring ranged GET requests. Hugging Face Hub supports ranged downloads; private mirrors must enable the same behavior.


## Updating model runtime parameters

When pulling a model from Hugging Face, a special configuration file, `graph.pbtxt`, is created with runtime parameters and pipeline configuration.
You can update it with OVMS CLI in two ways:
- Re-run the same pull command. This updates `graph.pbtxt` and keeps the remaining model files.
- Use the `--configure` option:
```text
ovms --configure --model_path /models/model1 --task text_generation --target_device GPU --cache_size 5 --cache_dir .ov_cache
```
