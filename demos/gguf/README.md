# Loading GGUF models in OVMS {#ovms_demos_gguf}

This demo shows how to deploy GGUF model with the OpenVINO Model Server.

OVMS enables OpenVINO GGUF frontend feature to compile model directly from this format. It is a preview feature with possible limitations or missing final optimizations.

Vision language models (VLM) are supported by providing the companion vision projector file with `--mmproj_filename`. It is downloaded next to the model file and the model is served with the `VLM` pipeline, accepting both text and image input. Without `--mmproj_filename` the model is served as text-only.

> **Note**: GGUF VLM models are supported on CPU and GPU with the `VLM` pipeline type only. The `VLM_CB` pipeline type is not supported for GGUF models yet.

This page demonstrate the usage of model Ternary-Bonsai-2-27B PQ2_0.

The model is recommended for GPU.

> **Note**: Other models and hardware may not give satisfactory performance yet.
Check the [list of supported models](https://github.com/openvinotoolkit/openvino/blob/master/src/frontends/gguf/docs/supported_models.md) for more details.

If the model already exists locally, it will skip the downloading and immediately start the serving.

> **NOTE:** Optionally, to only download the model and omit the serving part, use `--pull` parameter and remove `--rest_port`.


Deploy the model:

::::{tab-set}
:::{tab-item} Docker (Linux)
:sync: docker
Start docker container:
```bash
mkdir -p ${HOME}/models
export GPU_ARGS=$(if ls /dev/dri/render* >/dev/null 2>&1; then echo "--device /dev/dri --group-add $(stat -c '%g' /dev/dri/render* | head -n1)"; fi)
docker run -d --rm ${GPU_ARGS} --user $(id -u):$(id -g) -p 8000:8000 -v ${HOME}/models:/models/:rw \
  openvino/model_server:weekly \
    --rest_port 8000 \
    --model_repository_path /models/ \
    --source_model prism-ml/Ternary-Bonsai-2-27B-gguf \
    --gguf_filename Ternary-Bonsai-2-27B-PQ2_0.gguf \
    --mmproj_filename Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf \
    --model_name prism-ml/Ternary-Bonsai-2-27B
```
:::

:::{tab-item} Bare metal (Windows)
:sync: bare-metal
```bat
mkdir C:\models
ovms --rest_port 8000 ^
  --model_repository_path C:\models ^
  --source_model prism-ml/Ternary-Bonsai-2-27B-gguf ^
  --gguf_filename Ternary-Bonsai-2-27B-PQ2_0.gguf ^
  --mmproj_filename Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf ^
  --model_name prism-ml/Ternary-Bonsai-2-27B
```
:::
::::

Then send a request to the model:

```text
curl http://localhost:8000/v1/chat/completions -s -H "Content-Type: application/json" \
                                                  -d '{"model": "prism-ml/Ternary-Bonsai-2-27B", "stream":false, "messages": [{"role": "system","content": "You are a helpful assistant."}, {"role": "user","content": "What is the capital of France in one word?"}]}' \
| jq .
```

Example response would be:

```text
{
  "choices": [
    {
      "finish_reason": "stop",
      "index": 0,
      "logprobs": null,
      "message": {
        "content": "Paris",
        "role": "assistant",
        "tool_calls": []
      }
    }
  ],
  "created": 1756986130,
  "model": "prism-ml/Ternary-Bonsai-2-27B",
  "object": "chat.completion",
  "usage": {
    "prompt_tokens": 54,
    "completion_tokens": 1,
    "total_tokens": 55
  }
}
```

Since the projector was loaded with `--mmproj_filename`, the model also accepts images:

```text
curl http://localhost:8000/v1/chat/completions -s -H "Content-Type: application/json" \
  -d '{"model": "prism-ml/Ternary-Bonsai-2-27B", "stream":false, "max_tokens": 100, "messages": [{"role": "user", "content": [{"type": "text", "text": "Describe what is on the picture."}, {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/openvinotoolkit/model_server/main/demos/common/static/images/zebra.jpeg"}}]}]}' \
| jq .
```

> **NOTE:** When using a local `graph.pbtxt`, the projector path can be set with `mmproj_path` in `LLMCalculatorOptions`. If it is not set and `pipeline_type: VLM` is specified, a single `*mmproj*.gguf` file located next to the model file is detected automatically.

> **NOTE:** Model downloading feature is described in depth in separate documentation page: [Pulling HuggingFaces Models](../../docs/pull_hf_models.md).
