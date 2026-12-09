# Text generation serving with NPU acceleration {#ovms_demos_llm_npu}

This demo serves [OpenVINO/LFM3-1.7B-int4-gq-ov](https://huggingface.co/OpenVINO/LFM3-1.7B-int4-gq-ov) on an Intel NPU with OpenVINO Model Server (OVMS), and sends a streaming request using the OpenAI client.

## Prerequisites

- An Intel NPU with a compatible runtime and driver. Check the model's compatibility information for platform-specific requirements.
- An OVMS build with OpenVINO and OpenVINO GenAI 2026.5.1 or higher and LFM3 support. If the weekly image or binary package does not include that support, use a compatible build.
- On Windows, the [OVMS binary package](../../docs/deploying_server_baremetal.md). On Linux, Docker Engine and an NPU-enabled image.
- Python and pip for the client.

These commands are deployment examples, not confirmation of end-to-end OVMS validation for this model. For NPU deployment, prefer a supported Windows binary package.

## Deploy the model

OVMS detects the model task from the source model metadata. On first startup, it downloads the model into the model repository and loads it on the NPU.

::::{tab-set}
:::{tab-item} Windows
:sync: Windows

In Windows Command Prompt, download and unpack the binary package, then run `setupvars` as described in the [bare-metal deployment guide](../../docs/deploying_server_baremetal.md):

```bat
mkdir c:\models
ovms.exe --rest_port 8000 --source_model OpenVINO/LFM3-1.7B-int4-gq-ov --model_repository_path c:\models --target_device NPU --enable_prefix_caching false --cache_dir .ovcache ^
--plugin_config "{\"MAX_PROMPT_LEN\": 32000, \"NPU_BYPASS_UMD_CACHING\": \"YES\", \"NPUW_LLM_PREFILL_ATTENTION_HINT\": \"HFA\", \"NPUW_ATTN_HFA_FUSED\": \"YES\", \"NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK\": \"NO\"}"
```
:::
:::{tab-item} Linux
:sync: Linux

The container needs access to the host NPU and appropriate device permissions. The command passes `/dev/accel` and adds the first render node's group; depending on the host, additional permissions or device configuration may be needed. It assumes a render node exists under `/dev/dri` and that the container user can write to the model repository and cache directory.

```bash
mkdir -p "$HOME/models"
docker run --rm --user $(id -u):$(id -g) --device /dev/accel --group-add=$(stat -c "%g" /dev/dri/render* | head -n 1) -p 8000:8000 -v "$HOME/models:/models" openvino/model_server:weekly \
--rest_port 8000 --source_model OpenVINO/LFM3-1.7B-int4-gq-ov --model_repository_path /models --target_device NPU --cache_dir /models/.ovcache \
--plugin_config '{"MAX_PROMPT_LEN": 32000, "NPU_BYPASS_UMD_CACHING": "YES", "NPUW_LLM_PREFILL_ATTENTION_HINT": "HFA", "NPUW_ATTN_HFA_FUSED": "YES", "NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK": "NO"}'
```
:::
::::

## Check readiness

Wait for the model to load, then check that it appears in the model list:

```console
curl http://localhost:8000/v1/models
```

## Send a request

Install the OpenAI client:

```console
pip install openai
```

Run the following Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="OpenVINO/LFM3-1.7B-int4-gq-ov",
    messages=[{"role": "user", "content": "What is OpenVINO?"}],
    max_tokens=200,
    stream=True,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## Testing model accuracy

See the [guide to using lm-evaluation-harness](../continuous_batching/accuracy/README.md). Text generation on NPU does not return the log probabilities required for some metrics; use tasks of type `generate_until`, such as `leaderboard_ifeval`.

## Limitations

- Request batching is not supported on NPU; concurrent requests are processed sequentially.
- Beam search is not supported. Greedy search and multinomial sampling are supported.
- Log probabilities are not supported.
- Only a single response can be returned; parameter `n` is not supported.

## References

- [Chat Completions API](../../docs/model_server_rest_api_chat.md)
- [Completions API](../../docs/model_server_rest_api_completions.md)
- [Writing client code](../../docs/clients_genai.md)
- [LLM calculator reference](../../docs/llm/reference.md)