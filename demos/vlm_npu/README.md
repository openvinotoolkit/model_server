# NPU for Visual Language Models {#ovms_demos_vlm_npu}

This demo serves [OpenVINO/LFM3-VL-2B-int4-gq-ov](https://huggingface.co/OpenVINO/LFM3-VL-2B-int4-gq-ov) on an Intel NPU with OpenVINO Model Server (OVMS), and sends a streaming image request using the OpenAI client.

## Prerequisites

- An Intel NPU with a compatible runtime and driver. Check the model's compatibility information for platform-specific requirements.
- An OVMS build with OpenVINO and OpenVINO GenAI 2026.5.1 or higher and LFM3-VL support. If the weekly image or binary package does not include that support, use a compatible build.
- On Windows, the [OVMS binary package](../../docs/deploying_server_baremetal.md). On Linux, Docker Engine and an NPU-enabled image.
- Python and pip for the client.

These commands are deployment examples, not confirmation of end-to-end OVMS validation for this model.

## Deploy the model

OVMS detects the model task from the source model metadata. On first startup, it downloads the model into the model repository and loads it on the NPU.

The examples allow remote media from all domains and follow redirects. This can expose the server to server-side request forgery (SSRF). For production, restrict `--allowed_media_domains` and avoid enabling redirects unless required; see the [security considerations](../../docs/security_considerations.md).

::::{tab-set}
:::{tab-item} Windows
:sync: Windows

In Windows Command Prompt, download and unpack the binary package, then run `setupvars` as described in the [bare-metal deployment guide](../../docs/deploying_server_baremetal.md):

```bat
mkdir c:\models
set OVMS_MEDIA_URL_ALLOW_REDIRECTS=1
ovms.exe --rest_port 8000 --source_model OpenVINO/LFM3-VL-2B-int4-gq-ov --model_repository_path c:\models --target_device NPU --enable_prefix_caching false --cache_dir .ovcache --allowed_media_domains all ^
--plugin_config "{\"MAX_PROMPT_LEN\": 32000, \"NPU_BYPASS_UMD_CACHING\": \"YES\", \"NPUW_LLM_PREFILL_ATTENTION_HINT\": \"HFA\", \"NPUW_ATTN_HFA_FUSED\": \"YES\", \"NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK\": \"NO\"}"
```
:::
:::{tab-item} Linux
:sync: Linux

The container needs access to the host NPU and appropriate device permissions. The command passes `/dev/accel` and adds the first render node's group; depending on the host, additional permissions or device configuration may be needed. It assumes a render node exists under `/dev/dri` and that the container user can write to the model repository.

```bash
mkdir -p "$HOME/models"
docker run -d --device /dev/accel --group-add $(stat -c '%g' /dev/dri/render* | head -n1) -e "OVMS_MEDIA_URL_ALLOW_REDIRECTS=1" -u $(id -u):$(id -g) \
--rm -p 8000:8000 -v "$HOME/models:/models:rw" openvino/model_server:weekly \
--rest_port 8000 --model_repository_path /models --source_model OpenVINO/LFM3-VL-2B-int4-gq-ov --target_device NPU --allowed_media_domains all --cache_dir /models/.ovcache \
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
image_url = "https://placecats.com/300/200"

stream = client.chat.completions.create(
    model="OpenVINO/LFM3-VL-2B-int4-gq-ov",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Describe this image."},
            ],
        }
    ],
    stream=True,
    extra_body={"chat_template_kwargs": {"enable_thinking": "true"}},
    tools=[],
)

printing_reasoning_started = False
printing_content_started = False
for chunk in stream:
    if not chunk.choices:
        continue
    delta = chunk.choices[0].delta
    content = getattr(delta, "content", None)
    reasoning = getattr(delta, "reasoning_content", None)

    if content:
        if not printing_content_started:
            printing_content_started = True
            print("\ncontent:\n", end="", flush=True)
        print(content, end="", flush=True)
    if reasoning:
        if not printing_reasoning_started:
            printing_reasoning_started = True
            print("reasoning_content:\n", end="", flush=True)
        print(reasoning, end="", flush=True)
```

## Benchmarking VLM

For setup instructions and usage examples, see [VLM Requests](../benchmark/openai/README.md#vlm-requests).

## Testing model accuracy

See the [guide to using lm-evaluation-harness](../continuous_batching/accuracy/README.md).

## Limitations

- Request batching is not supported on NPU; concurrent requests are processed sequentially.
- Beam search is not supported. Greedy search and multinomial sampling are supported.
- Log probabilities are not supported.
- Only a single response can be returned; parameter `n` is not supported.

## References

- [Chat Completions API](../../docs/model_server_rest_api_chat.md)
- [Writing client code](../../docs/clients_genai.md)
- [LLM calculator reference](../../docs/llm/reference.md)