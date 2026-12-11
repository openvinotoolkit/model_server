# Omni Pipeline Demo {#ovms_demos_omni}

This demo shows how to deploy Qwen3-Omni models in OpenVINO Model Server and use the OpenAI-compatible `chat/completions` and `responses` endpoints. The model accepts text, images, and audio as input and can return text and generated speech.

Here is an example with the preconverted [OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov](https://huggingface.co/OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov) model.

## Prerequisites

**Model Server deployment**: Installed Docker Engine or OVMS binary package according to the [bare metal deployment guide](../../docs/deploying_server_baremetal.md).

**Client**: Install the Python dependencies:

```text
pip install openai numpy sounddevice
```

## Server Deployment

OVMS auto-detects the native, stateful `OMNI` pipeline from the model's talker assets.

:::{dropdown} **Deploying with Docker**

```text
mkdir -p ${HOME}/models
docker run -d -u $(id -u):$(id -g) --rm -p 8000:8000 -v ${HOME}/models:/models:rw \
  openvino/model_server:2026.5.1 --rest_port 8000 \
  --source_model OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov \
  --model_repository_path /models \
  --task text_generation \
  --allowed_media_domains raw.githubusercontent.com
```

:::

:::{dropdown} **Deploying on Bare Metal**

```text
mkdir c:\models
ovms --rest_port 8000 --source_model OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov --model_repository_path c:\models --task text_generation --allowed_media_domains raw.githubusercontent.com
```

:::

Omni models can also be explicitly loaded as `VLM_CB` for continuous batching with text, image, and audio input, but that mode produces text only.

See the [Omni model reference](../../docs/omni.md) for the model layout, request formats, and API details.

## Readiness Check

Wait for the model to load, then verify the model list:

```text
curl http://localhost:8000/v1/models
```

## Request Generation

::::{tab-set}
:::{tab-item} Chat Completions
:sync: Chat Completions
**Text input and output**
```text
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov",
    "messages": [
      {"role": "user", "content": "What is OpenVINO?"}
    ],
    "max_completion_tokens": 256
  }'
```

**Text and audio output**
```text
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov",
    "messages": [
      {"role": "user", "content": "Say three sentences about France."}
    ],
    "modalities": ["text", "audio"],
    "audio": {"voice": "Ethan", "format": "wav"},
    "max_completion_tokens": 256
  }'
```

Chat Completions audio output is unary. The response contains base64-encoded audio in `choices[0].message.audio.data`.
:::
:::{tab-item} Responses API
:sync: Responses API
**Unary text and WAV audio with Python**
```text
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
response = client.responses.create(
    model="OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov",
    input="Tell me three facts about OpenVINO.",
    max_output_tokens=256,
    extra_body={
        "modalities": ["text", "audio"],
        "audio": {"voice": "Chelsie", "format": "wav"},
    },
)

print(response.output_text)
for item in response.output:
    if item.type == "message":
        for part in item.content:
            if part.type == "output_audio":
                with open("output.wav", "wb") as output_file:
                    output_file.write(base64.b64decode(part.data))
```

The response audio is saved directly as a playable WAV file.

**Streaming text and PCM16 audio with playback**
```text
import base64
import numpy as np
import sounddevice as sd
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

with sd.OutputStream(samplerate=24000, channels=1, dtype="int16") as output:
    with client.responses.stream(
        model="OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov",
        input="Tell me three facts about OpenVINO.",
        max_output_tokens=256,
        extra_body={
            "modalities": ["text", "audio"],
            "audio": {"voice": "Chelsie", "format": "pcm16"},
        },
    ) as stream:
        for event in stream:
            if event.type == "response.output_text.delta":
                print(event.delta, end="", flush=True)
            elif event.type == "response.audio.delta":
                samples = np.frombuffer(base64.b64decode(event.delta), dtype=np.int16)
                output.write(samples.reshape(-1, 1))
```

Streaming audio events contain raw 24 kHz, mono, signed 16-bit little-endian samples, so the decoded chunks can be sent directly to an audio output device.
:::
::::

### Audio And Image Input

Audio and image input use the same `input_audio` and image content parts for Chat Completions and Responses. This Python example reuses the `output.wav` file generated by the Responses API example above and combines it with an image passed by URL. Audio input must be base64-encoded; image URLs require the `--allowed_media_domains` parameter used in the deployment commands above:

```text
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

with open("output.wav", "rb") as audio_file:
    audio_data = base64.b64encode(audio_file.read()).decode()
image_url = "https://raw.githubusercontent.com/openvinotoolkit/model_server/refs/heads/releases/2026/5.1/demos/common/static/images/gorilla.jpeg"

response = client.responses.create(
    model="OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov",
    input=[{
        "role": "user",
        "content": [
            {
                "type": "input_audio",
                "input_audio": {"data": audio_data, "format": "wav"},
            },
            {
                "type": "input_image",
                "image_url": image_url,
            },
            {
                "type": "input_text",
                "text": "Describe the image and summarize the recording.",
            },
        ],
    }],
    max_output_tokens=256,
)
print(response.output_text)
```

## API Reference

[Responses Streaming API](https://developers.openai.com/api/reference/resources/responses/streaming-events#response.audio.delta)
