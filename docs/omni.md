# Omni Model Support

OpenVINO Model Server supports **Qwen3-Omni** models — multimodal models that accept text, images, and audio as input and produce text and speech as output.

## Supported Models

- Qwen3-Omni Dense (INT4/INT8/FP16/FP32)
- Qwen3-Omni MoE (INT4/INT8/FP16/FP32)

A preconverted model is available at [OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov](https://huggingface.co/OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov). Hugging Face access is required while the model repository is private.

## Quick Start

Native Omni serving uses the stateful `OMNI` pipeline auto-detected from the model's talker assets. An Omni model can also be explicitly loaded as `VLM_CB` for continuous batching with text, image, and audio input, but that mode is text-only and does not load the talker for audio output.

### Model Setup

OVMS auto-detects the stateful Omni pipeline when the model directory contains the text embeddings model, a vision or audio encoder, and the speech generation models (`openvino_talker_model.xml` or `openvino_audio_decoder_model.xml`).

```
models/OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov/
├── openvino_language_model.xml          # thinker language model
├── openvino_text_embeddings_model.xml
├── openvino_vision_embeddings_model.xml
├── openvino_audio_encoder_model.xml
├── openvino_talker_model.xml            # speech generation
├── openvino_code_predictor_model.xml    # speech generation
├── openvino_code2wav_model.xml          # speech generation
├── config.json
├── generation_config.json
├── openvino_tokenizer.xml / openvino_detokenizer.xml
└── ...
```

## API Support

### Audio Input

Send audio in messages using `input_audio` content parts.

| API | Endpoint | Supported |
|-----|----------|-----------|
| Chat Completions | `/v3/chat/completions` | ✅ |
| Responses | `/v3/responses` | ✅ |

**Request format:**
```json
{
  "role": "user",
  "content": [
    {
      "type": "input_audio",
      "input_audio": {
        "data": "<base64-encoded-audio>",
        "format": "wav"
      }
    },
    {
      "type": "text",
      "text": "What is said in this recording?"
    }
  ]
}
```

**Input audio specs:**
- Formats: `wav`, `mp3`
- Channels: mono or stereo (auto-converted to mono)
- Sample rate: any (no resampling — the model handles it internally)
- Encoding: base64

### Audio Output

Request speech generation by including `"audio"` in `modalities`.

| Feature | Chat Completions | Responses API |
|---------|-----------------|---------------|
| Unary audio output | ✅ | ✅ |
| Streaming audio (`response.audio.delta`) | — | ✅ |

**Request:**
```json
{
  "model": "OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov",
  "modalities": ["text", "audio"],
  "audio": {
    "voice": "Ethan",
    "format": "pcm16"
  },
  "messages": [...]
}
```

**Parameters:**
- `modalities`: include `"audio"` to enable speech output (default: text only)
- `audio.voice`: speaker name (see [Available Voices](#available-voices))
- `audio.format`: `"pcm16"` (raw signed 16-bit LE @ 24kHz) or `"wav"` (RIFF float32 @ 24kHz)

**Output audio specs:**
- Sample rate: 24000 Hz (fixed)
- Channels: mono
- `pcm16`: raw signed 16-bit little-endian samples, no header
- `wav`: RIFF/WAV header + 32-bit float samples

### Chat Completions Response (unary)

```json
{
  "choices": [{
    "message": {
      "content": "Hello! How can I help you?",
      "audio": {
        "data": "<base64-encoded-audio>",
        "transcript": "Hello! How can I help you?"
      }
    }
  }]
}
```

### Responses API Streaming

> Current OpenVINO GenAI limitation is that audio streaming generation starts after text generation completes. The model does not interleave text and audio tokens.

> Chat Completions API does not support streaming audio output — use Responses API for that.

Audio is streamed via SSE after text generation completes:

```
event: response.output_text.delta   ← text tokens
event: response.output_text.done
event: response.audio.delta         ← audio chunks (base64 pcm16)
event: response.audio.delta
...
event: response.audio.done
```

**Python client example:**
```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

with client.responses.stream(
    model="OpenVINO/Qwen3-Omni-30B-A3B-Instruct-int4-ov",
    input=[{"role": "user", "content": [{"type": "input_text", "text": "Hello"}]}],
    max_output_tokens=256,
    extra_body={
        "modalities": ["text", "audio"],
        "audio": {"voice": "Ethan", "format": "pcm16"},
    },
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="")
        elif event.type == "response.audio.delta":
            audio_bytes = base64.b64decode(event.delta)
            # Play or save audio_bytes (pcm16 @ 24kHz mono)
```

More examples are available in the [Omni demo](../demos/omni/README.md).

## Available Voices

Voices are model specific. Check `talker_config.speaker_id` in the model's `config.json` for the supported voice names. When `voice` is omitted, the model's default speaker is used.

## Current Limitations

- **Speech generation starts after text generation** — not interleaved
- **Performance** — it is still under ongoing development and may be slower than expected

## Demo

See the [Omni demo](../demos/omni/README.md) for deployment commands and cURL and Python request examples.