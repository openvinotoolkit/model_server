# OpenAI API chat/completions endpoint {#ovms_docs_rest_api_chat}

**Note**: This endpoint works only with [LLM graphs](./llm/reference.md).

## API Reference
OpenVINO Model Server includes now the `chat/completions` endpoint using OpenAI API.
Please see the [OpenAI API Reference](https://platform.openai.com/docs/api-reference/chat) for more information on the API.
The endpoint is exposed via a path:

<b>http://server_name:port/v1/chat/completions</b>

### Example request

::::{tab-set}
:::{tab-item} Unary
:sync: unary

```
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3",
    "messages": [
      {
        "role": "system",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": "hello"
      }
    ],
    "stream": false
  }'
```
:::

:::{tab-item} Stream
:sync: stream

```
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3",
    "messages": [
      {
        "role": "system",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": "hello"
      }
    ],
    "stream": true
  }'
```
:::
::::

### Example response

::::{tab-set}
:::{tab-item} Unary
:sync: unary

```json
{
  "choices": [
    {
      "finish_reason": "stop",
      "index": 0,
      "logprobs": null,
      "message": {
        "content": "\n\nHow can I help you?",
        "role": "assistant"
      }
    }
  ],
  "created": 1716825108,
  "model": "llama3",
  "object": "chat.completion",
  "usage": {
        "completion_tokens": 38,
        "prompt_tokens": 22,
        "total_tokens": 60,
        "prompt_tokens_details": {
            "cached_tokens": 0
        }
  }
}
```
:::

:::{tab-item} Stream
:sync: stream

```
data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null},"finish_reason":null}],"created":1772634283,"model":"llama3","object":"chat.completion.chunk"}

data: {"choices":[{"index":0,"logprobs":null,"delta":{"reasoning_content":"Reasoning..."},"finish_reason":null}],"created":1772634283,"model":"llama3","object":"chat.completion.chunk"}

data: {"choices":[{"index":0,"logprobs":null,"delta":{"content":"Hello!"},"finish_reason":"stop"}],"created":1772634283,"model":"llama3","object":"chat.completion.chunk"}

data: [DONE]
```

**Note**: In Continuous Batching pipelines, the first chunk contains role and content=`null` indicating that the first token has been generated. It can be used to measure Time to First Token on the client side. Last chunk contains content with full message and `data: [DONE]` indicating end of generation.
:::
::::


In case of VLM models, the request can include the images in three different formats:
1) Base64 encoding:
```
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llava",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is on the picture?"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD ..."
                    }
                }
            ]
        }
    ],
    "temperature": 0.0,
    "max_completion_tokens": 128
}'
```

2) Image url:
```
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llava",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is on the picture?"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "http:// ... /images/zebra.jpeg"
                    }
                }
            ]
        }
    ],
    "temperature": 0.0,
    "max_completion_tokens": 128
}'
```
**Note**: using urls in request requires `--allowed_media_domains` parameter described [here](parameters.md)

3) Image from local filesystem:
```
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llava",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is on the picture?"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "/images/zebra.jpeg"
                    }
                }
            ]
        }
    ],
    "temperature": 0.0,
    "max_completion_tokens": 128
}'
```
**Note**: check `--allowed_local_media_path` parameter described [here](parameters.md)

Models with audio input capabilities, for example Qwen3-Omni or Gemma 4, can accept base64-encoded `wav` or `mp3` files as `input_audio` content parts. Other models reject this content type.

```json
{
  "type": "input_audio",
  "input_audio": {
    "data": "<base64-encoded-audio>",
    "format": "wav"
  }
}
```

Audio parts can be combined with text and image parts in the same message. Stereo audio is converted to mono, and audio for continuous-batching VLM models is resampled as required by the pipeline.

In case of VLM models that support video understanding (e.g. Qwen3-VL), a video can be sent as a `video_url` content part. The `url` field accepts either an **array of already-decoded image frames** or a single encoded H.264/AVC MP4 source. Each frame in an array uses the same formats as `image_url` (base64 data URI, HTTP(S) URL, or local filesystem path) and is sent in temporal order. An encoded MP4 source is an HTTP(S) URL or a local filesystem path; OVMS decodes it server-side with minimp4 and OpenH264.

```
curl http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-vl",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Describe this video."
                },
                {
                    "type": "video_url",
                    "video_url": {
                        "url": [
                            "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD ...",
                            "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD ...",
                            "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD ..."
                        ]
                    }
                }
            ]
        }
    ],
    "temperature": 0.0,
    "max_completion_tokens": 128
}'
```

To send an encoded MP4, set `video_url.url` to its source string:

```
curl http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
  "model": "qwen3-vl",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "text",
          "text": "Describe this video."
        },
        {
          "type": "video_url",
          "video_url": {
            "url": "https://media.example.com/video.mp4"
          }
        }
      ]
    }
  ],
  "temperature": 0.0,
  "max_completion_tokens": 128
}'
```

**Note**: A frame-array `video_url.url` contains at least one string and at most `video_max_frames` strings. An encoded source is an MP4 path or URL containing H.264/AVC video. Local paths require `--allowed_local_media_path`; URLs require a matching `--allowed_media_domains` entry. Encoded MP4 sources use the model's `video_fps` and `video_max_frames` calculator options. The default frame limit is 32; when FPS is unset, frames are retained up to that limit. If the requested FPS would produce more frames than `video_max_frames`, the request is rejected. Sampling uses MP4 timestamps, including for variable-frame-rate MP4s. All decoded frames of a single video must share the same height, width and channel count. Encoded-video pixels count toward the request-wide [`--max_video_decode_pixels`](parameters.md#input-media-decode-protection) budget; requests exceeding it are rejected rather than sampled down further. Frame-array pixels count toward `--max_image_decode_pixels`. The encoded file size is bounded by `--max_encoded_video_file_size_bytes` for both local files and downloaded sources. Multiple `video_url` parts, and mixing `image_url` and `video_url` in one message, are supported.

### Request

Below we listed request parameters specified in the body as defined in OpenAI API specification. 

Some parameters, especially related to sampling (like `temperature`, `top_p` etc.), have default values that are applied if they are not specified by the user. 

**Note that below defaults can be overridden by configuration specified in `generation_config.json` file in model directory.** It means that if model specifies some default configuration, it will be applied instead of defaults specified by OVMS and mentioned below.

#### Generic

`prompt_cache_options` and `execution_plan` require a GenAI build with cache-retention support. Requests using them are rejected when that support is unavailable.

| Param | OpenVINO Model Server | OpenAI /chat/completions API | vLLM Serving Sampling Params | Type | Description |
|-----|----------|----------|----------|---------|-----|
| model | ✅ | ✅ | ✅ | string (required) | Name of the model to use. From administrator point of view it is the name assigned to a MediaPipe graph configured to schedule generation using desired model.  |
| service_tier | ✅ | ✅ | ❌ | string (optional, default: `normal`) | `normal`, `default`, and `auto` are accepted. `fast` and `priority` are unavailable because request priority scheduling is not supported by this GenAI build. |
| prompt_cache_options | ✅ | ❌ | ❌ | object (optional) | Prefix-cache retention hint, for example `{"ttl":"30m","session":"agent-1","priority":5}`. `ttl` accepts non-negative durations in `ms`, `s`, `m`, or `h`, or zero; zero expires immediately and an omitted or null TTL does not expire. `session` is a string mapped to the GenAI scope (default empty, for anonymous retention). `priority` is a signed 64-bit integer (default 0); higher values retain cached blocks longer. Null fields use their defaults. Session names are not authenticated or tenant-isolated. Requires continuous-batching prefix caching (`enable_prefix_caching`). |
| execution_plan | ✅ | ❌ | ❌ | object (optional) | Cache lifecycle hint. Requires `plan_id` and exactly one `placement_hints` entry with an `action` of `pin`, `retain`, or `evict`, and integer `priority`. `pin` and `retain` require non-negative integer `ttl_ms`. Priority is multiplied by 10 for `pin` and `retain`; `evict` uses -1. `plan_id` is the GenAI scope. `retain` updates existing holds and `evict` releases them before generation. Other fields, including `object_class`, `share_scope`, `requirement`, and `idempotency_key`, are ignored; requests are not deduplicated. Conflicting `prompt_cache_options` are rejected. Requires continuous-batching prefix caching. Plan IDs are not authenticated or tenant-isolated. |
| stop | ✅ | ✅ | ✅ | string/array of strings (optional) | Up to 4 sequences where the API will stop generating further tokens. If `stream` is set to `false` matched stop string **is not** included in the output by default. If `stream` is set to `true` matched stop string **is** included in the output by default. It can be changed with `include_stop_str_in_output` parameter, but for `stream=true` setting `include_stop_str_in_output=false` is invalid. |
| stream | ✅ | ✅ | ✅ | bool (optional, default: `false`) | If set to true, partial message deltas will be sent to the client. The generation chunks will be sent as data-only [server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events#event_stream_format) as they become available, with the stream terminated by a `data: [DONE]` message. [Example Python code](clients_genai.md) |
| stream_options | ✅ | ✅ | ✅ | object (optional) | Options for streaming response. Only set this when you set stream: true |
| stream_options.include_usage | ✅ | ✅ | ✅ | bool (optional) | Streaming option. If set, an additional chunk will be streamed before the data: [DONE] message. The usage field in this chunk shows the token usage statistics for the entire request, and the choices field will always be an empty array. All other chunks will also include a usage field, but with a null value. **Supported only in Continuous Batching servables.** |
| messages | ✅ | ✅ | ✅ | array (required) | A list of messages comprising the conversation so far. Each object in the list should contain `role` and either `content` or `tool_call` when using tools. [Example Python code](clients_genai.md) |
| max_tokens | ✅ | ✅ | ✅ | integer | The maximum number of tokens that can be generated. If not set, the generation will stop once `EOS` token is generated. If max_tokens_limit is set in graph.pbtxt it will be default value of max_tokens. |
| ignore_eos | ✅ | ❌ | ✅ | bool (default: `false`) | Whether to ignore the `EOS` token and continue generating tokens after the `EOS` token is generated. |
| include_stop_str_in_output | ✅ | ❌ | ✅ | bool (default: `false` if `stream=false`, `true` if `stream=true`) | Whether to include matched stop string in output. Setting it to false when `stream=true` is invalid configuration and will result in error. |
| logprobs | ⚠️ | ✅ | ✅ | bool (default: `false`) | Include the log probabilities on the logprob of the returned output token. **_ in stream mode logprobs are not returned. Only info about selected tokens is returned _** |
| tools | ✅ | ✅ | ✅ | array | A list of tools the model may call. Currently, only functions are supported as a tool. Use this to provide a list of functions the model may generate JSON inputs for. See [OpenAI API reference](https://platform.openai.com/docs/api-reference/chat/create#chat-create-tools) for more details. |
| tool_choice | ✅ | ✅ | ✅ | string or object | Controls which (if any) tool is called by the model. `none` means the model will not call any tool and instead generates a message. `auto` means the model can pick between generating a message or calling one or more tools. `required` means that model should call at least one tool. Specifying a particular tool via `{"type": "function", "function": {"name": "my_function"}}` forces the model to call that tool. `required` and a specific tool are enforced with [tool-guided generation](./llm/reference.md#tool-guided-generation): the request is rejected if the configured tool parser does not support it, if the tool grammar cannot be built, or if `response_format` is also set. See [OpenAI API reference](https://platform.openai.com/docs/api-reference/chat/create#chat-create-tool_choice) for more details. |
| response_format | ✅ | ✅ | ✅ | object | An object specifying the format that the model must output. Setting to `{ "type": "json_schema", "json_schema": {...} }` enables Structured Outputs which ensures the model will match your supplied JSON schema according to [OpenAI reference](https://platform.openai.com/docs/api-reference/chat/create#chat-create-response_format). Learn more in the [Structured Outputs demo](../demos/continuous_batching/structured_output/README.md). Additionally, `response_format` can accept [XGrammar structural tags format](https://github.com/mlc-ai/xgrammar/blob/v0.1.26/docs/tutorials/structural_tag.md#format-types) (not part of OpenAI API). For example: `{ "type": "const_string", "value": "Hello World!" }`. **Note** that if model server fails to process the format, the request will still be processed, but the format will not be imposed. `response_format` cannot be combined with [tool-guided generation](./llm/reference.md#tool-guided-generation); such requests are rejected. |
| chat_template_kwargs | ✅ | ❌ | ✅ |  object | Enables passing additional parameters to chat template engine. Example `{"enable_thinking": false}`. Note that values like `messages`, `eos_token`, `bos_token` etc. are provided natively to the template engine, so including them in `chat_template_kwargs` will cause error. Also accepts `add_generation_prompt` (bool, default: `true`) — whether to append the chat template's generation prompt (the marker that signals the model to start a new assistant turn). Set to `false` to render the conversation without a trailing generation prompt, e.g. `{"add_generation_prompt": false}` — useful for assistant prefill where the final `assistant` message should be continued rather than treated as a completed turn. Applies to both the Python-Jinja and MINJA chat template paths. |
| reasoning_effort | ✅ | ✅ | ✅ | string (optional) | Constrains effort on reasoning for reasoning models. One of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Injects `reasoning_effort` (the literal value) and `enable_thinking` (`false` only for `none`, `true` otherwise) into `chat_template_kwargs`. Also injects `reasoning_strength`, mapped onto `low`/`medium`/`high`/`xhigh` for templates (e.g. Muse/Onyx) that only understand that reduced set (`none`/`minimal` → `low`, `max` → `xhigh`). None of these are injected if the request already sets the corresponding key explicitly in `chat_template_kwargs` — explicit `chat_template_kwargs` keys always take precedence. See [OpenAI API reference](https://platform.openai.com/docs/api-reference/chat/create#chat-create-reasoning_effort) for more details. |
| skip_special_tokens | ✅ | ❌ | ✅ | bool (default: `true`) | Whether to remove special tokens (e.g. `<\|endoftext\|>`, `<\|im_end\|>`) from the generated output. Set to `false` to include them, which is useful when the model uses special tokens to encode structured information (e.g. bounding boxes, reasoning markers). When `false`, any tool or reasoning parser configured on the endpoint is silently disabled for the request, so the raw token stream is returned. This option works with most detokenizers exported with OpenVINO Tokenizers 2024.5 or later, unless they are based on custom ops. |


#### Beam search sampling specific
| Param | OpenVINO Model Server | OpenAI /chat/completions API | vLLM Serving Sampling Params | Type | Description |
|-------|----------|----------|----------|---------|-----|
| n | ✅ | ✅ | ✅ | integer (default: `1`) | Number of output sequences to return for the given prompt. This value must be between `1 <= N <= BEST_OF`. |
| best_of | ✅ | ❌ | ✅ | integer (default: `1`) | Number of output sequences that are generated from the prompt. From these _best_of_ sequences, the top _n_ sequences are returned. _best_of_ must be greater than or equal to _n_. This is treated as the beam width for beam search sampling.  |
| length_penalty | ✅ | ❌ | ✅ | float (default: `1.0`) | Exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log likelihood of the sequence (i.e. negative), `length_penalty` > 0.0 promotes longer sequences, while `length_penalty` < 0.0 encourages shorter sequences. |

#### Multinomial sampling specific
| Param | OpenVINO Model Server | OpenAI /chat/completions API | vLLM Serving Sampling Params | Type | Description |
|-------|----------|----------|----------|---------|-----|
| temperature | ✅ | ✅ | ✅ | float (default: `1.0`) | The value is used to modulate token probabilities for multinomial sampling. It enables multinomial sampling when set to `> 0.0`. |
| top_p | ✅ | ✅ | ✅ | float (default: `1.0`) | Controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. Set to 1 to consider all tokens. |
| min_p | ✅ | ❌ | ✅ | float (default: `0.0`) | Minimum probability threshold relative to the most likely token. Tokens with probability below `min_p` × the top token probability are filtered out. `0.0` (default) disables the filter. Typical values: `0.05`–`0.1`. Must be in `[0.0, 1.0)`. |
| top_k | ✅ | ❌ | ✅ | int (default: `40`) | Controls the number of top tokens to consider. When multinomial sampling is active, defaults to `40` if not set. Set to `-1` to consider all tokens. |
| repetition_penalty | ✅ | ❌ | ✅ | float (default: `1.0`) | Penalizes new tokens based on whether they appear in the prompt and the generated text so far. Values > `1.0` encourage the model to use new tokens, while values < `1.0` encourage the model to repeat tokens. `1.0` means no penalty. |
| frequency_penalty | ✅ | ✅ | ✅ | float (default: `0.0`) | Number between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far, decreasing the model's likelihood to repeat the same line verbatim. |
| presence_penalty | ✅ | ✅ | ✅ | float (default: `0.0`) | Number between -2.0 and 2.0. Positive values penalize new tokens based on whether they appear in the text so far, increasing the model's likelihood to talk about new topics. |
| seed | ✅ | ✅ | ✅ | integer (default: random) | Random seed for generation in range `[0, 4294967295]`. Omit to use a random seed (non-deterministic). Set explicitly to get reproducible output. Note: `rng_seed` set in `generation_config.json` is not honoured for multinomial sampling — only a per-request seed is applied. |

#### Speculative decoding specific

Note that below parameters are valid only for speculative pipeline. See [speculative decoding demo](../demos/continuous_batching/speculative_decoding/README.md) for details on how to prepare and serve such pipeline. 

| Param | OpenVINO Model Server | OpenAI /completions API | vLLM Serving Sampling Params | Type | Description |
|-------|----------|----------|----------|---------|-----|
| num_assistant_tokens | ✅ | ❌ | ⚠️ | int | This value defines how many tokens should a draft model generate before main model validates them. Equivalent of `num_speculative_tokens` in vLLM. Cannot be used with `assistant_confidence_threshold`. |
| assistant_confidence_threshold | ✅ | ❌ | ❌ | float | This parameter determines confidence level for continuing generation. If draft model generates token with confidence below that threshold, it stops generation for the current cycle and main model starts validation. Cannot be used with `num_assistant_tokens`. |

If neither parameter is specified in the request, the server resolves the value using the following priority order:
1. **Request body** – `num_assistant_tokens` or `assistant_confidence_threshold` sent by the client.
2. **`generation_config.json`** in the main model's directory – add `"num_assistant_tokens": N` (or `"assistant_confidence_threshold": F`) to set a deployment-level default that applies to all requests that do not specify it. This is the recommended way to persist a tuned value without requiring every client to send it.
3. **Built-in fallback** – `num_assistant_tokens = 5` if neither of the above is present.

> **Note:** `generation_config.json` is shipped alongside model weights from Hugging Face, but it is fully operator-editable. Changes take effect on the next server start.

#### Prompt lookup decoding specific

Note that below parameters are valid only for prompt lookup pipeline. Add `"prompt_lookup": true` to `plugin_config` in your graph config node options to serve it.

| Param | OpenVINO Model Server | OpenAI /chat/completions API | vLLM Serving Sampling Params | Type | Description |
|-------|----------|----------|----------|---------|-----|
| num_assistant_tokens | ✅ | ❌ | ❌ | int | Number of candidate tokens proposed after ngram match is found |
| max_ngram_size | ✅ | ❌ | ❌ | int | The maximum ngram to use when looking for matches in the prompt |

If any of those parameters is not specified and request is made to Prompt Lookup Decoding pipeline, then defaults are set as follows for missing parameters:
  - `num_assistant_tokens = 5`
  - `max_ngram_size = 3`

**Note**: vLLM does not support those parameters as sampling parameters, but enables prompt lookup decoding, by setting them in [LLM config](https://docs.vllm.ai/en/stable/features/spec_decode.html#speculating-by-matching-n-grams-in-the-prompt)

#### Unsupported params from OpenAI service:
- logit_bias
- top_logprobs
- user
- function_call
- functions

#### Unsupported params from vLLM:
- use_beam_search (**In OpenVINO Model Server just simply increase _best_of_ param to enable beam search**)
- early_stopping
- stop_token_ids
- min_tokens
- prompt_logprobs
- detokenize
- spaces_between_special_tokens
- logits_processors
- truncate_prompt_tokens

## Response

| Param | OpenVINO Model Server | OpenAI /chat/completions API | Type | Description |
|-----|----------|----------|---------|-----|
| choices | ✅ | ✅ | array | A list of chat completion choices. Can be more than one if `n` is greater than 1 (beam search or multinomial samplings). |
| choices.index | ✅ | ✅ | integer | The index of the choice in the list of choices. |
| choices.message | ✅ | ✅ | object | A chat completion message generated by the model. **When streaming, the field name is `delta` instead of `message`.** |
| choices.message.role | ⚠️ | ✅ | string | The role of the author of this message. **_Currently hardcoded as `assistant`_** |
| choices.message.content | ✅ | ✅ | string or null | The contents of the message |
| choices.message.reasoning_content | ✅ | ❌ | string | If model supports reasoning and is deployed with appropriate response parser, the reasoning part of the output is stored in the field. |
| choices.message.tool_calls | ✅ | ✅ | array | The tool calls generated by the model, such as function calls. |
| choices.finish_reason | ✅ | ✅ | string or null | The reason the model stopped generating tokens. This will be `stop` if the model hit a natural stop point or a provided stop sequence, `length` if the maximum number of tokens specified in the request was reached, `tool_calls` if stopped due to a tool call, or `null` when generation continues (streaming). |
| choices.logprobs | ⚠️ | ✅ | object or null | Log probability information for the choice. **_In current version, only one logprob per token can be returned._** |
| created | ✅ | ✅ | string | The Unix timestamp (in seconds) of when the chat completion was created.  |
| model | ✅ | ✅ | string | The model used for the chat completion. |
| object | ✅ | ✅ | string | `chat.completion` for unary requests and `chat.completion.chunk` for streaming responses |
| usage | ✅ | ✅ | object | Usage statistics for the completion request. Consists of three integer fields: `completion_tokens`, `prompt_tokens` and `total_tokens` that inform how many tokens have been generated in a completion, number of tokens in a prompt and the sum of both. Also includes `prompt_tokens_details.cached_tokens` - the number of prompt tokens reused from the prefix cache (a subset of `prompt_tokens`, always 0 when `enable_prefix_caching` is off). Does not work for streaming on stateful endpoints. |

#### Unsupported params from OpenAI service:

- id
- system_fingerprint
- choices.message.function_call
- choices.logprobs.content

> **NOTE**:
OpenAI python client supports a limited list of parameters. Those native to OpenVINO Model Server, can be passed inside a generic container parameter `extra_body`. Below is an example how to encapsulated `top_k` value.
```{code} python
response = client.completions.create(
    model=model,
    messages=[{"role": "user", "content": "hello"}],
    max_tokens=100,
    extra_body={"top_k" : 1},
    stream=False
)
```

## References

[LLM quick start guide](./llm/quickstart.md)

[End to end demo with LLM model serving over OpenAI API](../demos/continuous_batching/README.md)

[Code snippets](./clients_genai.md)

[LLM calculator](./llm/reference.md#llm-calculator)

