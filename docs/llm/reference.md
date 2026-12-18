# Efficient LLM Serving {#ovms_docs_llm_reference}

## Overview

With rapid development of generative AI, new techniques and algorithms for performance optimization and better resource utilization are introduced to make best use of the hardware and provide best generation performance. OpenVINO implements those state of the art methods in its [GenAI Library](https://github.com/openvinotoolkit/openvino.genai) like:
  - Continuous Batching
  - Paged Attention
  - Dynamic Split Fuse
  - *and more...*

It is now integrated into OpenVINO Model Server providing efficient way to run generative workloads.

Check out the [quickstart guide](quickstart.md) for a simple example that shows how to use this feature.

## Servable Types

OpenVINO Model Server facilitates multiple servable types for text generation. They reflect input type and underlying GenAI pipeline.
The servable types are:
- Language Model Continuous Batching,
- Language Model Stateful,
- Visual Language Model Continuous Batching,
- Visual Language Model Stateful,
- Omni Model Stateful

The first part identifies the input and output modalities. A Language Model accepts text, a Visual Language Model accepts multimodal input and produces text, and an Omni model accepts multimodal input and can produce text or speech.
The second part identifies the GenAI engine. Continuous batching is generally selected for CPU and GPU deployments, while NPU uses a stateful servable.

Omni models auto-detect the stateful `OMNI` pipeline; they can also be explicitly loaded as `VLM_CB` for continuous batching with multimodal input, but without speech output.

User does not have to explicitly select servable type. It is inferred based on model directory contents and selected target device.
Model directory contents determine if model can work only with text or visual input as well. As for target device, setting it to `NPU` will always pick Stateful servable, while any other device will result in deploying Continuous Batching servable.

`LM` and `LM_CB` supply token IDs (`input_ids`) and cannot load decomposed exports containing `openvino_text_embeddings_model.xml`, which GenAI handles as embedding-input models (`inputs_embeds`). Such configurations are rejected during model loading. For multimodal exports, use `AUTO`, `VLM`, or `VLM_CB`, even for text-only chat requests. To use `LM` or `LM_CB`, provide a text-only export accepting `input_ids`.

Stateful servables ignore most of the configuration used by Continuous Batching. Some servable types have additional limitations mentioned in the limitations section at the end of this document.

Despite all the differences, all servable types share the same LLM calculator which imposes certain flow in every GenAI-based endpoint.

## LLM Calculator
As you can see in the quickstart, big part of the configuration resides in `graph.pbtxt` file. That's because model server text generation servables are deployed as MediaPipe graphs with dedicated LLM calculator that works with latest [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai/tree/master/src/cpp/include/openvino/genai) library. The calculator is designed to run in cycles and return the chunks of responses to the client.

On the input it expects a HttpPayload struct passed by the Model Server frontend:
```cpp
struct HttpPayload {
    std::string uri;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;                                 // always
    std::shared_ptr<rapidjson::Document> parsedJson;  // pre-parsed body             = null
    std::shared_ptr<ClientConnection> client;
};
```
The input json content should be compatible with the [chat completions](../model_server_rest_api_chat.md), [completions](../model_server_rest_api_completions.md) or [responses](../model_server_rest_api_responses.md) API.

The input also includes a side packet with a reference to `LLM_NODE_RESOURCES` which is a shared object representing an LLM engine. It loads the model, runs the generation cycles and reports the generated results to the LLM calculator via a generation handler.

**Every node based on LLM Calculator MUST have exactly that specification of this side packet:**

`input_side_packet: "LLM_NODE_RESOURCES:llm"`

**If it's modified, model server will fail to provide graph with the model**

On the output the calculator creates an std::string with the json content, which is returned to the client as one response or in chunks with streaming.

Let's have a look at the simplest graph:
```protobuf
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"

node: {
  name: "LLMExecutor"
  calculator: "HttpLLMCalculator"
  input_stream: "LOOPBACK:loopback"
  input_stream: "HTTP_REQUEST_PAYLOAD:input"
  input_side_packet: "LLM_NODE_RESOURCES:llm"
  output_stream: "LOOPBACK:loopback"
  output_stream: "HTTP_RESPONSE_PAYLOAD:output"
  input_stream_info: {
    tag_index: 'LOOPBACK:0',
    back_edge: true
  }
  node_options: {
      [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
          models_path: "./"
      }
  }
  input_stream_handler {
    input_stream_handler: "SyncSetInputStreamHandler",
    options {
      [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
        sync_set {
          tag_index: "LOOPBACK:0"
        }
      }
    }
  }
}
```

Above node configuration should be used as a template since user is not expected to change most of it's content. Actually only `node_options` requires user attention as it specifies LLM engine parameters. The rest of the configuration can remain unchanged.

The calculator supports the following `node_options` for tuning the pipeline configuration:
-    `required string models_path` - location of the model directory (can be relative);
-    `optional uint64 max_num_batched_tokens` - max number of tokens processed in a single iteration [default = 256];
-    `optional uint64 cache_size` - memory size in GB for storing KV cache. If not set or set to 0, cache is allocated dynamically [default = 0];
-    `optional uint64 max_num_seqs` - max number of sequences actively processed by the engine [default = 256];
-    `optional bool dynamic_split_fuse` - use Dynamic Split Fuse token scheduling [default = true];
-    `optional string device` - device to load models to. Supported values: "CPU", "GPU" [default = "CPU"]
-    `optional string plugin_config` - [OpenVINO device plugin configuration](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes.html) and additional pipeline options. Should be provided in the same format for regular [models configuration](../parameters.md#model-configuration-options) [default = "{}"]
-    `optional uint32 best_of_limit` - max value of best_of parameter accepted by endpoint [default = 20];
-    `optional uint32 max_tokens_limit` - max value of max_tokens parameter accepted by endpoint;
-    `optional bool enable_prefix_caching` - enable caching of KV-blocks [default = false];
-    `optional PrioritySchedulingConfig priority_scheduling_config` - enable request-aware continuous-batching priority scheduling. Contains `preemption_mode` (`KEEP` or `KEEP_IF_POSSIBLE`, default `KEEP`), `preemption_threshold` (minimum priority difference for preemption, default `1`), and optional `max_lower_priority_tokens_per_step`.
-    `optional LinearAttentionCheckpointMode linear_attention_checkpoint_mode` - hybrid linear-attention prefix-cache checkpoint placement. `INTERVAL` (default) saves state every `cache_interval_multiplier` interval; `MESSAGE_BOUNDARY` saves it where multi-turn prompts are likely to resume and requires `enable_prefix_caching`.
-    `optional CacheEvictionConfig cache_eviction_config` - KV cache eviction configuration. Disabled if not specified.
-    `optional string reasoning_parser` - name of the parser to use for reasoning content extraction from model output before creating a response;
-    `optional string tool_parser` - name of the parser to use for tool calls extraction from model output before creating a response;
-    `optional ChatTemplateEngine chat_template_engine` - template renderer: `JINJA` or `MINJA`. Defaults to Jinja when Python is available, otherwise Minja. An explicitly selected engine must have a usable chat template; Jinja also requires Python;
-    `optional bool enable_tool_guided_generation` - enable enforcing tool schema during generation. Requires setting response parser. [default = false];
-    `optional SparseAttentionConfig sparse_attention_config` - Sparse attention configuration. Disabled if not specified.
-    `optional CacheOffloadConfig cache_offload_config` - KV cache offload configuration, see [KV cache offload](#kv-cache-offload). Disabled if not specified.
-    `optional VisionInputOptions input_vision` - visual input settings:
      - `optional float video_fps` - requested sampling rate for an encoded video source supplied as a `video_url` string. Must be finite and greater than zero when set. When unset, frames are retained up to `video_max_frames`. Sampling uses MP4 timestamps.
      - `optional uint32 video_max_frames` - maximum number of frames retained from one encoded video source or supplied in a frame array. Must be greater than zero [default = 32]. If the requested FPS would produce more frames than this limit, or a frame array exceeds it, the request is rejected. Encoded-video pixels must also fit the request-wide [`--max_video_decode_pixels`](../parameters.md#input-media-decode-protection) budget; exceeding it rejects the request rather than reducing the selected frame count.

### Caching settings
The value of `cache_size` might have performance and stability implications. It is used for storing LLM model KV cache data. Adjust it based on your environment capabilities, model size and expected level of concurrency.
You can track the actual usage of the cache in the server logs. You can observe in the logs output like below:
```
[2024-07-30 14:28:02.536][624][llm_executor][info][llm_executor.hpp:65] All requests: 50; Scheduled requests: 25; Cache usage 23.9%;
```
The logs represent the cache usage for the current generation cycles. By default, the allocation is increased dynamically, which mean more space is added when the context for all batched requests require more space.
When set as static, it is recommended to set a value which doesn't lead to 100% usage. When the cache is consumed, some of the running requests might be preempted to free cache for other requests to finish their generations (preemption will likely have negative impact on performance since preempted request cache will need to be recomputed when it gets processed again). When preemption is not possible i.e. `cache size` is very small and there is a single, long running request that consumes it all, then the request gets terminated when no more cache can be assigned to it, even before reaching stopping criteria.
The dynamic allocation reserves as much as required to prevent preemption. In such way it should be most efficient to get optimal performance. In some cases it could lead however to consuming all available RAM.  

`enable_prefix_caching` can improve generation performance when the initial prompt content is repeated. That is the case with chat applications which resend the history of the conversations. Thanks to prefix caching, there is no need to reevaluate the same sequence of tokens. Thanks to that, first token will be generated much quicker and the overall
utilization of resource will be lower. Old cache will be cleared automatically when entire free cache is consumed, so it is recommended to increase `cache_size` to get better performance advantage and store longer history of previous requests.
The number of prompt tokens reused from the cache is reported per request in `usage.prompt_tokens_details.cached_tokens` (chat/completions) and `usage.input_tokens_details.cached_tokens` (responses). Cache reuse works mostly at KV block granularity, so the reported value may be lower than the actual matching prefix.

Another cache related option is `cache_eviction_config` which can help with latency of the long generation, but at the cost of accuracy. It's type is defined as follows:
```
    message KVCrushConfig {
      enum AnchorPointMode {
        RANDOM = 0;
        ZEROS = 1;
        ONES = 2;
        MEAN = 3;
        ALTERNATING = 4;
      }
      optional uint64 budget = 2 [default = 0];
      optional AnchorPointMode anchor_point_mode = 3 [default = RANDOM];
      optional uint64 rng_seed = 4 [default = 0];
    }

    message CacheEvictionConfig {
      enum AggregationMode {
      SUM = 0; // In this mode the importance scores of each token will be summed after each step of generation
      NORM_SUM = 1; // Same as SUM, but the importance scores are additionally divided by the lifetime (in tokens generated) of a given token in cache
      }

      optional AggregationMode aggregation_mode = 1 [default = NORM_SUM];
      required uint64 start_size = 2;
      required uint64 recent_size = 3;
      required uint64 max_cache_size = 4;
      optional bool apply_rotation = 5 [default = false];
      optional uint64 snapkv_window_size = 6 [default = 8]
      optional KVCrushConfig kv_crush_config = 7;
    }
```
Learn more about the algorithm and above parameters from [GenAI docs](https://github.com/openvinotoolkit/openvino.genai/blob/master/site/docs/concepts/optimization-techniques/kvcache-eviction-algorithm.md). 
Example of a graph with cache eviction configured:

```protobuf
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"

node: {
  name: "LLMExecutor"
  calculator: "HttpLLMCalculator"
  input_stream: "LOOPBACK:loopback"
  input_stream: "HTTP_REQUEST_PAYLOAD:input"
  input_side_packet: "LLM_NODE_RESOURCES:llm"
  output_stream: "LOOPBACK:loopback"
  output_stream: "HTTP_RESPONSE_PAYLOAD:output"
  input_stream_info: {
    tag_index: 'LOOPBACK:0',
    back_edge: true
  }
  node_options: {
      [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
          models_path: "./",
          cache_eviction_config: {
            start_size: 32,
            recent_size: 128,
            max_cache_size: 672,
            kv_crush_config: {
              anchor_point_mode: RANDOM
              budget: 8
              rng_seed: 42
            }
          }
      }
  }
  input_stream_handler {
    input_stream_handler: "SyncSetInputStreamHandler",
    options {
      [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
        sync_set {
          tag_index: "LOOPBACK:0"
        }
      }
    }
  }
}
```

#### KV cache offload
`cache_offload_config` stores KV cache blocks from prefix caching outside of device memory, so they can be reused after they are evicted from `cache_size`, and, with an SSD tier, after a restart of the model server. It is supported only by the `LM_CB` and `VLM_CB` pipeline types; other pipeline types ignore it with a warning. Its type is defined as follows:
```
    message CacheOffloadConfig {
      enum WritePolicy {
        ON_EVICT = 0;
        WRITE_THROUGH = 1;
      }
      optional double ssd_cache_capacity_gb = 1 [default = 0];
      optional double dram_cache_capacity_gb = 2 [default = 0];
      optional string kv_cache_dir = 3;
      optional bool reuse_ssd_cache = 4 [default = true];
      reserved 5;
      optional WritePolicy write_policy = 6 [default = ON_EVICT];
      optional string plugin_config = 7;
    }
```
- `ssd_cache_capacity_gb` - capacity of the SSD tier in GB, fractions are allowed. Requires `kv_cache_dir`.
- `dram_cache_capacity_gb` - capacity of the DRAM tier in GB. Used only by a cache store plugin that provides a DRAM tier; otherwise not supported on its own and ignored when the SSD tier is set.
- `kv_cache_dir` - directory of the SSD tier. Relative paths are resolved against the graph directory. The directory is created if it does not exist. Must be empty when `ssd_cache_capacity_gb` is 0.
- `reuse_ssd_cache` - reuse blocks stored in `kv_cache_dir` by a previous run.
- `write_policy` - `ON_EVICT` stores only blocks about to be evicted from device memory; `WRITE_THROUGH` stores every completed block, so more of them can be reused after a restart.
- `plugin_config` - **experimental**, see [KV cache store plugin](#kv-cache-store-plugin).

KV cache offload requires `enable_prefix_caching: true` and cannot be combined with `cache_eviction_config` or `sparse_attention_config`. It is not applied to the draft model in speculative decoding. A `kv_cache_dir` is locked by the servable that uses it: two servables, or two model server instances, with the same model, device and `kv_cache_dir` cannot be loaded at the same time.

Example:
```
  node_options: {
      [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
          models_path: "./",
          enable_prefix_caching: true,
          cache_offload_config: {
            ssd_cache_capacity_gb: 20,
            kv_cache_dir: "kv_cache",
            write_policy: WRITE_THROUGH
          }
      }
  }
```

##### KV cache store plugin
> **Experimental:** the location of the cache store plugin configuration is not final. It may move from the graph to a server-wide setting in a future release.

`plugin_config` replaces the built-in SSD store with a third-party store plugin that implements the OpenVINO GenAI KV cache store C ABI. It is a JSON object with the keys:
- `library_path` - required; path to the plugin shared library (`.so` on Linux, `.dll` on Windows). Relative paths are resolved against the graph directory. Loading the library runs its native code inside the model server, so use only trusted plugins and protect the graph files.
- `provider_name` - provider to select from the plugin. Default: the first provider of the plugin.
- `debug_log_path` - directory for the debug logs of the plugin. Relative paths are resolved against the graph directory.
- `timeout_ms` - longest wait for one batch of the plugin in milliseconds; a batch that is not finished in time counts as a cache miss. Default: 10000.
- `properties` - object with string values passed to the plugin without interpretation.

Unknown keys are rejected. If the plugin cannot be loaded, the servable fails to load; there is no fallback to the built-in store. GenAI loads the plugin once per servable, so each servable has its own store and capacity budget.

On Windows, write paths with forward slashes (`C:/plugins/kv_store.dll`), or escape each backslash for both JSON and the graph string.

Example:
```
          cache_offload_config: {
            ssd_cache_capacity_gb: 20,
            kv_cache_dir: "kv_cache",
            plugin_config: '{"library_path": "C:/plugins/kv_store.dll", "timeout_ms": 5000, "properties": {"key": "value"}}'
          }
```

### Scheduling settings
In different use cases and load specification, requests and tokens scheduling might play a role when it comes to performance.

- `dynamic_split_fuse` [algorithm](https://github.com/microsoft/DeepSpeed/tree/master/blogs/deepspeed-fastgen#b-dynamic-splitfuse-) is enabled by default to boost the throughput by splitting the tokens to even chunks. In some conditions like with very low concurrency or with very short prompts, it might be beneficial to disable this algorithm. 

- Since `max_num_batched_tokens` defines how many tokens can a pipeline process in one step, when `dynamic_split_fuse` is disabled, `max_num_batched_tokens` should be set to match the model max context length since the prompt is not split and must get processed fully in one step.

- Setting `max_num_seqs` might also be useful in providing certain level of generation speed of requests already in the pipeline. This value should not be higher than `max_num_batched_tokens`.

- Scheduler configuration also accept sparse attention config with following options in `graph.pbtxt`:
    ```
    enum SparseAttentionMode {
      TRISHAPE = 0;
      XATTENTION = 1;
    }
    optional SparseAttentionMode mode = 1 [default = TRISHAPE];
    optional uint64 num_last_dense_tokens_in_prefill = 2;
    optional uint64 num_retained_start_tokens_in_cache = 3;
    optional uint64 num_retained_recent_tokens_in_cache = 4;
    optional float xattention_threshold = 5;
    optional uint64 xattention_block_size = 6;
    optional uint64 xattention_stride = 7;
    ```
    Description of parameters in that config can be found in GenAI docs about [SparseAttentionConfig](https://openvinotoolkit.github.io/openvino.genai/docs/concepts/optimization-techniques/sparse-attention-prefill).

    Example of graph with sparse attention configured:

    ```protobuf
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"

    node: {
      name: "LLMExecutor"
      calculator: "HttpLLMCalculator"
      input_stream: "LOOPBACK:loopback"
      input_stream: "HTTP_REQUEST_PAYLOAD:input"
      input_side_packet: "LLM_NODE_RESOURCES:llm"
      output_stream: "LOOPBACK:loopback"
      output_stream: "HTTP_RESPONSE_PAYLOAD:output"
      input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
      }
      node_options: {
          [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
              models_path: "./",
              sparse_attention_config: {
                mode: TRISHAPE
                num_last_dense_tokens_in_prefill: 100
                num_retained_start_tokens_in_cache: 128
                num_retained_recent_tokens_in_cache: 1920
                xattention_threshold: 0.8
                xattention_block_size: 64
                xattention_stride: 8
              }
          }
      }
      input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
          [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
              tag_index: "LOOPBACK:0"
            }
          }
        }
      }
    }
    ```

**Note that the following options are ignored in Stateful servables (so in deployments on NPU): cache_size, dynamic_split_fuse, max_num_batched_tokens, max_num_seq, enable_prefix_caching, priority_scheduling_config, cache_eviction_config, sparse_attention_config, cache_offload_config**

### Output parsing settings

When using models with more complex templates and support for `tools` or `reasoning`, you may pass `tool_parser` or `reasoning_parser` option that defines which parser should be used for processing model output and creating final response. Currently, model server supports following parsers: 

__Tool parsers:__
- `hermes3` (also works for Qwen3 models)
- `llama3`
- `phi4`
- `mistral`
- `devstral`
- `gptoss`
- `qwen3coder`
- `lfm2`
- `gemma4`
- `onyx`
- `minicpm5`

__Reasoning parsers:__
- `qwen3`
- `gptoss`
- `lfm2`
- `gemma4`
- `onyx`
- `minicpm5`

#### Automatic parser detection

For most models with recognized chat templates, the server automatically detects the appropriate `tool_parser` and `reasoning_parser` at startup. This means you can deploy a model without explicitly specifying parsers — the server will analyze the chat template and select the correct one.

If the auto-detected parser is not what you want, you can always override it by explicitly passing `--tool_parser` or `--reasoning_parser`.

To explicitly disable parser auto-detection and run without any parser, set the value to `none`:
```text
ovms --rest_port 8000 --model_path /model --model_name my-model --task text_generation --tool_parser none --reasoning_parser none
```

Note that using `tools` might require a chat template other than the original. 
We recommend using templates from the [vLLM repository](https://github.com/vllm-project/vllm/tree/main/examples) for `hermes3`, `llama3`, `phi4`, `mistral`, `devstral`, `gptoss`, and `qwen3coder` models (if available). Save the selected template as `chat_template.jinja` in the model directory and it will take precedence over GenAI's resolved template. If no chat template is available, provide one or use `/completions`, which does not require a chat template.

#### Tool-guided generation

When a compatible `tool_parser` is configured, tool-guided generation constrains
output using the schemas in the request's `tools`. For `tool_choice: "auto"`,
guidance is enabled by `enable_tool_guided_generation` (default `false`).
`tool_choice: "required"` and named function choices activate guidance regardless
of that setting.

Tool guidance is available for the `hermes3`, `llama3`, `phi4`, `devstral`,
`mistral`, `qwen3coder`, and `gptoss` tool parsers.

> NOTE: Enabling tool guided generation with `gptoss` parser has significant impact on performance.
> Harmony format, native to GPT OSS, is guided by complex grammar which compilation time is longer than others.

##### Tool choice and schemas

`tool_choice: "required"` requires at least one call. A named function choice
requires exactly one call to that function, and its name must match a function in
`tools`. Required and named choices are rejected when `tools` is missing, null,
empty, or contains no usable functions. They also require a parser with a
tool-guidance builder; otherwise the request is rejected. Function names `auto`,
`none`, and `required` can still be selected through the named-function object
form of `tool_choice`. An explicit `tool_choice: "none"` disables tool guidance.

If a function's `parameters` are omitted, it is treated as parameterless and
accepts an empty argument object. Explicit parameter schemas are left unchanged.
If `enable_tool_guided_generation` is set but no tool schema can be loaded, the
request is still processed without guidance.

##### `response_format` compatibility

Requests that activate tool guidance cannot also use `response_format`; such
combinations are rejected. For automatic tool guidance, grammar construction or
validation failures retain the fallback to unconstrained generation. If a
`required` or named choice cannot be enforced, the request is rejected instead.

#### Reasoning with `response_format`

With the `qwen3` reasoning parser, thinking and `response_format` can be used in
one request without enabling tool guidance. The model can produce free-form
thinking followed by a final answer constrained by the requested format;
reasoning is returned separately from final content. A thinking opener already
present in the chat template's generation prompt is not generated a second time.
Existing `chat_template_kwargs`, including `enable_thinking: false`, remain
effective. Channel-based reasoning formats such as Harmony are not covered by
this response-format envelope. A request that reaches its token limit during
thinking or the final answer can still return incomplete output.

### OpenVINO runtime settings

`plugin_config` accepts a json dictionary of tuning parameters for the OpenVINO plugin. It can tune the behavior of the inference runtime. For example you can include there kv cache compression or the group size `{"KV_CACHE_PRECISION": "u8", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "32"}`. It also holds additional options that are described below.

The LLM calculator config can also restrict the range of sampling parameters in the client requests. If needed change the default values for `best_of_limit` or set `max_tokens_limit`. It is meant to avoid the result of memory overconsumption by invalid requests.

### Additional settings in plugin_config

As mentioned above, in LLM pipelines, `plugin_config` map holds not only OpenVINO device plugin options, but also additional pipeline configuration. Those additional options are:

- `prompt_lookup` - if set to `true`, pipeline will use [prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding) technique for sampling new tokens. Example: `plugin_config: '{"prompt_lookup": true}'`. With prompt lookup enabled it is recommended to disable `dynamic_split_fuse` and set `max_num_batched_tokens` to be higher than model context length.
- `MAX_PROMPT_LEN` (**important for NPU users**) - NPU plugin sets a limitation on prompt (1024 tokens by default), this options allows modifying this value. Example: `plugin_config: '{"DEVICE_PROPERTIES": { "NPU": {"MAX_PROMPT_LEN": 2048}}}'`


## Canceling the generation

In order to optimize the usage of compute resources, it is important to stop the text generation when it becomes irrelevant for the client or when the client gets disconnected for any reason. Such capability is implemented via a tight integration between the LLM calculator and the model server frontend. The calculator gets notified about the client session disconnection. When the client application stops or deliberately breaks the session, the generation cycle gets broken and all resources are released. Below is an easy example how the client can initialize stopping the generation:
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v3", api_key="unused")
stream = client.completions.create(model="model", prompt="Say this is a test", stream=True)
for chunk in stream:
    if chunk.choices[0].text is not None:
        print(chunk.choices[0].delta.content, end="", flush=True)
    if some_condition:
        stream.close()
        break
```

## Models Directory

In node configuration we set `models_path` indicating location of the directory with files loaded by LLM engine. It loads following files:

```
├── openvino_detokenizer.bin
├── openvino_detokenizer.xml
├── openvino_model.bin
├── openvino_model.xml
├── openvino_tokenizer.bin
├── openvino_tokenizer.xml
├── tokenizer_config.json
├── chat_template.jinja
```

Main model as well as tokenizer and detokenizer are loaded from `.xml` and `.bin` files and all of them are required. `tokenizer_config.json` and `chat_template.jinja` are loaded to read information required for chat template processing. Model directory may also contain `generation_config.json`, which is read at server start-up to set default generation parameters for that model.

Additionally, Visual Language Models have encoder and decoder models for text and vision and potentially other auxiliary models.

This model directory can be created based on the models from Hugging Face Hub or from the PyTorch model stored on the local filesystem. Exporting the models to Intermediate Representation format is one time operation and can speed up the loading time and reduce the storage volume, if it's combined with quantization and compression.

We recommend using [export script](../../demos/common/export_models/README.md) to prepare models directory structure for serving.

Check [tested models](https://github.com/openvinotoolkit/openvino.genai/blob/master/tests/python_tests/models/real_models).

## Input preprocessing

### Defining default generation parameters

`generation_config.json` is a file placed in the model directory that, if it exists, is the source of default generation and sampling parameters.

**request body → `generation_config.json` → OVMS built-in default**

Example:
```json
{
  "temperature": 0.7,
  "top_k": 20,
  "min_p": 0.05
}
```

The file is read once at server start-up. Restart the server after editing it.

### Completions

When sending a request to `/completions` endpoint, model server adds `bos_token_id` during tokenization, so **there is no need to add `bos_token` to the prompt**.

### Chat Completions

When sending a request to `/chat/completions` endpoint, model server will try to apply chat template to request `messages` contents.

Loading chat template proceeds as follows:
1. Try to read `chat_template.jinja`. If it is readable and non-empty, use it for either Jinja or Minja.
2. If it is missing, empty, or cannot be read, use the chat template already resolved by GenAI from the tokenizer/model files, if one is available.
3. Independently, GenAI reads `eos_token` and `bos_token` from `tokenizer_config.json`; if absent, both values are set to empty strings.

If both `chat_template.jinja` file and `chat_template` field from `tokenizer_config.json` are successfully loaded, `chat_template.jinja` takes precedence over `tokenizer_config.json`.

After loading the template, the server analyzes its source to automatically detect and apply compatibility adjustments for known template quirks — for example, some templates expect tool call `arguments` as a dict instead of a JSON string, and others use a non-standard field name for reasoning content. When these patterns are detected, the server adapts the request transparently before applying the template. No configuration is required. If a model produces unexpected tool call or reasoning output, checking server startup logs for `chatTemplateCaps` can help diagnose which adjustments were applied.

Template is not applied for calls to `/completions`, so it doesn't have to exist, if you plan to work only with `/completions`.

The server logs the selected template source. Once a source is selected, Jinja preparation or Minja compatibility probing determines whether chat requests can use it; failure at this stage does not trigger another source fallback. If no usable template remains, the server records whether it is missing, failed to load, or incompatible with Minja. With an implicit engine, model initialization continues in completion-only mode; chat requests fail while `/completions` remains available. An explicitly configured `chat_template_engine` requires a compatible template, otherwise model initialization fails.

When working with tools, `/chat/completions` API accepts `tool_choice` parameter which gives additional control over model behavior related to tool calling.
`tool_choice` accepts three special string values:
  - `auto` - model is free to decide whether to call a tool or not
  - `none` - model server will try to push the model not to call any tool
  - `required` - the model must call at least one tool

Additionally `tool_choice` can be an object describing specific tool to be called. For more see [API reference](../model_server_rest_api_chat.md#request).

`required` and a specific tool are enforced through [tool-guided generation](#tool-guided-generation). Such requests are rejected when the configured tool parser does not support tool guidance, when the tool grammar cannot be built, or when `response_format` is also set.

The `/chat/completions` endpoint also accepts an `add_generation_prompt` parameter (boolean, default `true`). When set to `false`, the chat template is rendered without the trailing assistant generation prompt — the standard technique for assistant prefill, where you supply a partial assistant turn and want the model to continue from it without any additional prompt injection.

## Output processing

Support for more diverse response structure requires processing model output for the purpose of extracting specific parts of the output and placing them in specific fields in the final response.

When using `tools`, we need to distil `tool_calls` from model output and for reasoning - `reasoning_content`. In order to receive such response, you need to specify `tool_parser` or `reasoning_parser` as stated in [output parsing settings](#output-parsing-settings).

## Limitations

There are several known limitations which are expected to be addressed in the coming releases:

- Metrics related to text generation are not exposed via `metrics` endpoint. Key metrics from LLM calculators are included in the server logs with information about active requests, scheduled for text generation and KV Cache usage. It is possible to track in the metrics the number of active generation requests using metric called `ovms_current_graphs`. Also tracking statistics for request and responses is possible. [Learn more](../metrics.md)
- `logprobs` parameter is not supported currently in streaming mode. It includes only a single logprob and do not include values for input tokens
- using `tools` is not supported in configuration without Python

Some servable types introduce additional limitations:

### Stateful servable limitations
- `finish_reason=length` is not supported (only possible are `stop` or `tool_calls`),
- `logprobs` not supported,
- sequential request processing (only one request is handled at a time),
- only a single response can be returned. Parameter `n` is not supported.
- prompt lookup decoding is not supported
- Greedy search and multinomial sampling algorithms are supported - **beam search is not**.
- **[NPU only]** models must be exported with INT4 precision and `--sym --ratio 1.0 --group-size -1` params. This is enforced in the export_model.py script when the target_device in NPU.

### Visual Language servable limitations
- works only on `/chat/completions` endpoint,
- user-supplied `<ov_genai_image_N>` placeholder strings in message content are rejected — these are reserved for internal image injection by the server,
- **[NPU only]** requests MUST include one and only one image in the messages context. Other requests will be rejected.

## References
- [Chat Completions API](../model_server_rest_api_chat.md)
- [Completions API](../model_server_rest_api_completions.md)
- [Responses API](../model_server_rest_api_responses.md)
- [Tokenizer API](../model_server_rest_api_tokenizer.md)
- Demos on [CPU/GPU](../../demos/continuous_batching/README.md) and [NPU](../../demos/llm_npu/README.md)
- VLM Demos on [CPU/GPU](../../demos/continuous_batching/vlm/README.md) and [NPU](../../demos/vlm_npu/README.md)
- [Omni Demo](../../demos/omni/README.md)
