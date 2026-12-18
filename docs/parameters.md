# Model Server Parameters {#ovms_docs_parameters}


## Model Configuration Options

| Option  | Value format | Description |
|---|---|---|
| `"model_name"/"name"` | `string` | Model name exposed over gRPC and REST API.(use `model_name` in command line, `name` in json config)   |
| `"model_path"/"base_path"` | `string` | If using a Google Cloud Storage, Azure Storage or S3 path, see [cloud storage guide](./using_cloud_storage.md). The path may look as follows:<br>`"/opt/ml/models/model"`<br>`"gs://bucket/models/model"`<br>`"s3://bucket/models/model"`<br>`"azure://bucket/models/model"`<br>The path can be also relative to the config.json location<br>(use `model_path` in command line, `base_path` in json config).<br><br>For local filesystem paths only, it can also point directly to a single model file (`.xml`, `.onnx`, `.pdmodel`, `.pdiparams`, `.pb`, `.tflite`). In this mode, model version `1` is exposed.  |
| `"shape"` | `tuple/json` | Optional; takes precedence over `batch_size`. Set a tuple such as `(1,3,224,224)` for a model with a single input, or a dictionary such as `{"input1":"(1,3,224,224)","input2":"(1,3,50,50)"}` for multiple inputs. Dimensions can be dynamic or bounded when the model supports them. Some models do not support reshaping; see the logs and the [Shape Inference Document](https://docs.openvino.ai/2026/openvino-workflow/running-inference/model-input-output/changing-input-shape.html) for limitations. |
| `"batch_size"` | `integer` | Optional. By default, the batch size is derived from the model. A numerical value changes the model batch size at service start. Some models, such as object detection models whose output's first dimension does not represent batch size, may require reshaping with `shape` instead. |
| `"layout" `| `json/string` | `layout` is optional argument which allows to define or change the layout of model input and output tensors. To change the layout (add the transposition step), specify `<target layout>:<source layout>`. Example: `NHWC:NCHW` means that user will send input data in `NHWC` layout while the model is in `NCHW` layout.<br><br>When specified without colon separator, it doesn't add a transposition but can determine the batch dimension. E.g. `--layout CN` makes prediction service treat second dimension as batch size.<br><br>When the model has multiple inputs or the output layout has to be changed, use a json format. Set the mapping, such as: `{"input1":"NHWC:NCHW","input2":"HWN:NHW","output1":"CN:NC"}`.<br><br>If not specified, layout is inherited from model.<br><br> [Read more](shape_batch_size_and_layout.md#changing-model-input-output-layout) |
| `"mean"` | `array/float/tuple` | Optional. The value used for preprocessing input data which will be subtracted from pixel values. It may be float value, tuple or array. Tuple or array length should be the same as the number of channels. |
| `"scale"` | `array/float/tuple` | Optional. The value used for preprocessing input data which will divide pixel values. It may be float value, tuple or array. Tuple or array length should be the same as the number of channels. |
| `"color_format"` | `string` | Optional. Allows to define or change color format of model input tensors. To change the color format, specify `<target color format>:<source color format>`, as the layout option. Possible options: `RGB`, `BGR`, `GRAY`, `NV12`, `NV12_2`, `I420` or `I420_3` |
| `"precision"` | `string` | Optional. Allows to change precision of model input tensors. To change model's precision, specify `<target precision>:<source precision>`, as the layout or color_format. Possible options: `fp64`, `fp32`, `fp16`, `uint1`,  `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64` or `bf16` |
| `"model_version_policy"` | `json/string` | Optional. The model version policy lets you decide which versions of a model that the OpenVINO Model Server is to serve. By default, the server serves the latest version. One reason to use this argument is to control the server memory consumption.The accepted format is in json or string. Examples: <br> `{"latest": { "num_versions":2 }` <br> `{"specific": { "versions":[1, 3] } }` <br> `{"all": {} }` |
| `"plugin_config"` | `json/string`  |  List of device plugin parameters. For full list refer to [OpenVINO documentation](https://docs.openvino.ai/2026/documentation/compatibility-and-support/supported-devices.html) and [performance tuning guide](./performance_tuning.md). Example: <br> `{"PERFORMANCE_HINT": "LATENCY"}`  |
| `"nireq"` | `integer` | The size of internal request queue. When set to 0 or no value is set value is calculated automatically based on available resources.|
| `"target_device"` | `string` | Device name to be used to execute inference operations. Accepted values are: `"CPU"/"GPU"/"NPU"/"HETERO"/"`. By default server selects the device with this priority: dGPU if present, iGPU if present, CPU. If several discrete GPUs are present, the one with most available VRAM will be selected. |
| `"disable_input_count_validation"` | `bool` (default: false) | Disables enforcement for the KServe requests to match all the model inputs. It ignores all inputs which are not used in the model. Not recommended for performance reasons but in some cases might simplify the client. |
| `"metrics_enable"` | `bool` | Flag enabling [metrics](metrics.md) endpoint on rest_port. |
| `"metrics_list"` | `string` | Comma separated list of [metrics](metrics.md). If unset, only default metrics will be enabled.|

> **Note** : Specifying config_path is mutually exclusive with putting model parameters in the CLI ([serving multiple models](./starting_server.md)).

| Option  | Value format  | Description  |
|---|---|---|
| `config_path` | `string` |  Absolute path to json configuration file |

## Server configuration options

Configuration options for the server are defined only via command-line options and determine configuration common for all served models.

| Option  | Value format  | Description  |
|---|---|---|
| `port` | `integer` | Number of the port used by gRPC sever. |
| `rest_port` | `integer` | Number of the port used by HTTP server (if not provided or set to 0, HTTP server will not be launched). |
| `grpc_bind_address` | `string` | Comma separated list of ipv4/ipv6 network interface addresses or hostnames, to which gRPC server will bind to. Default: all interfaces: 0.0.0.0 |
| `rest_bind_address` | `string` | Comma separated list of ipv4/ipv6 network interface addresses or hostnames, to which REST server will bind to. Default: all interfaces: 0.0.0.0 |
| `grpc_workers` | `integer` | Number of the gRPC server instances (must be from 1 to CPU core count). Default value is 1 and it's optimal for most use cases. Consider setting higher value while expecting heavy load. |
| `rest_workers` | `integer` | Number of HTTP server threads. Effective when `rest_port` > 0. Default value is set based on the number of CPUs. |
| `file_system_poll_wait_seconds` | `integer` | Time interval between config and model versions changes detection in seconds. Default value is 1. Zero value disables changes monitoring. |
| `memory_trimming_interval_seconds` | `integer` | Time interval (in seconds) between periodic process-memory trimming. Default is 300. Zero disables periodic trimming. |
| `cpu_extension` | `string` | Optional path to a library with [custom layers implementation](https://docs.openvino.ai/2026/documentation/openvino-extensibility.html). |
| `log_level` | `"DEBUG"/"INFO"/"ERROR"` | Serving logging level |
| `log_path` | `string` | Optional path to the log file. |
| `cache_dir` | `string` | Path (absolute or relative to the current directory) to the model cache storage. Caching will be enabled if this parameter is defined or the default path /opt/cache exists |
| `grpc_channel_arguments` | `string` |   A comma separated list of arguments to be passed to the grpc server. (e.g. grpc.max_connection_age_ms=2000) |
| `grpc_max_threads` | `string` |   Maximum number of threads which can be used by the grpc server. Default value depends on number of CPUs. |
| `grpc_memory_quota` | `string` |   GRPC server buffer memory quota. Default value set to 2147483648 (2GB). |
| `json_max_complexity` | `integer` | Maximum number of JSON SAX events allowed in a request body before the request is rejected. Default value is 134217728. This guard rejects malformed, overly nested, or adversarial JSON payloads before the full DOM parse, helping reduce CPU and memory exhaustion risk from oversized or complex input documents. |
| `help` | `NA` |  Shows help message and exit |
| `version` | `NA` |  Shows binary version |
| `allow_credentials` | `bool` (default: false) | Whether to allow credentials in CORS requests. |
| `allowed_headers` | `string` (default: *) | Comma-separated list of allowed headers in CORS requests. |
| `allowed_methods` | `string` (default: *) | Comma-separated list of allowed methods in CORS requests. |
| `allowed_origins` | `string` (default: *) | Comma-separated list of allowed origins in CORS requests. |
| `api_key_file` | `string` | Path to a text file containing the normal API key for generative endpoints. The first line is used. If not specified, the server uses the `API_KEY` environment variable. A normal key authorizes normal-priority requests. |
| `priority_api_key_file` | `string` | Path to a text file containing the priority API key. The first line is used. If not specified, the server uses the `PRIORITY_API_KEY` environment variable. A priority key authorizes normal and fast-priority requests. If neither API key is configured, requests do not require authorization. |
| `allowed_local_media_path` | `string` | Path to the directory containing image and encoded-video files to include in requests. If unset, local filesystem media in requests is not supported.|
| `allowed_media_domains` | `string` | Comma separated list of media domains from which URLs can be used as input for LLMs. Set to \"all\" to disable this restriction. If unset, remote media URLs in requests are not supported.|
| `verbose_response` | `NA` | When enabled, responses include an extra `__verbose` object with additional debug information. Applies for text generation models |
| `idle_unload_timeout_seconds` | `integer` (default: 0) | Unloads servable resources after this many seconds with no inference requests, freeing GPU/CPU memory. Resources are reloaded automatically on the next request. Set to `0` to disable the feature. See [Idle servable unload](#idle-servable-unload). |

### Idle servable unload

When `idle_unload_timeout_seconds` is set to a positive value, the model server unloads the active servable group's heavy resources after the configured period without any inference requests. The first request after an unload transparently reloads the requested servable and is served once it is ready, so the GPU can be used by other workloads while a servable is idle.

Notes:
- Only inference requests reset the idle timer; status, metrics, and health endpoints do not keep a servable loaded.
- The first request after an idle unload pays the reload latency. Combine with [model caching](model_cache.md) (`--cache_dir`) so the reload is a fast cache import rather than a full recompile.
- The servable reports as `AVAILABLE` while idle-unloaded and reloads on demand. The `ovms_graph_loaded` metric reports `1` when loaded and `0` when idle-unloaded.

## Config management mode options

Configuration options for the config management mode, which is used to manage config file in the model repository.

| Option                  | Value format | Description                                                                                                                                         |
|-------------------------|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| `model_repository_path` | `string`     | Path to the model repository. This path is prefixed to the relative model path.                                                                     |
| `list_models`           | `NA`         | List all models paths in the model repository.                                                                                                      |
| `model_name`            | `string`     | Name of the model as visible in serving. If `--model_path` is not provided, path is deduced from name.                                              |
| `model_path`            | `string`     | Optional. Path to the model repository. If path is relative then it is prefixed with `--model_repository_path`.                                     |
| `add_to_config`         | `NA`         | Directive to add new model to the config file. Accepts optional model parameters: `--batch_size`, `--shape`, `--layout`, `--mean`, `--scale`, `--color_format`, `--precision`, `--model_version_policy`, `--nireq`, `--target_device`, `--plugin_config`. |
| `remove_from_config`    | `NA`     | Directive to remove model from the config file.                                                                                                     |
| `config_path`           | `string`     | Path to the configuration file.                                                                                                                     |

## Configure mode options

Configure mode creates or updates `graph.pbtxt` for a local model without starting the server.

| Option                  | Value format | Description                                                                                                                                         |
|-------------------------|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| `--configure`           | `NA`         | Runs in configure mode to create or update `graph.pbtxt` for a local model. Does not start the server.                                              |
| `--model_path`          | `string`     | Path to the local model directory where `graph.pbtxt` will be created.                                                                              |
| `--model_name`          | `string`     | Optional. Name of the model as exposed by the server.                                                                                               |
| `--task`                | `string`     | Task type for the model (`text_generation`, `embeddings`, `rerank`, `image_generation`, `text2speech`, `speech2text`). If not specified, automatically inferred from model metadata. See [Automatic task detection](#automatic-task-detection). |
| `--target_device`       | `string`     | Device name to be used to execute inference operations. For `--task text_generation`, accepted values include `CPU`/`GPU`/`NPU`/`AUTO`, `GPU.<index>`, and `HETERO:<...>`/`AUTO:<...>` (for example `HETERO:GPU,CPU`). If not specified, it is auto-detected using available GPU devices, with fallback to `CPU` (NPU must be selected explicitly). See [Automatic target device detection](#automatic-target-device-detection). |

Task-specific options (e.g., `--max_num_seqs`, `--cache_size`, `--num_streams`) are the same as documented in the [pull mode task options](#text-generation) below.

**Example:**
```text
ovms --configure --model_path /models/my_llm --task text_generation --target_device GPU --max_num_seqs 128 --cache_size 8
```

## Pull mode configuration options

Shared configuration options for the pull, and pull & start mode. In the presence of ```--pull``` parameter OVMS will only pull model without serving.

### Pull Mode Options

| Option                      | Value format | Description                                                                                                   |
|-----------------------------|--------------|---------------------------------------------------------------------------------------------------------------|
| `--pull`                    | `NA`         | Runs the server in pull mode to download the model from the Hugging Face repository.                          |
| `--source_model`            | `string`     | Name of the model in the Hugging Face repository. If not set, `model_name` is used.                           |
| `--model_repository_path`   | `string`     | Directory where all required model files will be saved.                                                       |
| `--model_name`              | `string`     | Name of the model as exposed externally by the server.                                                        |
| `--target_device`           | `string`     | Device name to be used to execute inference operations. For `--task text_generation`, accepted values include `CPU`/`GPU`/`NPU`/`AUTO`, `GPU.<index>`, and `HETERO:<...>`/`AUTO:<...>` (for example `AUTO:GPU,CPU`). If not specified, it is auto-detected using available GPU devices, with fallback to `CPU` (NPU must be selected explicitly). See [Automatic target device detection](#automatic-target-device-detection). |
| `--task`                    | `string`     | Task type the model will support (`text_generation`, `embeddings`, `rerank`, `image_generation`, `text2speech`, `speech2text`). If not specified, automatically inferred from model metadata. See [Automatic task detection](#automatic-task-detection). |
| `--overwrite_models`        | `NA`         | If set, an existing model with the same name will be overwritten. If not set, the server will use existing model files if available. |
| `--gguf_filename`           | `string`     | Filename of the wanted quantization type from Hugging Face GGUF repository.                                        |

> **NOTE:** If you want to use model that is split into several `.gguf` files, you should specify the filename of the first part only, e.g. `--gguf_filename model-name-00001-of-00002.gguf`.

## Pull Mode Options for optimum-cli mode

When pulling models outside of OpenVINO organization the optimum-cli api is used inside ovms. You can set additional parameters for this mode.
| Option                       | Value format | Description                                                                                                   |
|------------------------------|--------------|---------------------------------------------------------------------------------------------------------------|
| `--extra_quantization_params`| `string`     | Add advanced quantization parameters. Check [optimum-intel](https://github.com/huggingface/optimum-intel) documentation. Example: `--sym --group-size -1 --ratio 1.0 --awq --scale-estimation --dataset wikitext2`  |
| `--weight-format`            | `string`     | Model precision used in optimum-cli export with conversion. Default `int8`.                |

There are also additional environment variables that may change the behavior of pulling:

### Basic Environment Variables for Pull Mode

| Variable        | Value format | Description                                                                                                              |
|-----------------|--------------|--------------------------------------------------------------------------------------------------------------------------|
| `HF_ENDPOINT`   | `string`     | Default: `https://huggingface.co`. For users in China, set to `https://www.modelscope.cn/models` or `https://hf-mirror.com` if needed.                                 |
| `HF_TOKEN`      | `string`     | Authentication token required for accessing some models from Hugging Face.                                               |
| `https_proxy`   | `string`     | If set, model downloads will use this proxy.                                                                             |
| `OVMS_MODEL_REPOSITORY_PATH`   | `string`     | If set, it defines default value for `--model_repository_path` and `--config_path` as config.json in the model repository path   |

### Advanced Environment Variables for Pull Mode
| Variable                            | Format  | Description                                                                                                |
|-------------------------------------|---------|------------------------------------------------------------------------------------------------------------|
| `GIT_OPT_SET_SERVER_CONNECT_TIMEOUT`| `int`   | Timeout to attempt connections to a remote server. Default value 4000 ms.                                  |
| `GIT_OPT_SET_SERVER_TIMEOUT`        | `int`   | Timeout for reading from and writing to a remote server. Default value 4000 ms.                            |
| `GIT_OPT_SET_SSL_CERT_LOCATIONS`    | `string`| Path to check for ssl certificates.                                                                        |  

Task specific parameters for different tasks (text generation/image generation/embeddings/rerank/text2speech/speech2text) are listed below:

### Text generation
| option                                | Value format | Description                                                                                                                |
|---------------------------------------|--------------|----------------------------------------------------------------------------------------------------------------------------|
| `--max_num_seqs`                      | `integer`    | The maximum number of sequences that can be processed together. Default: 256.                                              |
| `--pipeline_type`                     | `string`     | Type of the pipeline to be used. Choices: `LM`, `LM_CB`, `VLM`, `VLM_CB`, `AUTO`. Default: `AUTO`.                         |
| `--enable_prefix_caching`             | `bool`       | Enables algorithm to cache the prompt tokens. Default: true.                                                               |
| `--max_num_batched_tokens`            | `integer`    | The maximum number of tokens that can be batched together.                                                                 |
| `--cache_size`                        | `integer`    | KV Cache size in GB. Default: 0 which is a dynamic allocation.                              |
| `--draft_source_model`                | `string`     | HF model name or path to the local folder with PyTorch or OpenVINO draft model. Mutually exclusive with `--draft_model_path`.  |
| `--draft_model_path`                  | `string`     | Absolute path to an already-exported OpenVINO draft model directory. Use for local models instead of `--draft_source_model`.   |
| `--draft_eagle3_mode`                 | `bool`       | **Deprecated.** Draft model strategy (EAGLE3, DFlash, MTP, Fast Draft) is now auto-detected from model artifacts. This flag is accepted but has no effect.  |
| `--draft_device`                      | `string`     | Device to run the draft model on. Defaults to the same device as the main model.                                              |
| `--dynamic_split_fuse`                | `bool`       | Enables dynamic split fuse algorithm. Default: true.                                                                       |
| `--max_prompt_len`                    | `integer`    | Sets NPU specific property for maximum number of tokens in the prompt.                                                     |
| `--offload_moe_ratio`                 | `string`     | Percentage of MoE expert weights to offload to disk, from `0` to `100`. Requires a compatible MoE model and Intel GPU plugin. |
| `--kv_cache_precision`                | `string`     | Reduced kv cache precision to `u8` lowers the cache size consumption. Accepted values: `u8` or empty (default).            |
| `--model_distribution_policy`         | `string`     | TENSOR_PARALLEL distributes tensor to multiple sockets/devices and processes it in parallel. PIPELINE_PARALLEL distributes different tensors to process by each device. Accepted values: `TENSOR_PARALLEL`, `PIPELINE_PARALLEL` or empty (default). |
| `--reasoning_parser`                  | `string`     | Type of parser to use for reasoning content extraction from model output. Auto-detected from chat template if not specified. Use `none` to explicitly disable. Supported: [qwen3, gptoss, lfm2, gemma4, onyx]                     |
| `--tool_parser`                       | `string`     | Type of parser to use for tool calls extraction from model output. Auto-detected from chat template if not specified. Use `none` to explicitly disable. Supported: [llama3, phi4, hermes3, mistral, qwen3coder, gptoss, devstral, lfm2, gemma4, onyx]            |
| `--chat_template_engine` | `string` | Chat template renderer: `jinja` or `minja`. Defaults to Jinja when Python is available, otherwise Minja. An explicitly selected engine requires a compatible chat template; Jinja also requires Python. |
| `--enable_tool_guided_generation`     | `bool`       | Enables enforcing tool schema during generation. Requires setting response parser. Default: false.                         |
| `--cache_interval_multiplier`         | `integer`    | Multiplier for the KV cache block interval. Controls the granularity of cache allocation. Default: adaptive for the model.                  |
| `--priority_scheduling_preemption_mode` | `string` | Priority scheduling preemption mode. Choices: `KEEP`, `KEEP_IF_POSSIBLE`. Default: `KEEP`. |
| `--priority_scheduling_preemption_threshold` | `integer` | Minimum priority difference that permits KV cache preemption. Must be at least 1. Default: 1. |
| `--priority_scheduling_max_lower_priority_tokens_per_step` | `integer` | Maximum lower-priority tokens that may be scheduled together with the highest active priority. Default: unlimited. |
| `--share_in_flight_prefix` | `bool` | Shares a prompt prefix computed concurrently by multiple requests. Requires `--enable_prefix_caching=true`. Default: false. |
| `--linear_attention_checkpoint_mode` | `string` | Where hybrid models save linear-attention state for prefix-cache restores. Choices: `INTERVAL` (default) or `MESSAGE_BOUNDARY`. `MESSAGE_BOUNDARY` stores state at message boundaries and requires `--enable_prefix_caching=true`. |
| `--input_video_fps`                   | `float`      | Sampling rate for encoded video inputs. Must be greater than zero. Default: unset (frames are retained up to `--input_video_max_frames`). Encoded-video output is also subject to the request-wide [`--max_video_decode_pixels`](#input-media-decode-protection) budget. |
| `--input_video_max_frames`            | `integer`    | Maximum number of frames retained from one encoded video or supplied in a frame array. Must be greater than zero. Default: 32. Encoded-video output is also subject to the request-wide [`--max_video_decode_pixels`](#input-media-decode-protection) budget. |
| `--kv_cache_offload_ssd_capacity_gb`  | `float`      | Capacity of the SSD tier of [KV cache offload](./llm/reference.md#kv-cache-offload) in GB. Setting any `--kv_cache_offload_` option enables KV cache offload, which requires prefix caching and the `LM_CB` or `VLM_CB` pipeline type. Requires `--kv_cache_offload_dir`. |
| `--kv_cache_offload_dir`              | `string`     | Directory of the SSD tier of KV cache offload. Relative paths are resolved against the graph directory. Created if it does not exist. |
| `--kv_cache_offload_dram_capacity_gb` | `float`      | Capacity of the DRAM tier of KV cache offload in GB. Used only by a cache store plugin that provides a DRAM tier; otherwise not supported on its own and ignored when the SSD tier is set. |
| `--kv_cache_offload_reuse_ssd_cache`  | `bool`       | Reuse KV cache blocks stored in `--kv_cache_offload_dir` by a previous run. Default: true. |
| `--kv_cache_offload_write_policy`     | `string`     | When KV cache blocks are stored: `on_evict` or `write_through`. Default: `on_evict`. |
| `--kv_cache_offload_plugin_config`    | `json/string` | **Experimental**, may move to a server-wide setting. [KV cache store plugin](./llm/reference.md#kv-cache-store-plugin) settings as a JSON object. Keys must not repeat the options below. |
| `--kv_cache_offload_plugin_path`      | `string`     | **Experimental**. Path to the KV cache store plugin library. Relative paths are resolved against the graph directory. |
| `--kv_cache_offload_plugin_provider`  | `string`     | **Experimental**. Provider to select from the plugin. Default: the first provider of the plugin. |
| `--kv_cache_offload_plugin_timeout_ms` | `integer`   | **Experimental**. Longest wait for one batch of the plugin in milliseconds. Default: 10000. |
| `--kv_cache_offload_plugin_debug_log_path` | `string` | **Experimental**. Directory for the debug logs of the plugin. Relative paths are resolved against the graph directory. |

### Image generation
| option                            | Value format | Description                                                                                                         |
|-----------------------------------|--------------|---------------------------------------------------------------------------------------------------------------------|
| `--resolution`                | `string`     | Allowed resolutions in a format list of `WxH`; `W`=width `H`=height - space separated. If not specified, inherited from model. If only one is specified, the pipeline will be reshaped to static. Static shape is required for NPU device. |
| `--max_resolution`                | `string`     | Maximum allowed resolution in the format `WxH` (W = width, H = height). If not specified, inherited from the model. |
| `--default_resolution`            | `string`     | Default resolution in the format `WxH` when not specified by the client. Required, if model-native resolution could not be determined.
| `--max_num_images_per_prompt`     | `integer`    | Maximum number of images a client can request per prompt in a single request. In 2025.2 release only 1 image generation per request is supported. |
| `--num_images_per_prompt`                | `integer`     | Number of images client is allowed to request. Can only be used when resolution parameter is specified and static. By default, inherited from GenAI (1). For dynamic pipelines, by default only `max_num_images_per_prompt` limits the batch size.  |
| `--guidance_scale`                | `integer`     | Guidance scale used for static pipeline reshape. Can only be used when resolution parameter is specified and static. By default, inherited from GenAI (7.5)  |
| `--default_num_inference_steps`   | `integer`    | Default number of inference steps when not specified by the client.                                                 |
| `--max_num_inference_steps`       | `integer`    | Maximum number of inference steps a client can request for a given model.                                           |
| `--num_streams`                   | `integer`    | Number of parallel execution streams for image generation models. Use at least 2 on 2-socket CPU systems.           |
| `--source_loras`                  | `string`     | LoRA adapters for image generation. Comma-separated list in format: `alias=source`. Source can be: HF repo (`org/repo`), HF repo with explicit file (`org/repo@file.safetensors`), direct URL (`https://url/file.safetensors`), local path (`/path/to/file.safetensors`), or composite referencing other aliases (`@alias1:weight+@alias2:weight`). |

### Embeddings
| option                    | Value format | Description                                                                    |
|---------------------------|--------------|--------------------------------------------------------------------------------|
| `--num_streams`           | `integer`    | The number of parallel execution streams to use for the model. Use at least 2 on 2 socket CPU systems. Default: 1. |
| `--normalize`             | `bool`       | Normalize the embeddings. Default: true.                                       |
| `--truncate`              | `bool`       | Truncate input when it exceeds model context length. Default: false            |
| `--pooling`          | `string`       | Pooling option. One of: CLS, LAST, MEAN. Default: CLS.                                           |
| `--max_legth`        | `integer`      | Maximum input length in tokens. If omitted, OVMS will detect it from the model's config.json.            |
| `--max_batch_size`   | `integer`      | Maximum batch size allowed for embeddings endpoint. Default: 1024 | 

### Rerank
| option                    | Value format | Description                                                                    |
|---------------------------|--------------|--------------------------------------------------------------------------------|
| `--num_streams`           | `integer`    | The number of parallel execution streams to use for the model. Use at least 2 on 2 socket CPU systems. Default: 1. |
| `--max_allowed_chunks`    | `integer`    | Maximum allowed chunks. Default: 10000.                                        |

### Text to speech
| option                    | Value format | Description                                                                    |
|---------------------------|--------------|--------------------------------------------------------------------------------|
| `--num_streams`           | `integer`    | The number of parallel execution streams to use for the model. Use at least 2 on 2 socket CPU systems. Default: 1. |
| `--model_type`            | `string`     | Type of the source TTS model. Supported values: `kokoro` (default, recommended) and `speecht5` (legacy). |

### Speech to text
| option                    | Value format | Description                                                                    |
|---------------------------|--------------|--------------------------------------------------------------------------------|
| `--num_streams`           | `integer`    | The number of parallel execution streams to use for the model. Use at least 2 on 2 socket CPU systems. Default: 1. |


## Automatic task detection

When `--task` is not provided, the server tries to infer it from model metadata.

The inference uses metadata files available in the model directory/repository:
- `config.json` (especially the `architectures` field),
- `modules.json` (for sentence-transformers style metadata),
- `model_index.json` (Diffusers pipelines).

The detection checks task families in priority order to resolve ambiguous architectures: `speech2text` -> `text2speech` -> `rerank` -> `image_generation` -> `embeddings` -> `text_generation`.

If no detector matches, OVMS cannot infer the task and `--task` must be set explicitly.

## Automatic target device detection

The `--target_device` option defaults to auto-detected based on available GPU devices. When not specified or empty, server follows detection logic:

- If no GPU devices are available, recommends `CPU`.
- Discrete GPUs are preferred over integrated GPUs.
- If a single discrete GPU is found, it is recommended.
- If multiple discrete GPUs are found, the one with the most free VRAM is recommended.
- If no discrete GPUs but integrated GPUs exist, the first integrated GPU is recommended.
- Falls back to `CPU` if no suitable GPU is found.

> **Note:** Auto-detection does not select `NPU`. To use NPU, set `--target_device NPU` explicitly.

## Input media decode protection

Binary image inputs (KServe infer requests and multimodal `/v1` or `/v3` requests) are decoded before inference. A small compressed image can decode into a far larger raw buffer, and for vision language models even a "reasonable" ~1 GB image can amplify further inside the vision encoder. The server therefore bounds the decoded image size by pixel count (width × height) before decoding.

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `--max_image_decode_pixels` | CLI parameter | `67108864` | OVMS in-process pixel budget, read **per request**. Images whose header-declared pixel count exceeds this limit are rejected before decoding, and the total pixels across all images in a request are bounded too. Applies on the OVMS decode pre-check (stb + OpenCV paths) on every deployment. The default matches `OPENCV_IO_MAX_IMAGE_PIXELS`. |
| `--allow_unestimatable_image_formats` | CLI parameter | `false` | When `false`, images whose decoded pixel count cannot be estimated (formats OVMS cannot inspect the header of) are rejected. Set to `true` only if you must accept such formats. |
| `OPENCV_IO_MAX_IMAGE_PIXELS` | Environment variable | `67108864` (set by OVMS when unset or empty) | OpenCV's own guard, read **once when its image-codec library initializes**. OVMS sets the default during server initialization, before loading its optional OpenCV plugins, and preserves explicit values. To override it, export it before starting OVMS (or use `docker run -e OPENCV_IO_MAX_IMAGE_PIXELS=<value>`). Applications embedding OVMS that load OpenCV before starting the server must set it before that earlier load. It is separate from `--max_image_decode_pixels`: changing the CLI parameter does not change OpenCV's internal limit. OpenCV rejects images whose header-declared pixel count exceeds this limit, before allocating the decode buffer. This is only relevant when `--allow_unestimatable_image_formats` is `true` (see below); otherwise it is defense-in-depth. |
| `--max_encoded_video_file_size_bytes` | CLI parameter | `268435456` | Maximum compressed size of an encoded H.264/AVC MP4 source accepted for decoding. The limit is checked from local-file metadata or enforced while downloading a remote source. OVMS uses minimp4's random-access callback and does not load the complete compressed MP4 into memory. |
| `--max_video_decode_pixels` | CLI parameter | `134217728` | Request-wide decoded-pixel budget for encoded-video frames. For one video with no other encoded video in the request, the default 32-frame cap is reached first: 32 frames at 1080p use $32 \times 1920 \times 1080 = 66355200$ pixels. The pixel budget alone would allow 64 such frames, but does not raise `--input_video_max_frames`. |


With default settings you do not depend on `OPENCV_IO_MAX_IMAGE_PIXELS`. By default `--allow_unestimatable_image_formats` is `false`, so images OVMS cannot estimate (formats stb cannot read the header of, e.g. TIFF) are rejected before decoding, and images OVMS can estimate are already bounded by `--max_image_decode_pixels`. When the optional OpenCV decoder is available, setting `--allow_unestimatable_image_formats=true` lets unestimatable formats reach OpenCV's `cv::imdecode`, where `OPENCV_IO_MAX_IMAGE_PIXELS` is the remaining pixel cap. Without OpenCV, enabling this option does not add support for additional codecs: unsupported formats fail with an explicit missing-OpenCV diagnostic. VLM image decoding also uses the optional OpenCV backend when available, so this variable applies to that path as well; the stb fallback does not use it. Keep both limits at the same value if you change either.

Encoded video sources currently accept MP4 files containing H.264/AVC video only. Local sources must be within `--allowed_local_media_path`; remote sources must match `--allowed_media_domains`. The video settings above are administrator ceilings, while a graph's `input_vision.video_fps` and `input_vision.video_max_frames` (`--input_video_fps` and `--input_video_max_frames`) choose the sampling rate and maximum number of decoded output frames. For encoded video, the selected output frames must also fit the request-wide `--max_video_decode_pixels` budget; requests that exceed either limit are rejected rather than automatically reducing the selected frame count.
