# Request and model prioritization {#ovms_docs_prioritization}

Model execution prioritization allows OVMS to favor selected resident models that share an accelerator. It is configured per servable in `config.json`, in the same way as `group_name`; `graph.pbtxt` and the LLM calculator options do not set priority.

## Configuration

Add `execution_priority` to a model entry:

```json
{
  "model_config_list": [
    {
      "config": {
        "name": "urgent_llm",
        "base_path": "/models/urgent_llm",
        "execution_priority": 10
      }
    },
    {
      "config": {
        "name": "batch_llm",
        "base_path": "/models/background_llm",
        "execution_priority": 1
      }
    }
  ]
}
```

For MediaPipe and LLM deployments, point the configuration (`model_config_list` or `mediapipe_config_list`) to the directory containing `graph.pbtxt`. Execution priority is tied to the graph name. Specify the device with the `device` field of the LLM calculator options in `graph.pbtxt`, whereas for classic models, set `target_device` in `config.json`. Note that `execution_priority` must not be set inside `graph.pbtxt` or the LLM calculator options.

When the device is omitted, OVMS resolves the model to the recommended device (using standard GPU/CPU detection order), and the execution registry manages priority per resolved device. Models resolved to the same device share the same execution queue and compete against each other for priority. An explicit `AUTO` is not resolved: all models configured with `AUTO` share a separate queue that does not interact with `GPU.0`/`CPU` queues. Other composite targets (`BATCH:`, `HETERO:`, `MULTI:`) are not resolved either; each distinct target string forms its own queue. `GPU` is treated as `GPU.0`; select another GPU with an explicit target device (such as `GPU.1`) rather than `DEVICE_ID` in `plugin_config`. To prevent models from interfering with one another's scheduling, assign each model an explicit device identifier (such as `GPU.0` and `GPU.1`).

The default priority is `5`. Larger integers have higher priority. A higher-priority request may enter execution while lower-priority work is already resident or running. New lower-priority requests and execution units wait while a higher-priority request is queued or active.

For models equal to the default, and for models with the same priority, OVMS preserves independent execution. It does not serialize them or introduce a weighted step count.

For a classic model, priority can also be set when adding the model to an existing configuration:

```console
ovms --add_to_config \
  --config_path /models/config.json \
  --model_name urgent_llm \
  --model_path /models/urgent_llm \
  --target_device GPU.0 \
  --execution_priority 10

ovms --add_to_config \
  --config_path /models/config.json \
  --model_name background_llm \
  --model_path /models/background_llm \
  --target_device GPU.0 \
  --execution_priority 1

```

When a single LLM graph is started from the command line (`--model_path` pointing to a `graph.pbtxt` directory), `--execution_priority` may be passed as well.

A priority change in `config.json` reloads the servable: for MediaPipe/LLM graphs the graph is recreated, and for classic models the normal (fast) model reload path is used. Requests already in progress finish with the priority they were admitted with; new requests use the new priority.

## When prioritization is useful

Prioritization is useful when one OVMS process has multiple resident models on the same device and one workload must receive preferential latency:

- An interactive chat or agent model shares a GPU with a background summarization model.
- A high-priority transcription or translation model shares a device with batch processing.
- A production model and a lower-priority test model run on the same `GPU.0`.

For continuous-batching LLM pipelines, the executor checks the registry between pipeline steps and pauses lower-priority step cycles while higher-priority work is queued or active. A currently executing inference unit is allowed to complete; a lower-priority pipeline does not get interrupted in the middle of an OpenVINO call. With speculative decoding, priority applies to the main model device only; a draft model on a separate `draft_device` is not prioritized.

For legacy (non-continuous-batching) LLM and VLM pipelines, priority is applied when a request is queued. Requests already queued before higher-priority work arrives still run, and a generation in progress is not paused.

For classic models, priority is applied just before inference starts, after an infer request has been acquired and the inputs have been prepared. This also applies when a MediaPipe graph calls a classic model through the OVMS calculator; such calls use the priority of the called model. Equal-priority work remains concurrent.

In MediaPipe graphs, `execution_priority` applies only to LLM nodes. Other graph nodes (embeddings, rerank, image generation, speech-to-text, text-to-speech, Python) are not prioritized.

## Benefits and tradeoffs

Prioritization can improve TTFT and request latency for important workloads during contention. It can increase wait time or delay progress for lower-priority workloads.

Waiting for admission is not time-bounded. Under sustained higher-priority load, lower-priority requests may wait indefinitely. Unary classic-model requests (REST, gRPC, and C API, including `OVMS_InferenceAsync`) wait on the calling thread, so many queued lower-priority requests can occupy all REST or gRPC worker threads and delay unrelated requests. Size `--rest_workers` and `--grpc_workers` accordingly, or keep low-priority traffic bounded on the client side.

Model and graph reloads (including a change of `execution_priority`) and unloads wait for requests that are already queued for admission. Under sustained higher-priority load, a reload of a lower-priority model or graph may therefore be delayed until that load subsides. This also applies to graphs with the [graph pool](mediapipe.md#graph-pool-pre-initialized-graph-queue) enabled.

It does not:

- Increase the available accelerator memory.
- Force a device scheduler or change pipeline batching.
- Change resident model or KV-cache residency.
- Guarantee throughput proportional to priority.
- Preempt device work that has already started.

Prioritization should be enabled per workload. Larger models and different prompt lengths may benefit differently. Benchmark enabled and disabled behavior before using strict priority in latency-sensitive deployments.


