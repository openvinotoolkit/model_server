# Request and model prioritization {#ovms_docs_prioritization}

Model execution prioritization allows OVMS to favor selected resident models that share an accelerator. It is configured per model in `config.json`; the LLM calculator and graph configuration do not set priority.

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

For MediaPipe/LLM deployments, set `target_device` in `graph.pbtxt` (inside the LLM calculator options). For classic models, set `target_device` in `config.json` as shown in the CLI example below. Do not set `execution_priority` in `graph.pbtxt` or LLM calculator options.

When `target_device` is omitted or set to `AUTO`, OVMS first resolves the model to the recommended device, with the usual GPU and CPU detection order. The execution registry associates priority with this resolved device, not only with the text from the configuration. As a result, two models that omit the device or select the same resolved accelerator share one priority domain. Use an explicit device such as `GPU.0` when priority must be isolated to a particular GPU.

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

Priority changes trigger the normal model reload path. The registry is updated during model initialization, and the effective priority is associated with the resolved model path and target device.

## When prioritization is useful

Prioritization is useful when one OVMS process has multiple resident models on the same accelerator and one workload must receive preferential latency:

- An interactive chat or agent model shares a GPU with a background summarization model.
- A high-priority transcription or translation model shares a device with batch processing.
- A production model and a lower-priority test model run on the same `GPU.0`.

For continuous-batching LLM pipelines, the executor checks the registry between pipeline steps and pauses lower-priority step cycles while higher-priority work is queued or active. A currently executing inference unit is allowed to complete; a lower-priority pipeline does not get interrupted in the middle of an OpenVINO call.

For classic models and other inference adapters, priority is applied at request admission and infer-request acquisition. Equal-priority work remains concurrent.

## Benefits and tradeoffs

Prioritization can improve TTFT and request latency for important workloads during contention. It can increase wait time or delay progress for lower-priority workloads.

It does not:

- Increase the available accelerator memory.
- Force a device scheduler or change pipeline batching.
- Change resident model or KV-cache residency.
- Guarantee throughput proportional to priority.
- Preempt device work that has already started.

Prioritization should be enabled per workload. Larger models and different prompt lengths may benefit differently. Benchmark enabled and disabled behavior before using strict priority in latency-sensitive deployments.


