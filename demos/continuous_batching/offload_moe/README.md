# Offloading MoE Experts to Disk {#ovms_demos_continuous_batching_offload_moe}

Mixture-of-Experts (MoE) models activate only a subset of their experts for each token. The OpenVINO Intel GPU plugin can keep part of the routed expert weights on disk and load experts as needed, instead of keeping all of them in GPU memory. This can make a model usable with less VRAM, at the cost of disk access and slower inference. Other model weights and runtime allocations, including the KV cache, still require memory.

`OFFLOAD_RATIO` controls the percentage of routed experts offloaded to disk. Set it to a value between `1` and `99` to enable offloading; `0` keeps all experts resident and is useful as a baseline. `WEIGHTS_PATH` must point to the original language model `.bin` file, which must remain accessible while the server is running. Use a fast local disk and benchmark the ratio on your own hardware.

This feature requires a compatible MoE model and Intel iGPU or dGPU device.

## Performance Considerations

Offloading generally has a greater impact on time to first token (TTFT) than on time per output token (TPOT). Prefix caching can mitigate the TTFT impact when requests share prompt prefixes, because cached prefixes do not need to be evaluated again.

Single-client usage is preferable: concurrent requests can have a greater impact on both TTFT and TPOT. Performance depends on the workload, hardware, and offload ratio.

## Deploy on Linux

The following example serves the INT4 [OpenVINO/Qwen3.6-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen3.6-35B-A3B-int4-ov) model, the published OpenVINO version of Qwen3.6-35B-A3B. It downloads the model on first startup and offloads 40% of its routed experts.

Prerequisites:

- Docker Engine, a supported Intel GPU and its drivers, and an OVMS image whose OpenVINO GPU plugin supports MoE offloading. The example uses `openvino/model_server:2026.5.0`; verify that the image version includes this support.
- Internet access and sufficient disk space for the model download. Keep the model repository on a fast local disk.
- Access to `/dev/dri` and its render device from the container.

```bash
mkdir -p "${HOME}/models"

docker run -d --rm \
	--device /dev/dri --group-add "$(stat -c '%g' /dev/dri/render* | head -n1)" \
	--user "$(id -u):$(id -g)" \
	-p 8000:8000 -v "${HOME}/models:/models:rw" \
	openvino/model_server:2026.5.0 \
	--model_repository_path /models \
	--source_model OpenVINO/Qwen3.6-35B-A3B-int4-ov \
	--target_device GPU \
	--rest_port 8000 \
	--offload_moe_ratio 40
```

## Deploy on Windows

Install the OVMS binary package according to the [baremetal deployment guide](../../../docs/deploying_server_baremetal.md).

Run the following command to download the same INT4 model and offload 40% of its routed experts:

```bat
ovms.exe --model_repository_path c:\models --source_model OpenVINO/Qwen3.6-35B-A3B-int4-ov --target_device GPU --rest_port 8000 --offload_moe_ratio 40
```

To compare with no offloading, restart the server with `--offload_moe_ratio 0` or drop this parameter.

## Check Readiness and Send a Request

Wait until the model is listed:

```console
curl http://localhost:8000/v1/models
```

Send a text request using the OpenAI-compatible API:

::::{tab-set}

:::{tab-item} Linux
```bash
curl http://localhost:8000/v1/chat/completions \
	-H 'Content-Type: application/json' \
	-d '{
		"model": "OpenVINO/Qwen3.6-35B-A3B-int4-ov",
		"max_completion_tokens": 128,
		"messages": [{"role": "user", "content": "Explain mixture-of-experts models briefly."}]
	}'
```
:::

:::{tab-item} Windows
Windows Command Prompt
```bat
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"OpenVINO/Qwen3.6-35B-A3B-int4-ov\", \"max_completion_tokens\": 128, \"messages\": [{\"role\": \"user\", \"content\": \"Explain mixture-of-experts models briefly.\"}]}"
```
:::

::::
