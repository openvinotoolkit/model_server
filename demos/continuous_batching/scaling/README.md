# Scaling on a dual CPU socket server and multi-GPU hosts {#ovms_demos_continuous_batching_scaling}

## Scaling on dual CPU sockets

> **Note**: This demo uses Docker and has been tested only on Linux hosts

Text generation in OpenVINO Model Server on Xeon CPU is the most efficient when its container is bound to a single NUMA node. 
That ensures the fastest memory access and avoids intra socket communication.

The example below demonstrate how serving can be scaled on dual socket Intel(R) Xeon(R) 6972P servers to multiply the throughout. 
It deploys 6 instances of the model server allocated to different NUMA nodes on 2 CPU sockets. The client calls are distributed using an Nginx proxy as a load balancer.

![drawing](./loadbalancing.png)

### Start the Model Server instances

Let's assume we have two CPU sockets server with two NUMA nodes. 
```bash
lscpu | grep NUMA
NUMA node(s):                         6
NUMA node0 CPU(s):                    0-31,192-223
NUMA node1 CPU(s):                    32-63,224-255
NUMA node2 CPU(s):                    64-95,256-287
NUMA node3 CPU(s):                    96-127,288-319
NUMA node4 CPU(s):                    128-159,320-351
NUMA node5 CPU(s):                    160-191,352-383
```

Download the pre-exported model once into a shared model repository:
```bash
mkdir -p "${HOME}/models"
docker run --user $(id -u):$(id -g) --rm -v "${HOME}/models:/models:rw" openvino/model_server:latest --pull --model_repository_path /models --source_model OpenVINO/Qwen3-8B-fp16-ov --task text_generation --target_device CPU
```
Start the Model Server instances:
```bash
docker run --cpuset-cpus $(lscpu | grep node0 | cut -d: -f2)  -d --rm -p 8003:8003 -v "${HOME}/models:/models:ro" openvino/model_server:latest --rest_port 8003 --model_name OpenVINO/Qwen3-8B-fp16-ov --model_path /models/OpenVINO/Qwen3-8B-fp16-ov
docker run --cpuset-cpus $(lscpu | grep node1 | cut -d: -f2)  -d --rm -p 8004:8004 -v "${HOME}/models:/models:ro" openvino/model_server:latest --rest_port 8004 --model_name OpenVINO/Qwen3-8B-fp16-ov --model_path /models/OpenVINO/Qwen3-8B-fp16-ov
docker run --cpuset-cpus $(lscpu | grep node2 | cut -d: -f2)  -d --rm -p 8005:8005 -v "${HOME}/models:/models:ro" openvino/model_server:latest --rest_port 8005 --model_name OpenVINO/Qwen3-8B-fp16-ov --model_path /models/OpenVINO/Qwen3-8B-fp16-ov
docker run --cpuset-cpus $(lscpu | grep node3 | cut -d: -f2)  -d --rm -p 8006:8006 -v "${HOME}/models:/models:ro" openvino/model_server:latest --rest_port 8006 --model_name OpenVINO/Qwen3-8B-fp16-ov --model_path /models/OpenVINO/Qwen3-8B-fp16-ov
docker run --cpuset-cpus $(lscpu | grep node4 | cut -d: -f2)  -d --rm -p 8007:8007 -v "${HOME}/models:/models:ro" openvino/model_server:latest --rest_port 8007 --model_name OpenVINO/Qwen3-8B-fp16-ov --model_path /models/OpenVINO/Qwen3-8B-fp16-ov
docker run --cpuset-cpus $(lscpu | grep node5 | cut -d: -f2)  -d --rm -p 8008:8008 -v "${HOME}/models:/models:ro" openvino/model_server:latest --rest_port 8008 --model_name OpenVINO/Qwen3-8B-fp16-ov --model_path /models/OpenVINO/Qwen3-8B-fp16-ov
```
Confirm in logs if the containers loaded the models successfully.

### Start Nginx load balancer

The configuration below is a basic example distributing the clients between six started instances.
```
worker_processes 16;
worker_rlimit_nofile 40000;
events {
    worker_connections 10000;
}
stream {
    upstream ovms-cluster {
        least_conn;
        server localhost:8003;
        server localhost:8004;
        server localhost:8005;
        server localhost:8006;
        server localhost:8007;
        server localhost:8008;
    }
    server {
        listen 80;
        proxy_pass ovms-cluster;
    }
}

```
Start the Nginx container with: 
```bash
docker run -v $(pwd)/nginx.conf:/etc/nginx/nginx.conf:ro -d --net=host -p 80:80 nginx
```

### Testing the scalability

Follow the [OpenAI-compatible benchmark guide](../../benchmark/openai/README.md),
targeting the Nginx load balancer at `http://localhost:80` and the served model
`OpenVINO/Qwen3-8B-fp16-ov`. Compare throughput and latency as the
number of server instances and concurrent requests increases.

## Scaling horizontally on a multi GPU host

Throughput scalability on multi GPU systems can be achieved by starting multiple instances assigned to each card. The commands below were executed on a host with 4 Battlemage B580 GPU cards.

### Start the Model Server instances

```bash
ls -1 /dev/dri/
by-path
card0
card1
card2
card3
renderD128
renderD129
renderD130
renderD131
```

For the GPU examples below, prepare the export script and Python dependencies
as described in the [model export guide](../../common/export_models/README.md).

Export the model:
```bash
python export_model.py text_generation --source_model meta-llama/Meta-Llama-3-8B-Instruct --model_name Meta-Llama-3-8B-Instruct_INT4 --weight-format int4 --model_repository_path models --target_device GPU --cache 4
```
Start the Model Server instances:
```bash
docker run --device /dev/dri/renderD128 -d --rm -p 8003:8003 -u 0 -v $(pwd)/models/Meta-Llama-3-8B-Instruct_INT4:/model:ro openvino/model_server:latest-gpu --rest_port 8003 --model_name meta-llama/Meta-Llama-3-8B-Instruct --model_path /model
docker run --device /dev/dri/renderD129 -d --rm -p 8004:8004 -u 0 -v $(pwd)/models/Meta-Llama-3-8B-Instruct_INT4:/model:ro openvino/model_server:latest-gpu --rest_port 8004 --model_name meta-llama/Meta-Llama-3-8B-Instruct --model_path /model
docker run --device /dev/dri/renderD130 -d --rm -p 8005:8005 -u 0 -v $(pwd)/models/Meta-Llama-3-8B-Instruct_INT4:/model:ro openvino/model_server:latest-gpu --rest_port 8005 --model_name meta-llama/Meta-Llama-3-8B-Instruct --model_path /model
docker run --device /dev/dri/renderD131 -d --rm -p 8006:8006 -u 0 -v $(pwd)/models/Meta-Llama-3-8B-Instruct_INT4:/model:ro openvino/model_server:latest-gpu --rest_port 8006 --model_name meta-llama/Meta-Llama-3-8B-Instruct --model_path /model
```
Confirm in logs if the containers loaded the models successfully.

### Start Nginx load balancer

The configuration below is a basic example distributing the clients between two started instances.
```
worker_processes 16;
worker_rlimit_nofile 40000;
events {
    worker_connections 10000;
}
stream {
    upstream ovms-cluster {
        least_conn;
        server localhost:8003;
        server localhost:8004;
        server localhost:8005;
        server localhost:8006;        
    }
    server {
        listen 80;
        proxy_pass ovms-cluster;
    }
}

```
Start the Nginx container with: 
```bash
docker run -v $(pwd)/nginx.conf:/etc/nginx/nginx.conf:ro -d --net=host -p 80:80 nginx
```

### Testing the scalability

Follow the [OpenAI-compatible benchmark guide](../../benchmark/openai/README.md),
targeting the Nginx load balancer at `http://localhost:80` and the served model
`meta-llama/Meta-Llama-3-8B-Instruct`.


## Multi GPU configuration loading models exceeding a single card VRAM

It is possible to load models bigger in size from the single GPU card capacity. 
Below is an example of deploying a 30B-parameter LLM on 2 BMG cards.

### Start the Model Server instances

Pull the pre-exported model into the shared repository. Existing model weights
are reused when already present:
```bash
mkdir -p "${HOME}/models"
docker run --user $(id -u):$(id -g) --rm -v "${HOME}/models:/models:rw" openvino/model_server:latest-gpu --pull --model_repository_path /models --source_model OpenVINO/Muse-Glimmer-30B-int4-ov --task text_generation --target_device HETERO:GPU.0,GPU.1
```

Deploy model:
```bash
docker run --device /dev/dri -d --rm -p 8000:8000 -u 0 -v "${HOME}/models:/models:ro" openvino/model_server:latest-gpu --rest_port 8000 --model_name OpenVINO/Muse-Glimmer-30B-int4-ov --model_path /models/OpenVINO/Muse-Glimmer-30B-int4-ov
```

### Testing the scalability

Follow the [OpenAI-compatible benchmark guide](../../benchmark/openai/README.md),
targeting the server at `http://localhost:8000` and the served model
`OpenVINO/Muse-Glimmer-30B-int4-ov`.

