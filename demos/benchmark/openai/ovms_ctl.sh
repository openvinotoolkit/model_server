#!/bin/bash -x
# Copyright (c) 2023 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Start or stop OVMS in the benchmark container: ovms_ctl.sh start <name> <image|local> [extra args...] | stop
set -euo pipefail

CONTAINER=${CONTAINER:-3cffb23ee3b6}
PORT=${PORT:-5000}
MODEL_DIR=${MODEL_DIR:-/ovms/demos/common/export_models/Qwen3.6-35B-A3B-int4-ov}
MODEL_ROOT=${MODEL_ROOT:-$(cd "$(dirname "$0")/../../common/export_models" && pwd)}
BASELINE_NAME=ovms_scheduler_baseline

stop() {
    docker rm -f "$BASELINE_NAME" >/dev/null 2>&1 || true
    if [[ $(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true) != true ]]; then
        return 0
    fi
    docker exec "$CONTAINER" bash -c 'pkill -f "[b]azel-bin/src/ovms --rest_port" || true'
    for _ in $(seq 1 60); do
        if ! docker exec "$CONTAINER" pgrep -f "[b]azel-bin/src/ovms --rest_port" >/dev/null; then
            return 0
        fi
        sleep 2
    done
    echo "OVMS did not stop" >&2
    return 1
}

start() {
    local name=$1 build=$2
    shift 2
    local common=(--rest_port "$PORT" --model_name qwen --task text_generation --target_device CPU
                  --metrics_enable --metrics_list all_llm --log_level INFO)
    stop
    if [[ $build == local ]]; then
        if [[ $(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true) != true ]]; then
            echo "Build container $CONTAINER is not running" >&2
            return 1
        fi
        docker exec -d "$CONTAINER" bash -c "cd /ovms && export LD_LIBRARY_PATH=/opt/intel/openvino/runtime/lib/intel64:\$LD_LIBRARY_PATH && \
            exec ./bazel-bin/src/ovms ${common[*]} --model_path $MODEL_DIR $* > /tmp/ovms_$name.log 2>&1"
    else
        docker run -d --rm --name "$BASELINE_NAME" -p "127.0.0.1:$PORT:$PORT" \
            -v "$MODEL_ROOT:/ovms/demos/common/export_models:ro" \
            "$build" "${common[@]}" --model_path "$MODEL_DIR" "$@" >/dev/null
    fi
    for i in $(seq 1 180); do
        if [[ $(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' "localhost:$PORT/v2/models/qwen/ready") == 200 ]]; then
            echo "$name ready after $((i * 5))s"
            return 0
        fi
        sleep 5
    done
    echo "$name did not become ready" >&2
    return 1
}

case ${1:-} in
    start) shift; start "$@" ;;
    stop) stop ;;
    *) echo "usage: $0 start <name> <image|local> [args...] | stop" >&2; exit 2 ;;
esac
