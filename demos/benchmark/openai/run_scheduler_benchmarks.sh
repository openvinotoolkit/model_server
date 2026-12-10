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

# Runs each scheduler test as: start OVMS with one configuration, run the load, restart, compare.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-../../../.venv/bin/python}
OUT=${OUT:-results}
# 512-token chunks keep >5k-token prompts split across several scheduler steps (chunked prefill).
BASE=(--cache_size 16 --max_num_batched_tokens 256 --cache_interval_multiplier 8)
SMALL_CACHE=(--cache_size 4 --max_num_batched_tokens 512 --cache_interval_multiplier 8)
BASELINE_IMAGE=${BASELINE_IMAGE:-openvino/model_server:ubuntu26_2027.0-dev}
RELEASE_IMAGE=${RELEASE_IMAGE:-registry.toolbox.iotg.sclab.intel.com/openvino/model_server:priority}
mkdir -p "$OUT"
export no_proxy='*'

bench() {
    if [[ $1 == run ]]; then
        "$PY" scheduler_benchmark.py "$@" --url "http://localhost:${PORT:-5000}"
    else
        "$PY" scheduler_benchmark.py "$@"
    fi
}

shared_prefix() {
    local load=(--clients 8 --rounds 3 --prefix_words 3800 --user_words 30 --max_tokens 32 --pause 3)
    ./ovms_ctl.sh start sp_default "$RELEASE_IMAGE" "${BASE[@]}"
    bench run shared_prefix --label "default" --output "$OUT/shared_prefix_default.json" "${load[@]}"
    ./ovms_ctl.sh start sp_sharing "$RELEASE_IMAGE" "${BASE[@]}" --share_in_flight_prefix true
    bench run shared_prefix --label "share_in_flight_prefix" --output "$OUT/shared_prefix_sharing.json" "${load[@]}"
    bench report "$OUT/shared_prefix_default.json" "$OUT/shared_prefix_sharing.json" | tee "$OUT/shared_prefix.md"
}

lru() {
    local load=(--clients 4 --turns 3 --prefix_words 3800 --user_words 200 --max_tokens 32 --think_time 2)
    ./ovms_ctl.sh start lru_before "$BASELINE_IMAGE" "${SMALL_CACHE[@]}"
    bench run multi_turn --label "GenAI 13841e9 (before)" --output "$OUT/lru_before.json" "${load[@]}"
    ./ovms_ctl.sh start lru_after "$RELEASE_IMAGE" "${SMALL_CACHE[@]}"
    bench run multi_turn --label "GenAI 7866262 (LRU fix)" --output "$OUT/lru_after.json" "${load[@]}"
    bench report "$OUT/lru_before.json" "$OUT/lru_after.json" | tee "$OUT/lru.md"
}

priority() {
    local probe=(--probes 4 --user_words 3800 --max_tokens 48 --pause 2 --require_uncached)
    local load=(--background_clients 2 --background_words 3800 --background_max_tokens 96 --warmup 20)
    ./ovms_ctl.sh start prio_off "$RELEASE_IMAGE" "${BASE[@]}" --enable_prefix_caching false
    bench run priority --label "idle server" --output "$OUT/priority_idle.json" "${probe[@]}" --seed 1
    bench run priority --label "loaded, no priority" --output "$OUT/priority_loaded_default.json" "${probe[@]}" "${load[@]}" --seed 2
    ./ovms_ctl.sh start prio_on "$RELEASE_IMAGE" "${BASE[@]}" --enable_prefix_caching false --priority_scheduling_preemption_mode KEEP_IF_POSSIBLE
    bench run priority --label "loaded, priority on, tier=normal" --output "$OUT/priority_loaded_normal.json" "${probe[@]}" "${load[@]}" --service_tier normal --seed 3
    bench run priority --label "loaded, priority on, tier=fast" --output "$OUT/priority_loaded_fast.json" "${probe[@]}" "${load[@]}" --service_tier fast --seed 4
    bench report "$OUT"/priority_idle.json "$OUT"/priority_loaded_default.json "$OUT"/priority_loaded_normal.json "$OUT"/priority_loaded_fast.json | tee "$OUT/priority.md"
}

priority_retention() {
    local probe=(--user_words 3800 --max_tokens 32)
    local pressure_cache=(--cache_size 2 --max_num_batched_tokens 512 --cache_interval_multiplier 8)
    local load=(--background_clients 2 --background_requests 8 --background_words 3800 --background_max_tokens 32)
    ./ovms_ctl.sh start fast_no_retention_pressure "$RELEASE_IMAGE" "${pressure_cache[@]}" --priority_scheduling_preemption_mode KEEP_IF_POSSIBLE
    bench run priority_cache --label "fast, no retention hint" --output "$OUT/priority_retention_pressure_none.json" "${probe[@]}" "${load[@]}" --service_tier fast
    ./ovms_ctl.sh start normal_retention_pressure "$RELEASE_IMAGE" "${pressure_cache[@]}" --priority_scheduling_preemption_mode KEEP_IF_POSSIBLE
    bench run priority_cache --label "normal, retention TTL 30m" --output "$OUT/priority_retention_pressure_normal.json" "${probe[@]}" "${load[@]}" --service_tier normal --prompt_cache_ttl 30m
    ./ovms_ctl.sh start fast_retention_pressure "$RELEASE_IMAGE" "${pressure_cache[@]}" --priority_scheduling_preemption_mode KEEP_IF_POSSIBLE
    bench run priority_cache --label "fast, retention TTL 30m" --output "$OUT/priority_retention_pressure_fast.json" "${probe[@]}" "${load[@]}" --service_tier fast --prompt_cache_ttl 30m
    bench report "$OUT/priority_retention_pressure_none.json" "$OUT/priority_retention_pressure_normal.json" "$OUT/priority_retention_pressure_fast.json" | tee "$OUT/priority_retention_pressure.md"
}

for test in "${@:-shared_prefix priority priority_retention}"; do
    for t in $test; do "$t"; done
done
./ovms_ctl.sh stop
