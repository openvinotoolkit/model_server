#
# Copyright (c) 2026 Intel Corporation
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

import math
import time
from typing import Optional

import requests
from prometheus_client.parser import text_string_to_metric_families

from tests.functional.object_model.test_environment import TestEnvironment


class MetricsSnapshot:

    def __init__(self, text: str, **labels: str):
        self.timestamp = time.monotonic()
        self._samples = {}
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                if not labels.items() <= sample.labels.items():
                    continue
                self._samples.setdefault(sample.name, []).append(sample)
                # Prometheus adds _total to counters exposed by OVMS without the suffix.
                if family.type == "counter" and sample.name == f"{family.name}_total":
                    self._samples.setdefault(family.name, []).append(sample)

    def value(self, metric: str, **labels: str) -> Optional[float]:
        values = [s.value for s in self._samples.get(metric, ()) if labels.items() <= s.labels.items()]
        if len(values) > 1:
            raise ValueError(f"Ambiguous {metric} series for {labels}")
        if not values or not math.isfinite(values[0]):
            return None
        return values[0]

    def increase(self, before: Optional["MetricsSnapshot"], metric: str, **labels: str) -> Optional[float]:
        start = before.value(metric, **labels) if before is not None else None
        end = self.value(metric, **labels)
        if start is None or end is None or end < start:
            return None
        return end - start

    def histogram_mean(self, before: "MetricsSnapshot", metric: str, **labels: str) -> Optional[float]:
        count = self.increase(before, f"{metric}_count", **labels)
        total = self.increase(before, f"{metric}_sum", **labels)
        return total / count if count and total is not None else None


class OvmsMetricsClient:

    def __init__(self, port: int, host: Optional[str] = None, timeout: float = 5):
        host = host or TestEnvironment.get_server_address()
        # Avoid waiting for a refused IPv6 connection on Windows.
        host = "127.0.0.1" if host == "localhost" else host
        self.url = f"http://{host}:{port}/metrics"
        self.timeout = timeout

    def snapshot(self, **labels: str) -> MetricsSnapshot:
        response = requests.get(self.url, timeout=self.timeout)
        response.raise_for_status()
        return MetricsSnapshot(response.text, **labels)
