#!/usr/bin/env python3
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
"""Client-side workloads for comparing OVMS continuous-batching scheduler settings.

Each run talks to one already-started server and writes a JSON result; `report` turns
results into comparison tables. Scheduler options are server settings, so only
`service_tier` is varied on the client side.
"""
import argparse
import asyncio
import json
import random
import re
import statistics
import time

import aiohttp

VOCAB = ("river stone cloud amber signal harbor lantern meadow copper falcon granite orbit "
         "willow tundra beacon cipher delta ember fjord glacier horizon island jasmine kernel "
         "lattice monsoon nebula oasis prairie quartz relay summit timber umbra vertex wharf "
         "yonder zephyr anchor bramble canyon dynamo estuary ferrite gazette hollow inlet").split()


def words(n, rng):
    return " ".join(rng.choice(VOCAB) for _ in range(n))


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"mean": None, "p50": None, "p90": None, "min": None, "max": None}
    return {"mean": statistics.fmean(values), "p50": percentile(values, 0.5), "p90": percentile(values, 0.9),
            "min": min(values), "max": max(values)}


async def stream_chat(session, url, messages, max_tokens, service_tier=None, prompt_cache_ttl=None):
    payload = {"model": "qwen", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
               "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"enable_thinking": False}}
    if service_tier:
        payload["service_tier"] = service_tier
    if prompt_cache_ttl:
        payload["prompt_cache_options"] = {"ttl": prompt_cache_ttl}
    start = time.perf_counter()
    ttft, usage, text = None, None, []
    async with session.post(url + "/v1/chat/completions", json=payload) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {await resp.text()}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            choices = event.get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                if ttft is None:
                    ttft = time.perf_counter() - start
                text.append(choices[0]["delta"]["content"])
            if event.get("usage"):
                usage = event["usage"]
    e2e = time.perf_counter() - start
    completion = usage["completion_tokens"]
    cache_details = usage.get("prompt_tokens_details") or {}
    return {"start": start, "ttft": ttft, "e2e": e2e, "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": cache_details.get("cached_tokens", 0),
            "cache_usage_reported": "cached_tokens" in cache_details,
            "completion_tokens": completion,
            "tpot": (e2e - ttft) / (completion - 1) if ttft is not None and completion > 1 else None,
            "text": "".join(text)}


class MetricsSampler:
    """Polls OVMS /metrics for KV-cache utilization and scheduled requests."""

    PATTERN = re.compile(r'^(ovms_kv_cache_utilization_percent|ovms_llm_scheduled_requests)\{[^}]*\}\s+([0-9.eE+-]+)$')

    def __init__(self, session, url, interval):
        self.session, self.url, self.interval = session, url, interval
        self.samples = {"ovms_kv_cache_utilization_percent": [], "ovms_llm_scheduled_requests": []}
        self._task = None

    async def _run(self):
        while True:
            try:
                async with self.session.get(self.url + "/metrics") as resp:
                    for line in (await resp.text()).splitlines():
                        match = self.PATTERN.match(line)
                        if match:
                            self.samples[match.group(1)].append(float(match.group(2)))
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(self.interval)

    def __enter__(self):
        self._task = asyncio.create_task(self._run())
        return self

    def __exit__(self, *exc):
        self._task.cancel()

    def result(self):
        kv = self.samples["ovms_kv_cache_utilization_percent"]
        return {"kv_util_mean": statistics.fmean(kv) if kv else None, "kv_util_max": max(kv) if kv else None,
                "kv_util_p90": percentile(kv, 0.9)}


def hit_rate(records):
    prompt = sum(r["prompt_tokens"] for r in records)
    return sum(r["cached_tokens"] for r in records) / prompt if prompt else None


async def shared_prefix(args, session):
    """Clients arrive together with one long common system message and distinct questions."""
    rng = random.Random(args.seed)
    records, makespans = [], []
    for round_id in range(args.rounds):
        system = f"Session {rng.random():.12f}. Shared tool manifest and instructions: " + words(args.prefix_words, rng)
        questions = [f"Agent {i}: summarize item {words(args.user_words, rng)}" for i in range(args.clients)]
        t0 = time.perf_counter()
        results = await asyncio.gather(*[
            stream_chat(session, args.url, [{"role": "system", "content": system}, {"role": "user", "content": q}],
                        args.max_tokens) for q in questions])
        makespans.append(time.perf_counter() - t0)
        for r in results:
            r.update(round=round_id, rel_start=r["start"] - t0)
        records += results
        await asyncio.sleep(args.pause)
    ttfts = [r["ttft"] for r in records]
    return {"records": records, "ttft": summarize(ttfts), "round_makespan": summarize(makespans),
            "hit_rate": hit_rate(records),
            "computed_prompt_tokens_per_round": sum(r["prompt_tokens"] - r["cached_tokens"] for r in records) / args.rounds}


async def multi_turn(args, session):
    """Concurrent agent conversations; each turn resends the growing history after a think pause."""
    rng = random.Random(args.seed)
    convs = [[{"role": "system", "content": f"Agent {i} {rng.random():.12f} instructions: " + words(args.prefix_words, rng)}]
             for i in range(args.clients)]
    records = []

    async def conversation(i):
        crng = random.Random(args.seed * 1000 + i)
        await asyncio.sleep(crng.uniform(0, args.think_time))
        for turn in range(args.turns):
            convs[i].append({"role": "user", "content": f"Turn {turn} tool output: " + words(args.user_words, crng)})
            r = await stream_chat(session, args.url, convs[i], args.max_tokens)
            r.update(conversation=i, turn=turn)
            records.append(r)
            convs[i].append({"role": "assistant", "content": r["text"]})
            await asyncio.sleep(crng.uniform(0.5 * args.think_time, 1.5 * args.think_time))

    t0 = time.perf_counter()
    await asyncio.gather(*[conversation(i) for i in range(args.clients)])
    later = [r for r in records if r["turn"] > 0]
    return {"records": records, "duration": time.perf_counter() - t0,
            "ttft_turn0": summarize([r["ttft"] for r in records if r["turn"] == 0]),
            "ttft_later_turns": summarize([r["ttft"] for r in later]),
            "missing_ttft": sum(r["ttft"] is None for r in records),
            "hit_rate_later_turns": hit_rate(later),
            "computed_prompt_tokens": sum(r["prompt_tokens"] - r["cached_tokens"] for r in records)}


async def priority(args, session):
    """Short probe requests measured alone or against background clients with long prompts."""
    rng = random.Random(args.seed)
    stop = asyncio.Event()
    background = []
    shared_system = f"Agent system instructions {rng.random():.12f}: " + words(args.prefix_words, rng)

    async def background_client(i):
        crng = random.Random(args.seed * 7919 + i)
        while not stop.is_set():
            messages = [{"role": "user", "content": f"Batch job {i} {crng.random():.12f}: " + words(args.background_words, crng)}]
            try:
                r = await stream_chat(session, args.url, messages, args.background_max_tokens)
            except (aiohttp.ClientError, RuntimeError, asyncio.CancelledError):
                return
            r["end"] = r["start"] + r["e2e"]
            background.append(r)

    tasks = [asyncio.create_task(background_client(i)) for i in range(args.background_clients)]
    if tasks:
        await asyncio.sleep(args.warmup)
    probes = []
    window_start = time.perf_counter()
    for i in range(args.probes):
        if args.reuse_probe_prefix:
            messages = [{"role": "system", "content": shared_system},
                        {"role": "user", "content": f"Interactive probe {i}: " + words(args.user_words, rng)}]
        else:
            messages = [{"role": "user", "content": f"Interactive {rng.random():.12f}: " + words(args.user_words, rng)}]
        probes.append(await stream_chat(session, args.url, messages, args.max_tokens, args.service_tier, args.prompt_cache_ttl))
        await asyncio.sleep(args.pause)
    window_end = time.perf_counter()
    stop.set()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if args.require_uncached:
        measured = probes + background
        if any(not record.get("cache_usage_reported", False) for record in measured):
            raise RuntimeError("Cannot verify priority benchmark: cached token usage was not reported")
        if any(record["cached_tokens"] for record in measured):
            raise RuntimeError("Priority benchmark received cached tokens; disable prefix caching")
    in_window = [r for r in background if window_start <= r["end"] <= window_end]
    return {"records": probes, "service_tier": args.service_tier,
            "probe_ttft": summarize([r["ttft"] for r in probes]),
            "probe_tpot": summarize([r["tpot"] for r in probes if r["tpot"] is not None]),
            "probe_e2e": summarize([r["e2e"] for r in probes]),
            "probe_cache_hit_rate": hit_rate(probes),
            "probe_cached_tokens": sum(r["cached_tokens"] for r in probes),
            "background_completed": len(in_window),
            "background_output_tok_s": sum(r["completion_tokens"] for r in in_window) / (window_end - window_start),
            "background_ttft": summarize([r["ttft"] for r in in_window])}


async def priority_cache_prompt(session, url, target_tokens, rng):
    if target_tokens < 1:
        raise ValueError("priority_cache requires a positive prompt token count")
    prompt_words = words(target_tokens * 2, rng).split()
    low, high = 1, len(prompt_words)
    best_prompt, best_difference = None, None
    while low <= high:
        count = (low + high) // 2
        prompt = " ".join(prompt_words[:count])
        async with session.post(url + "/v1/tokenize", json={"model": "qwen", "text": prompt, "add_special_tokens": False}) as response:
            if response.status != 200:
                raise RuntimeError(f"Tokenization HTTP {response.status}: {await response.text()}")
            tokens = (await response.json()).get("tokens")
        if not isinstance(tokens, list):
            raise RuntimeError("Invalid tokenization response: expected token IDs")
        difference = abs(len(tokens) - target_tokens)
        if best_difference is None or difference < best_difference:
            best_prompt, best_difference = prompt, difference
        if len(tokens) == target_tokens:
            return prompt
        if len(tokens) < target_tokens:
            low = count + 1
        else:
            high = count - 1
    if best_difference > max(1, target_tokens // 100):
        raise RuntimeError(f"Could not generate a prompt close to {target_tokens} tokens")
    return best_prompt


async def priority_cache(args, session):
    if args.background_clients < 1 or args.background_requests < 1:
        raise ValueError("priority_cache requires positive background client and request counts")

    rng = random.Random(args.seed)
    prompt = await priority_cache_prompt(session, args.url, args.prompt_tokens, rng)
    messages = [{"role": "user", "content": prompt}]
    initial = await stream_chat(session, args.url, messages, args.max_tokens, args.service_tier, args.prompt_cache_ttl)

    async def background_client(client_id):
        results = []
        client_rng = random.Random(args.seed * 7919 + client_id)
        for request_id in range(client_id, args.background_requests, args.background_clients):
            background_messages = [{"role": "user", "content":
                                    f"Batch job {request_id} {client_rng.random():.12f}: " +
                                    words(args.background_words, client_rng)}]
            results.append(await stream_chat(session, args.url, background_messages, args.background_max_tokens, "normal"))
        return results

    background = await asyncio.gather(*(background_client(client_id) for client_id in range(args.background_clients)))
    replay = await stream_chat(session, args.url, messages, args.max_tokens, args.service_tier, args.prompt_cache_ttl)
    return {"records": [initial, replay], "service_tier": args.service_tier,
            "initial_ttft": initial["ttft"], "replay_ttft": replay["ttft"],
            "initial_cache_hit_rate": hit_rate([initial]), "replay_cache_hit_rate": hit_rate([replay]),
            "initial_cached_tokens": initial["cached_tokens"], "replay_cached_tokens": replay["cached_tokens"],
            "background_completed": sum(len(results) for results in background),
            "background_prompt_tokens": sum(record["prompt_tokens"] for results in background for record in results)}


SCENARIOS = {"shared_prefix": shared_prefix, "multi_turn": multi_turn, "priority": priority, "priority_cache": priority_cache}


async def run(args):
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        await stream_chat(session, args.url, [{"role": "user", "content": "warm up " + words(8, random.Random(0))}], 4)
        with MetricsSampler(session, args.url, args.metrics_interval) as sampler:
            result = await SCENARIOS[args.scenario](args, session)
        result["server_metrics"] = sampler.result()
    for r in result["records"]:
        r.pop("text", None)
    result.update(scenario=args.scenario, label=args.label, params={k: v for k, v in vars(args).items() if k != "func"})
    with open(args.output, "w") as f:
        json.dump(result, f, indent=1)
    printable = {k: v for k, v in result.items() if k not in ("records", "params")}
    print(json.dumps(printable, indent=1))


def fmt(value, scale=1.0, digits=2, suffix=""):
    return "n/a" if value is None else f"{value * scale:.{digits}f}{suffix}"


def report(args):
    results = []
    for path in args.results:
        with open(path) as result_file:
            results.append(json.load(result_file))
    rows = {
        "shared_prefix": [("TTFT mean [s]", lambda r: fmt(r["ttft"]["mean"])),
                          ("TTFT p50 [s]", lambda r: fmt(r["ttft"]["p50"])),
                          ("TTFT p90 [s]", lambda r: fmt(r["ttft"]["p90"])),
                          ("Round makespan mean [s]", lambda r: fmt(r["round_makespan"]["mean"])),
                          ("Prefix cache hit rate", lambda r: fmt(r["hit_rate"], 100, 1, "%")),
                          ("Prompt tokens computed per round", lambda r: fmt(r["computed_prompt_tokens_per_round"], digits=0)),
                          ("KV cache utilization max", lambda r: fmt(r["server_metrics"]["kv_util_max"], digits=1, suffix="%"))],
        "multi_turn": [("TTFT turn 1 mean [s]", lambda r: fmt(r["ttft_turn0"]["mean"])),
                       ("TTFT turns 2+ mean [s]", lambda r: fmt(r["ttft_later_turns"]["mean"])),
                       ("TTFT turns 2+ p90 [s]", lambda r: fmt(r["ttft_later_turns"]["p90"])),
                       ("TTFT turns 2+ min-max [s]", lambda r: f"{fmt(r['ttft_later_turns']['min'])}-{fmt(r['ttft_later_turns']['max'])}"),
                       ("Requests without visible first token", lambda r: str(r.get("missing_ttft", 0))),
                       ("Prefix cache hit rate turns 2+", lambda r: fmt(r["hit_rate_later_turns"], 100, 1, "%")),
                       ("Prompt tokens computed", lambda r: fmt(r["computed_prompt_tokens"], digits=0)),
                       ("KV cache utilization mean", lambda r: fmt(r["server_metrics"]["kv_util_mean"], digits=1, suffix="%")),
                       ("KV cache utilization max", lambda r: fmt(r["server_metrics"]["kv_util_max"], digits=1, suffix="%")),
                       ("Workload duration [s]", lambda r: fmt(r["duration"], digits=1))],
        "priority_cache": [("Prompt service_tier", lambda r: r["service_tier"] or "(none)"),
                           ("Prompt cache TTL", lambda r: r["params"].get("prompt_cache_ttl") or "none"),
                   ("Initial TTFT [s]", lambda r: fmt(r["initial_ttft"])),
                   ("Replay TTFT [s]", lambda r: fmt(r["replay_ttft"])),
                   ("Initial cache hit rate", lambda r: fmt(r["initial_cache_hit_rate"], 100, 1, "%")),
                   ("Replay cache hit rate", lambda r: fmt(r["replay_cache_hit_rate"], 100, 1, "%")),
                   ("Initial cached tokens", lambda r: str(r["initial_cached_tokens"])),
                   ("Replay cached tokens", lambda r: str(r["replay_cached_tokens"])),
                   ("Background requests completed", lambda r: str(r["background_completed"])),
                   ("Background prompt tokens", lambda r: str(r["background_prompt_tokens"])),
                   ("KV cache utilization max", lambda r: fmt(r["server_metrics"]["kv_util_max"], digits=1, suffix="%"))],
        "priority": [("Probe service_tier", lambda r: r["service_tier"] or "(none)"),
                 ("Prompt cache TTL", lambda r: r["params"].get("prompt_cache_ttl") or "none"),
                     ("Probe TTFT mean [s]", lambda r: fmt(r["probe_ttft"]["mean"])),
                     ("Probe TTFT p90 [s]", lambda r: fmt(r["probe_ttft"]["p90"])),
                 ("Probe prefix-cache hit rate", lambda r: fmt(r["probe_cache_hit_rate"], 100, 1, "%")),
                 ("Probe cached prompt tokens", lambda r: str(r["probe_cached_tokens"])),
                     ("Probe TPOT mean [ms]", lambda r: fmt(r["probe_tpot"]["mean"], 1000, 1)),
                     ("Probe end-to-end mean [s]", lambda r: fmt(r["probe_e2e"]["mean"])),
                     ("Background requests completed", lambda r: str(r["background_completed"])),
                     ("Background output [tok/s]", lambda r: fmt(r["background_output_tok_s"], digits=1)),
                     ("Background TTFT mean [s]", lambda r: fmt(r["background_ttft"]["mean"]))],
    }[results[0]["scenario"]]
    print("| Metric | " + " | ".join(r["label"] for r in results) + " |")
    print("|---|" + "---|" * len(results))
    mean_prompt = lambda r: fmt(statistics.fmean(x["prompt_tokens"] for x in r["records"]), digits=0)
    print("| Mean prompt tokens | " + " | ".join(mean_prompt(r) for r in results) + " |")
    for name, getter in rows:
        print(f"| {name} | " + " | ".join(getter(r) for r in results) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("scenario", choices=SCENARIOS)
    run_parser.add_argument("--url", default="http://localhost:5000")
    run_parser.add_argument("--label", required=True)
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--seed", type=int, default=1)
    run_parser.add_argument("--clients", type=int, default=8)
    run_parser.add_argument("--rounds", type=int, default=3)
    run_parser.add_argument("--turns", type=int, default=4)
    run_parser.add_argument("--prefix_words", type=int, default=2000)
    run_parser.add_argument("--user_words", type=int, default=40)
    run_parser.add_argument("--max_tokens", type=int, default=32)
    run_parser.add_argument("--think_time", type=float, default=2.0)
    run_parser.add_argument("--pause", type=float, default=2.0)
    run_parser.add_argument("--service_tier", choices=["normal", "fast"])
    run_parser.add_argument("--prompt_cache_ttl")
    run_parser.add_argument("--reuse_probe_prefix", action="store_true")
    run_parser.add_argument("--require_uncached", action="store_true")
    run_parser.add_argument("--probes", type=int, default=8)
    run_parser.add_argument("--background_clients", type=int, default=0)
    run_parser.add_argument("--prompt_tokens", type=int, default=5000)
    run_parser.add_argument("--background_requests", type=int, default=16)
    run_parser.add_argument("--background_words", type=int, default=1500)
    run_parser.add_argument("--background_max_tokens", type=int, default=128)
    run_parser.add_argument("--warmup", type=float, default=30.0)
    run_parser.add_argument("--metrics_interval", type=float, default=0.5)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("results", nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args))
    else:
        report(args)


if __name__ == "__main__":
    main()
