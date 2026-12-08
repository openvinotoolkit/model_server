#!/usr/bin/env python3
"""Probe prefill speed and prefix-cache reuse for a chat model served by OVMS."""
import argparse
import json
import time
import urllib.request

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()


def text_of(n_words, seed):
    return " ".join(WORDS[(i * 7 + seed) % len(WORDS)] for i in range(n_words))


def chat(url, messages, max_tokens):
    body = json.dumps({"model": "qwen", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    ttft, usage = None, None
    with urllib.request.urlopen(req) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if ttft is None and event.get("choices") and event["choices"][0]["delta"].get("content"):
                ttft = time.perf_counter() - start
            if event.get("usage"):
                usage = event["usage"]
    return ttft, time.perf_counter() - start, usage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:5000")
    parser.add_argument("--words", type=int, nargs="+", default=[1000, 3000])
    args = parser.parse_args()
    for n_words in args.words:
        system = text_of(n_words, 3)
        for attempt in ("cold", "warm"):
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": f"Question {attempt}: count to five."}]
            ttft, total, usage = chat(args.url, messages, 32)
            print(f"words={n_words} {attempt}: ttft={ttft:.3f}s total={total:.3f}s "
                  f"prompt={usage['prompt_tokens']} cached={usage['prompt_tokens_details']['cached_tokens']} "
                  f"completion={usage['completion_tokens']}")


if __name__ == "__main__":
    main()
