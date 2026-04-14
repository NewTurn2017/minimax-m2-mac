#!/usr/bin/env python3
"""bench.py — measure PP/TG tok/s, TTFT, peak RSS for a running llama-server.

Reads a prompt from a file, streams chat/completions, and times TTFT
(first SSE chunk) vs total. Polls llama-server RSS in a background thread.
Writes one JSON line per (prompt, run) and an aggregated summary.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import urllib.request
import urllib.error


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"missing env: {name}")
    return v


def get_server_pid(host: str, port: str) -> int | None:
    """Find the llama-server PID listening on (host, port)."""
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"],
            stderr=subprocess.DEVNULL,
        ).decode()
    except subprocess.CalledProcessError:
        return None
    for line in out.splitlines():
        if line.startswith("p"):
            return int(line[1:])
    return None


class RSSPoller(threading.Thread):
    def __init__(self, pid: int, interval: float = 0.25):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.peak_kb = 0
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["ps", "-o", "rss=", "-p", str(self.pid)],
                    stderr=subprocess.DEVNULL,
                ).decode().strip()
                if out:
                    self.peak_kb = max(self.peak_kb, int(out))
            except subprocess.CalledProcessError:
                break
            time.sleep(self.interval)

    def stop(self) -> None:
        self._stop.set()


def stream_one(host: str, port: str, model: str, prompt: str,
               max_tokens: int, sampling: dict) -> dict:
    """One streaming chat call. Returns dict of measurements."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        **sampling,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    ttft: float | None = None
    completion_tokens = 0
    prompt_tokens = 0

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ttft is None and obj.get("choices"):
                delta = obj["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    ttft = time.perf_counter() - start
            usage = obj.get("usage")
            if usage:
                completion_tokens = usage.get("completion_tokens", completion_tokens)
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)

    total = time.perf_counter() - start
    if ttft is None:
        ttft = total

    return {
        "ttft_s": round(ttft, 4),
        "total_s": round(total, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "pp_tokps": round(prompt_tokens / max(ttft, 1e-3), 2),
        "tg_tokps": round(completion_tokens / max(total - ttft, 1e-3), 2),
    }


def median(samples: list[dict], key: str) -> float:
    return round(statistics.median(s[key] for s in samples), 2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    host = env("LLAMA_HOST")
    port = env("LLAMA_PORT")
    model = env("ALIAS")
    repo_root = Path(env("REPO_ROOT", os.getcwd()))
    sampling = {
        "temperature": float(env("TEMP")),
        "top_p": float(env("TOP_P")),
        "top_k": int(env("TOP_K")),
        "min_p": float(env("MIN_P")),
    }

    long_prompt = (repo_root / "scripts/bench/prompts/long.txt").read_text()
    short_prompt = (repo_root / "scripts/bench/prompts/short.txt").read_text()

    pid = get_server_pid(host, port)
    if pid is None:
        sys.exit(f"no llama-server listening on {host}:{port}. run 'make up' first.")

    poller = RSSPoller(pid)
    poller.start()

    runs: dict[str, list[dict]] = {"long_prompt": [], "short_chat": []}
    t0 = time.time()
    try:
        for prompt_name, prompt in [("long_prompt", long_prompt),
                                    ("short_chat", short_prompt)]:
            for r in range(args.runs):
                print(f"  {prompt_name} run {r+1}/{args.runs}…", flush=True)
                runs[prompt_name].append(
                    stream_one(host, port, model, prompt, args.max_tokens, sampling)
                )
    finally:
        poller.stop()
        poller.join(timeout=2)

    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "host": "Apple M5 Max / 128GB",
        "model": model,
        "quant": env("MODEL_QUANT"),
        "ctx": int(env("CTX")),
        "kv": f"{env('KV_TYPE_K')}/{env('KV_TYPE_V')}",
        "llama_cpp_commit": subprocess.check_output(
            ["git", "-C", str(repo_root / "third_party/llama.cpp"),
             "rev-parse", "--short", "HEAD"]
        ).decode().strip(),
        "wall_seconds": round(time.time() - t0, 2),
        "peak_rss_gb": round(poller.peak_kb / (1024 * 1024), 2),
        "long_prompt": {
            "pp_tokps": median(runs["long_prompt"], "pp_tokps"),
            "tg_tokps": median(runs["long_prompt"], "tg_tokps"),
            "ttft_ms": int(median(runs["long_prompt"], "ttft_s") * 1000),
            "runs": runs["long_prompt"],
        },
        "short_chat": {
            "pp_tokps": median(runs["short_chat"], "pp_tokps"),
            "tg_tokps": median(runs["short_chat"], "tg_tokps"),
            "ttft_ms": int(median(runs["short_chat"], "ttft_s") * 1000),
            "runs": runs["short_chat"],
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
