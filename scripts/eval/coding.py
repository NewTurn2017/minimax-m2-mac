#!/usr/bin/env python3
"""coding.py — run 10 hand-curated coding tasks against llama-server.

For each task: send prompt, save response as solution.py in a tmpdir,
run the verifier in a subprocess with PYTHONPATH=tmpdir. Pass = exit 0.
Aggregates pass/fail and writes results/eval/coding-YYYY-MM-DD.json.

SECURITY MODEL: This script EXECUTES arbitrary Python written by the model
under the current user's UID. Subprocess env is scrubbed to a minimal
allow-list (PATH/HOME/LANG/LC_ALL/PYTHONPATH) to limit credential exposure,
but there is NO sandbox. Only run against a model you trust on a
single-user dev machine. Do NOT wire into CI without a real sandbox
(bwrap / firejail / docker run --rm --network=none).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import urllib.request


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"missing env: {name}")
    return v


def strip_fences(text: str) -> str:
    """Remove optional ```python ... ``` fences. Models often add them despite the prompt."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def call_model(host: str, port: str, model: str, prompt: str,
               sampling: dict, timeout: int = 180) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        **sampling,
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode())
    return obj["choices"][0]["message"]["content"]


def run_task(task: dict, host: str, port: str, model: str, sampling: dict) -> dict:
    raw = call_model(host, port, model, task["prompt"], sampling)
    code = strip_fences(raw)
    if not code.strip():
        return {
            "id": task["id"],
            "passed": False,
            "stderr": "model returned empty response",
            "raw_response_head": raw[:200],
        }
    with tempfile.TemporaryDirectory() as td:
        sol_path = Path(td) / "solution.py"
        sol_path.write_text(code)
        safe_env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL") if k in os.environ}
        safe_env["PYTHONPATH"] = td
        proc = subprocess.run(
            [sys.executable, "-c", task["verifier"]],
            cwd=td,
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    return {
        "id": task["id"],
        "passed": proc.returncode == 0,
        "stderr": proc.stderr.strip()[-500:] if proc.returncode != 0 else "",
        "raw_response_head": raw[:200],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path,
                        default=Path("scripts/eval/coding"))
    args = parser.parse_args()

    host = env("LLAMA_HOST")
    port = env("LLAMA_PORT")
    model = env("ALIAS")
    sampling = {
        "temperature": float(env("TEMP")),
        "top_p": float(env("TOP_P")),
        "top_k": int(env("TOP_K")),
        "min_p": float(env("MIN_P")),
    }

    task_files = sorted(args.tasks_dir.glob("*.json"))
    if not task_files:
        sys.exit(f"no tasks found in {args.tasks_dir}")

    try:
        urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=5).read()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"llama-server not reachable on {host}:{port}: {e}. run 'make up' first.")

    results = []
    t0 = time.time()
    for tf in task_files:
        task = json.loads(tf.read_text())
        print(f"  {task['id']}…", end=" ", flush=True)
        try:
            r = run_task(task, host, port, model, sampling)
        except Exception as e:  # noqa: BLE001
            r = {"id": task["id"], "passed": False,
                 "stderr": f"runner exception: {e}", "raw_response_head": ""}
        print("PASS" if r["passed"] else "FAIL")
        results.append(r)

    passed = sum(1 for r in results if r["passed"])
    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "model": model,
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 3),
        "wall_seconds": round(time.time() - t0, 2),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\n  {passed}/{len(results)} passed → {args.out}")
    return 0 if passed >= 7 else 1


if __name__ == "__main__":
    raise SystemExit(main())
