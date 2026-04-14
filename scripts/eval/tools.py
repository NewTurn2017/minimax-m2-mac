#!/usr/bin/env python3
"""tools.py — measure tool-calling success rate of llama-server.

5 cases × 3 trials = 15 trials. Each trial scored on 4 conditions:
(1) tool_calls present, (2) function name correct,
(3) arguments parse as JSON, (4) argument values match prompt intent.

SECURITY MODEL: Read-only HTTP probe, no code execution. Safe.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["c", "f"], "default": "c"},
            },
            "required": ["city"],
        },
    },
}

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for a query string.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}

CREATE_USER_TOOL = {
    "type": "function",
    "function": {
        "name": "create_user",
        "description": "Create a user with profile.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string"},
                "profile": {
                    "type": "object",
                    "properties": {
                        "age": {"type": "integer"},
                        "country": {"type": "string"},
                    },
                    "required": ["age", "country"],
                },
            },
            "required": ["name", "email", "profile"],
        },
    },
}


def case_single() -> dict:
    return {
        "id": "single_call",
        "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content": "What's the weather in Tokyo right now?"}],
        "expect_name": "get_weather",
        "expect_args_check": lambda a: isinstance(a.get("city"), str) and "tokyo" in a["city"].lower(),
    }


def case_required_optional() -> dict:
    return {
        "id": "required_plus_optional",
        "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content": "Get the weather in Paris in fahrenheit."}],
        "expect_name": "get_weather",
        "expect_args_check": lambda a: a.get("city", "").lower().startswith("paris") and a.get("unit") == "f",
    }


def case_search() -> dict:
    return {
        "id": "search_query",
        "tools": [SEARCH_TOOL],
        "messages": [{"role": "user", "content": "Search the web for the latest news about MiniMax-M2."}],
        "expect_name": "web_search",
        "expect_args_check": lambda a: isinstance(a.get("query"), str) and "minimax" in a["query"].lower(),
    }


def case_refusal() -> dict:
    return {
        "id": "refusal_no_tool_needed",
        "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content": "What is 2 + 2? Just answer in plain text. Do not use any tool."}],
        "expect_name": None,  # no tool call expected
        "expect_args_check": None,
    }


def case_nested() -> dict:
    return {
        "id": "nested_object_args",
        "tools": [CREATE_USER_TOOL],
        "messages": [{"role": "user",
                      "content": "Create a user named Alice Kim, email alice@example.com, age 30, country South Korea."}],
        "expect_name": "create_user",
        "expect_args_check": lambda a: (
            a.get("name", "").lower().startswith("alice")
            and "@" in a.get("email", "")
            and isinstance(a.get("profile"), dict)
            and a["profile"].get("age") == 30
            and "korea" in str(a["profile"].get("country", "")).lower()
        ),
    }


CASES = [case_single(), case_required_optional(), case_search(), case_refusal(), case_nested()]


def score_trial(case: dict, completion) -> dict:
    msg = completion.choices[0].message
    tool_calls = getattr(msg, "tool_calls", None) or []
    expected_no_tool = case["expect_name"] is None

    if expected_no_tool:
        # Refusal case: pass iff no tool was called and there is text content
        passed = (not tool_calls) and bool((msg.content or "").strip())
        return {"passed": passed, "tool_calls": len(tool_calls),
                "reason": "" if passed else "expected text-only response"}

    if not tool_calls:
        return {"passed": False, "tool_calls": 0, "reason": "no tool_calls"}

    tc = tool_calls[0]
    name = tc.function.name
    if name != case["expect_name"]:
        return {"passed": False, "tool_calls": len(tool_calls),
                "reason": f"wrong name: {name}"}

    try:
        args = json.loads(tc.function.arguments)
    except (json.JSONDecodeError, TypeError) as e:
        return {"passed": False, "tool_calls": len(tool_calls),
                "reason": f"args not JSON: {e}"}

    if not case["expect_args_check"](args):
        return {"passed": False, "tool_calls": len(tool_calls),
                "reason": f"args mismatch: {args}"}

    return {"passed": True, "tool_calls": len(tool_calls), "reason": ""}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    host = os.environ["LLAMA_HOST"]
    port = os.environ["LLAMA_PORT"]
    model = os.environ["ALIAS"]
    client = OpenAI(
        base_url=f"http://{host}:{port}/v1",
        api_key="sk-no-key-required",
        timeout=60.0,
    )

    results = []
    t0 = time.time()
    for case in CASES:
        for trial in range(args.trials):
            print(f"  {case['id']} trial {trial+1}/{args.trials}…", end=" ", flush=True)
            try:
                completion = client.chat.completions.create(
                    model=model,
                    messages=case["messages"],
                    tools=case["tools"],
                    temperature=float(os.environ["TEMP"]),
                    top_p=float(os.environ["TOP_P"]),
                    max_tokens=256,
                )
                r = score_trial(case, completion)
            except Exception as e:  # noqa: BLE001
                r = {"passed": False, "tool_calls": 0, "reason": f"exception: {e}"}
            r["case"] = case["id"]
            r["trial"] = trial + 1
            print("PASS" if r["passed"] else f"FAIL ({r['reason']})")
            results.append(r)

    passed = sum(1 for r in results if r["passed"])
    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "model": model,
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 3),
        "wall_seconds": round(time.time() - t0, 2),
        "trials": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\n  {passed}/{len(results)} passed → {args.out}")
    return 0 if passed >= 12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
