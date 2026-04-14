# MiniMax-M2.7 on Apple M5 Max 128 GB — Design Spec

**Date:** 2026-04-14
**Status:** Draft → awaiting user approval
**Target hardware:** MacBook Pro, Apple M5 Max, 128 GB unified memory, 3.1 TB free SSD
**Repo:** `~/dev/lab/unsloth`

---

## 1. Goal

Stand up a reproducible, well-tuned local serving stack for **MiniMax-M2.7** on a single Apple Silicon workstation, optimized for use as the backend of CLI coding agents (Claude Code / opencode / aider). "Optimized" here means: largest practical context window for agent workflows, accuracy-preserving quantization, idempotent install/run/teardown, and a baseline benchmark + correctness check captured in-repo.

## 2. Decisions (locked)

| Area | Decision | Rationale |
|---|---|---|
| Primary use case | Agentic coding workstation | User selected `A` |
| Client(s) | CLI coding agents (Claude Code / opencode / aider) via OpenAI-compatible HTTP | User selected `A` |
| Runtime | `llama.cpp` built from source with Metal backend | Official Unsloth route, dynamic-quant compatible, mature tool-calling |
| Model | `unsloth/MiniMax-M2.7-GGUF`, quant `UD-IQ4_XS` (≈ 108 GB) | Unsloth Dynamic 2.0; best size/accuracy tradeoff per Unsloth docs and Benjamin Marie's M2.5 third-party benchmark |
| Context length | 65 536 (64 K) | Sweet spot for coding-agent turns (system + tools + 3–5 files + history) |
| KV cache type | `q8_0` for both K and V | ~50% memory vs FP16, perplexity impact negligible per public measurements |
| Concurrency | `--parallel 1` | CLI agents are serial; gives the full KV pool to one session |
| Lifecycle | Manual `m27-up` / `m27-down` via Makefile + tmux | 108 GB residency too heavy to leave running 24/7 alongside other dev work |
| Server | `llama-server` in detached tmux session, foreground process inside | No launchd daemon needed; clean stdout/stderr capture via `tmux capture-pane` |
| Bind | `127.0.0.1:8765` | Loopback only, port unlikely to clash |
| Validation scope | Smoke test + bench + mini code eval + tool-calling success rate | User selected `D` |
| Repo organization | Makefile-driven (`make install / pull-model / up / down / status / smoke / bench / eval`) | User selected option `1` |

### Non-decisions / explicitly out of scope

- **MLX runtime.** Not pursued. `mlx-community` may not have an M2.7 build, and even if it did, dynamic-quant accuracy advantage is GGUF-only. Revisit only if observed `tg_tok/s` falls below acceptance threshold and llama.cpp tuning is exhausted.
- **Multi-model serving.** Single model only. No router, no fallback model.
- **External network exposure / multi-machine.** Loopback only.
- **Fine-tuning.** Inference only; this repo does not train.
- **Quant comparison sweep.** Only one quant (`UD-IQ4_XS`) is benchmarked in this iteration. The Makefile targets are written so adding another quant later is a `configs/m27.env` edit + re-run, not a structural change.
- **Always-on daemon (launchd).** Explicitly chosen against — see lifecycle decision.
- **CUDA.** N/A on Apple Silicon. The `install.sh` carries an inline guard comment about the CUDA 13.2 issue noted in Unsloth docs, in case the repo is cloned to another machine.

## 3. Memory budget (M5 Max / 128 GB)

| Item | Estimate |
|---|---|
| Model file (`UD-IQ4_XS`, mmap'd) | 108 GB |
| 64 K context, KV `q8_0/q8_0` | ~4 GB (estimate; verified by `make bench` peak RSS) |
| Compute / activation buffers, Metal heaps | ~2 GB |
| llama-server process overhead | ~0.5 GB |
| **Total llama-server peak RSS (target)** | **≤ 120 GB** |
| macOS + WindowServer + Finder + Terminal | ~6 GB |
| Headroom for browser, editor, small tools | ~2 GB |

This budget assumes the user does **not** run heavy concurrent workloads (Docker, Xcode build, video editing) while `m27-up` is active. The lifecycle design (manual up/down) explicitly accommodates that constraint.

## 4. Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                  M5 Max / 128 GB unified memory                   │
│                                                                  │
│   ┌──────────────────┐         ┌────────────────────────────┐    │
│   │ Coding agent     │ HTTP    │  llama-server              │    │
│   │ (Claude Code /   │────────▶│  (foreground in tmux       │    │
│   │  opencode /      │ :8765   │   session "m27")           │    │
│   │  aider)          │ /v1     │                            │    │
│   └──────────────────┘         │  --model UD-IQ4_XS (108GB) │    │
│                                │  -c 65536  -ctk q8_0       │    │
│                                │  -ctv q8_0  --jinja        │    │
│                                │  Metal backend             │    │
│                                │  -ngl 999  --parallel 1    │    │
│                                └────────────┬───────────────┘    │
│                                             │ mmap               │
│                                             ▼                    │
│                                  ┌────────────────────────┐      │
│                                  │ ~/.cache/huggingface/  │      │
│                                  │ hub/  (4 GGUF shards)  │      │
│                                  └────────────────────────┘      │
└──────────────────────────────────────────────────────────────────┘
```

### Key architectural decisions

1. **Single process, serial.** `--parallel 1` so the entire KV pool serves one session at full 64 K.
2. **tmux for "background without daemon".** `tmux new -d -s m27 'llama-server …'` keeps the server alive after the spawning shell exits, without launchd. `tmux capture-pane -pt m27 -S -200` gives `make logs` for free.
3. **Fixed loopback port 8765.** Never `0.0.0.0`. Avoids 8000/8080 collisions.
4. **Full Metal offload (`-ngl 999`).** On unified memory there is no host↔device copy cost, so pushing all layers to GPU is unambiguously correct.
5. **mmap on by default.** OS page cache manages residency. No `--no-mmap`.

## 5. Repo layout

```
unsloth/
├── Makefile                    # Single source of truth (entry points)
├── README.md                   # 5-minute getting-started
├── .gitignore                  # .firecrawl/, models/, *.log, .env.local
├── configs/
│   └── m27.env                 # All tunables (model, ctx, KV, port, ngl, threads)
├── scripts/
│   ├── install.sh              # brew deps + llama.cpp source build (Metal)
│   ├── pull-model.sh           # hf CLI download of UD-IQ4_XS shards
│   ├── up.sh                   # tmux + llama-server start
│   ├── down.sh                 # tmux session kill
│   ├── status.sh               # port listen + /v1/models healthcheck
│   ├── smoke.sh                # short prompt → response + tok/s
│   ├── bench.sh                # PP/TG tok/s + TTFT + peak RSS
│   ├── eval-coding.sh          # mini code eval + tool-calling success
│   └── doctor.sh               # environment preflight
├── third_party/
│   └── llama.cpp/              # git submodule, pinned commit; build/ ignored
├── results/
│   ├── smoke/                  # smoke-YYYY-MM-DD.txt
│   ├── bench/                  # bench-YYYY-MM-DD.json
│   └── eval/                   # coding-YYYY-MM-DD.json, tools-YYYY-MM-DD.json
├── docs/
│   └── superpowers/specs/      # this design + future plan
└── tasks/
    ├── todo.md                 # per global CLAUDE.md
    └── lessons.md              # per global CLAUDE.md
```

### Component responsibilities (one file = one purpose)

- **`Makefile`** — thin dispatcher. Each target is 1–3 lines and delegates to `scripts/*.sh`. `make help` is auto-generated from `## ` doc comments.
- **`configs/m27.env`** — every parameter the system depends on. Scripts begin with `source configs/m27.env`. Changing a value + `make restart` is the only intended way to retune.
- **`scripts/*.sh`** — `set -euo pipefail`, idempotent, single-purpose. Each prints a one-line "what failed + what to try" hint on non-zero exit.
- **`third_party/llama.cpp`** — submodule pinned to a known-good commit (recorded in `m27.env` as a comment for traceability). Source build chosen over `brew install llama.cpp` to control build flags and lock the version.
- **`results/`** — committed to git so cross-machine and cross-time comparisons are diff-able. Logs (large, noisy) go to `*.log` and are gitignored.

### Dependency flow

```
Makefile ──▶ scripts/*.sh ──▶ configs/m27.env  (source)
                          ──▶ third_party/llama.cpp/build/bin/llama-*
                          ──▶ ~/.cache/huggingface/hub  (mmap)
```

## 6. Configuration (`configs/m27.env`)

```bash
# ── Model ───────────────────────────────────────────────────────
MODEL_REPO="unsloth/MiniMax-M2.7-GGUF"
MODEL_QUANT="UD-IQ4_XS"
MODEL_FIRST_SHARD="MiniMax-M2.7-UD-IQ4_XS-00001-of-00004.gguf"
MODEL_DIR="${HOME}/.cache/huggingface/hub/models--unsloth--MiniMax-M2.7-GGUF"

# ── Serving ─────────────────────────────────────────────────────
HOST="127.0.0.1"
PORT="8765"
TMUX_SESSION="m27"
ALIAS="unsloth/MiniMax-M2.7"      # the `model` field clients see

# ── Context / KV ────────────────────────────────────────────────
CTX="65536"
KV_TYPE_K="q8_0"
KV_TYPE_V="q8_0"
PARALLEL="1"

# ── Metal / threads ─────────────────────────────────────────────
NGL="999"
THREADS="10"                       # auto-detected by install.sh from
THREADS_BATCH="10"                 #   sysctl hw.perflevel0.physicalcpu
BATCH_SIZE="2048"
UBATCH_SIZE="512"

# ── Sampling (Unsloth/MiniMax recommended) ──────────────────────
TEMP="1.0"
TOP_P="0.95"
TOP_K="40"
MIN_P="0.01"

# ── Paths ───────────────────────────────────────────────────────
LLAMA_DIR="${PWD}/third_party/llama.cpp"
LLAMA_SERVER="${LLAMA_DIR}/build/bin/llama-server"
LOG_DIR="${PWD}/results"
```

### Non-obvious choices

- **`THREADS=10`** is a placeholder default. `install.sh` runs `sysctl hw.perflevel0.physicalcpu` on first install and rewrites this line to the actual P-core count (with `.env.bak` backup), so the literal value here only matters if auto-detection is skipped.
- **`BATCH_SIZE=2048` / `UBATCH_SIZE=512`** — coding agents push large prompts each turn; PP throughput dominates TTFT. Cost is a few hundred MB.
- **`MIN_P=0.01`** — matches Unsloth's llama-server example; trims tail noise.
- **`HOST=127.0.0.1` (never `0.0.0.0`)** — explicit loopback. No accidental LAN exposure.
- **`ALIAS`** — clients hard-code `model="unsloth/MiniMax-M2.7"`. Swapping quants later requires zero client changes.
- **Sampling defaults baked into the server.** Clients that don't send sampling params get the recommended values. Clients that do will override, as expected.

## 7. Makefile targets

```
help          List targets (auto-generated)
install       brew deps + llama.cpp Metal build (idempotent)
pull-model    Download UD-IQ4_XS GGUF shards (resume-safe)
up            Start llama-server in tmux session "m27"
down          Kill tmux session "m27"
restart       down + up (use after editing configs/m27.env)
status        Check :8765 listen + /v1/models 200
logs          tmux capture-pane (last 200 lines)
smoke         Short prompt → response + tok/s
bench         PP/TG/TTFT/RSS to results/bench/
eval          Code mini-eval + tool-calling success rate
doctor        Preflight: brew, xcode-select, disk, RAM, build, model shards
clean         Remove llama.cpp build artifacts (model NOT touched)
```

### Lifecycle state machine

```
[stopped] ──make up──▶ [loading model, ~30–60s] ──▶ [serving on :8765]
   ▲                                                       │
   └────────────────────── make down ─────────────────────┘
```

- `up.sh` is idempotent: if `:8765` is already responding, it prints "already running" and exits 0.
- `down.sh` is idempotent: missing tmux session → exit 0 silently.

### Optional zsh thin wrapper (`~/.zshrc`)

```bash
alias m27-up='make -C ~/dev/lab/unsloth up'
alias m27-down='make -C ~/dev/lab/unsloth down'
alias m27-status='make -C ~/dev/lab/unsloth status'
```

## 8. Validation strategy

Three tiers, each answering a distinct question.

### 8.1 `make smoke` — "Is it alive?"

- One `curl` to `/v1/chat/completions`, prompt: *"Write a Python function that returns the n-th Fibonacci number. Return only code."*
- Pass conditions: HTTP 200, response contains `def `, `completion_tokens > 20`, generation throughput **≥ 15 tok/s**.
- Output: response text + one-line `tg_tok/s` summary on stdout, plus `results/smoke/smoke-YYYY-MM-DD.txt`.

### 8.2 `make bench` — "What does my box actually do?"

Captures one baseline snapshot per run to `results/bench/bench-YYYY-MM-DD.json`.

| Metric | Method |
|---|---|
| **PP tok/s** (prompt processing) | 8 K-token prompt; `prompt_tokens / TTFT` |
| **TG tok/s** (token generation) | `completion_tokens / (total_seconds − ttft_seconds)` |
| **TTFT** | First SSE chunk wall-clock with `stream=true` |
| **Peak RSS** | Polling thread runs `ps -o rss= -p <pid>` at 1 Hz; record max |
| **Model load time** | `up.sh` polls `/v1/models` until 200 |

- **Two prompts, three runs each, median reported.** Prompts: one long coding-shaped (~8 K tokens), one short chat. Both committed to `scripts/bench/prompts/` so reruns are byte-identical.
- **Acceptance thresholds (M5 Max 128 GB):** `PP ≥ 200 tok/s`, `TG ≥ 15 tok/s`, `peak_rss ≤ 120 GB`, `load_seconds ≤ 60`.
- **Output schema (example):**
  ```json
  {
    "date": "2026-04-14",
    "host": "Apple M5 Max / 128GB",
    "model": "MiniMax-M2.7",
    "quant": "UD-IQ4_XS",
    "ctx": 65536,
    "kv": "q8_0/q8_0",
    "llama_cpp_commit": "abc1234",
    "load_seconds": 41,
    "peak_rss_gb": 112.3,
    "long_prompt": {"pp_tokps": 240, "tg_tokps": 18.4, "ttft_ms": 2700},
    "short_chat":  {"pp_tokps": 380, "tg_tokps": 19.1, "ttft_ms":  410}
  }
  ```

### 8.3 `make eval` — "Can the coding agent trust it?"

**(a) Code accuracy mini-eval — 10 hand-curated tasks**

- Tasks live in `scripts/eval/coding/*.json`, each pairing a prompt with a verifier (e.g., a pytest one-liner that imports the model's response).
- Curated to look like real agent turns ("find and fix this bug", "implement to satisfy this signature", "make this test pass") — *not* HumanEval. Curated tasks are the right shape for our use case and don't pull in a 10 MB external dataset.
- Scoring: write each response to a temp file, run the verifier, record pass/fail.
- Output: `results/eval/coding-YYYY-MM-DD.json`.
- **Acceptance:** ≥ **7 / 10 pass.** (M2.7 reports 56.22 % on SWE-Pro; 7/10 is a defensible floor for a curated suite that's easier than SWE-Pro.)

**(b) Tool-calling success rate — raw OpenAI SDK, 5 cases × 3 runs**

- Drives `chat.completions.create(..., tools=[...])` directly. No agent client in the loop, so we measure the model + server's tool-calling capability in isolation. Dependency: `pip install openai` only.
- Five cases: single function call; sequential two-call chain; required+optional argument mix; refusal on invalid input; nested-object JSON schema.
- Each case run 3× → 15 trials total.
- Per-trial scoring (all four must hold): (1) `tool_calls` field present, (2) function name correct, (3) arguments parse as JSON, (4) argument values semantically match the prompt.
- Output: `results/eval/tools-YYYY-MM-DD.json`.
- **Acceptance:** ≥ **12 / 15 (80 %).** Below 80 %, suspect chat-template handling and walk the §9 row #7 playbook (toggle `--jinja`, try explicit chat template).

All `results/` artifacts are git-committed so quant/context changes show up as reviewable diffs.

## 9. Failure modes & playbook

| # | Failure | Detection | Recovery |
|---|---|---|---|
| 1 | OOM during model load | `up.sh` waits ≤ 60 s for `/v1/models` 200; tmux log shows death after `ggml_metal_init` | `make logs`; reduce `CTX` (32 K) or set `KV_TYPE_*=q4_0`; close other large apps; `make restart` |
| 2 | OOM mid-run | `failed to allocate KV cache` in tmux log; client request stalls | Session has grown past budget. Client must prune; permanent fix is shrinking `CTX` |
| 3 | Model download interrupted | `pull-model.sh` exits non-zero or partial files | hf CLI resumes — re-run `make pull-model`; SHA mismatch → delete the bad blob under `~/.cache/huggingface/hub/*/blobs/` and re-run |
| 4 | Port 8765 in use | `up.sh` runs `lsof -i :8765` first | Identify offender; or change `PORT` in `m27.env`, `make restart` |
| 5 | Zombie tmux session | `status.sh` reports "session running but port not listening" | `tmux kill-session -t m27`; `make logs`; `make up` |
| 6 | Throughput regression | `make bench` ≥ 30 % below baseline | Verify `THREADS == sysctl hw.perflevel0.physicalcpu`; check Activity Monitor for memory pressure; halve `BATCH_SIZE`/`UBATCH_SIZE` to isolate memory- vs compute-bound |
| 7 | Tool-calling success < 80 % | `make eval (b)` score | Confirm `--jinja` flag in `up.sh`; try explicit `--chat-template chatml` or `--chat-template-file`; update llama.cpp pin (`cd third_party/llama.cpp && git pull`, then `make install`) |
| 8 | Garbled output / mojibake | `make smoke` returns nonsense | Almost always chat template. Try raw `/v1/completions` (non-chat) to isolate the model itself; then provide the MiniMax-M2.7 jinja template explicitly |
| 9 | CUDA 13.2 trap | N/A on Apple Silicon | Comment-only guard in `install.sh` for portability when this repo is cloned elsewhere |
| 10 | llama.cpp build failure | `make install` fails at cmake/make | `make doctor` checks xcode-select, cmake, libcurl headers and prints concrete next step |

### Script conventions

- `set -euo pipefail`
- `source configs/m27.env` at the top
- One-line "what failed + what to try" on stderr before `exit 1`
- Verbose mode via `M27_DEBUG=1`
- Human-readable stdout; machine-readable artifacts go under `results/` as JSON

### `make doctor` checks

- xcode-select installed
- `brew`, `cmake`, `git`, `jq`, `lsof`, `tmux`, `hf` on PATH
- Disk free ≥ 150 GB
- RAM = 128 GB
- `third_party/llama.cpp` submodule checked out
- `third_party/llama.cpp/build/bin/llama-server` exists (else "run `make install`")
- All 4 GGUF shards present in `MODEL_DIR` (else "run `make pull-model`")

## 10. Success criteria (acceptance for the whole spec)

The implementation is "done" when, on a clean repo clone on this M5 Max:

1. `make doctor` passes.
2. `make install && make pull-model && make up && make status` succeed end-to-end without manual intervention.
3. `make smoke` returns runnable Fibonacci code at ≥ 15 tok/s.
4. `make bench` produces a `results/bench/bench-YYYY-MM-DD.json` meeting the §8.2 thresholds (PP ≥ 200, TG ≥ 15, peak_rss ≤ 120 GB, load ≤ 60 s).
5. `make eval` produces ≥ 7/10 coding pass and ≥ 12/15 tool-calling pass.
6. `make down` releases all model memory (verified via Activity Monitor / `vm_stat` before vs after).
7. A real CLI agent (Claude Code, opencode, or aider) configured against `http://127.0.0.1:8765/v1` with model name `unsloth/MiniMax-M2.7` can complete a small coding task.

## 11. Open question (deferred to implementation)

- **`install.sh` auto-tuning.** Should it actively rewrite `THREADS=` in `configs/m27.env` based on `sysctl hw.perflevel0.physicalcpu`, or just print a warning if the value is wrong? Default plan: rewrite, with a backup `.env.bak`. Easy to flip during implementation.

## 12. What this spec does **not** address

- Multiple quants in parallel (out of scope for this iteration; `m27.env` swap is the path forward).
- A web UI (Open WebUI, Studio) — `make up` serves OpenAI-compatible HTTP only.
- Fine-tuning, LoRA, RAG.
- Anything network-exposed.
