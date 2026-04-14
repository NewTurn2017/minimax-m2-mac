# MiniMax M2 on Apple Silicon (M5 Max 128 GB)

Reproducible local serving stack for **MiniMax-M2.7** (Unsloth GGUF, `UD-IQ4_XS`)
on a MacBook Pro M5 Max with 128 GB unified memory. Designed as the
OpenAI-compatible backend for CLI coding agents (Claude Code / opencode / aider).

- **Spec:** [`docs/superpowers/specs/2026-04-14-minimax-m27-mac-optimization-design.md`](docs/superpowers/specs/2026-04-14-minimax-m27-mac-optimization-design.md)
- **Plan:** [`docs/superpowers/plans/2026-04-14-minimax-m27-mac-optimization.md`](docs/superpowers/plans/2026-04-14-minimax-m27-mac-optimization.md)

## Quickstart

```bash
# 0. Sanity-check the environment (brew, xcode, disk, RAM, build, model)
make doctor

# 1. Build llama.cpp from the pinned submodule + install brew deps + hf CLI
make install                # ~1 minute on M5 Max (one-time)

# 2. Pin Apple's iogpu.wired_limit_mb across reboots (one-time, one sudo prompt)
#    Apple's default (~112 GB on a 128 GB M5 Max) is *below* 109 GB weights +
#    8 GB KV cache @ 65 K ctx; without this, `make smoke` returns HTTP 500
#    with a Metal command-buffer OOM on the first forward pass.
make persist-iogpu          # writes /Library/LaunchDaemons/local.m27.iogpu-wired-limit.plist

# 3. Download UD-IQ4_XS GGUF shards to ~/models (~108 GB, 30–90 min)
make pull-model

# 4. Start the server (tmux session "m27", port 8765)
make up                     # ~30–60s for model load on first run
make status                 # confirm
make smoke                  # one-shot Fibonacci sanity check

# 5. Baseline measurements
make bench                  # PP/TG/TTFT/peak RSS → results/bench/
make eval                   # coding eval + tool-calling eval → results/eval/

# 6. Stop the server (frees ~108 GB)
make down
```

## Pointing a coding agent at it

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8765/v1` |
| Model name | `unsloth/MiniMax-M2.7` |
| API key | anything (e.g. `sk-no-key-required`) |

### aider
```bash
aider --openai-api-base http://127.0.0.1:8765/v1 \
      --openai-api-key sk-no-key-required \
      --model openai/unsloth/MiniMax-M2.7
```

### opencode (`~/.config/opencode/opencode.json`)
```json
{
  "providers": {
    "local": {
      "type": "openai",
      "baseURL": "http://127.0.0.1:8765/v1",
      "apiKey": "sk-no-key-required",
      "models": {"unsloth/MiniMax-M2.7": {"name": "MiniMax-M2.7"}}
    }
  }
}
```

## Optional zsh aliases

Add to `~/.zshrc`:

```bash
alias m27-up='make -C ~/dev/lab/unsloth up'
alias m27-down='make -C ~/dev/lab/unsloth down'
alias m27-status='make -C ~/dev/lab/unsloth status'
```

## Tuning

Everything tunable lives in [`configs/m27.env`](configs/m27.env). After editing,
run `make restart`.

| Want this | Edit |
|---|---|
| Longer context | `CTX="…"`. 65 K is already near the practical ceiling on 128 GB (see **Limits** below). To push past ~70 K you must first shrink the weights (smaller quant) or the KV cache (`KV_TYPE_V="q4_0"`). |
| Smaller KV cache | `KV_TYPE_V="q4_0"` (K stays q8_0 — more sensitive to quantization). Frees ~2 GB at 65 K ctx — use it for more compute headroom or ~80 K ctx. |
| Higher accuracy (slower) | `MODEL_QUANT="Q8_0"` (243 GB; will exceed 128 GB unless you accept SSD offload) |
| Different port | `LLAMA_PORT="…"` |
| Manual P-core override | `THREADS=8 make up` (the env file's `THREADS` line auto-detects via `sysctl hw.perflevel0.physicalcpu` and respects an inherited value) |
| Raise the GPU working-set cap | `IOGPU_WIRED_LIMIT_MB="…"` then `make persist-iogpu`. The script refuses values > 96 % of total RAM. |

## Limits

Ceilings you'll actually hit on this stack (M5 Max 128 GB, MiniMax-M2.7 UD-IQ4_XS, `CTX=65536`, `KV=q8_0/q8_0`):

| Dimension | Ceiling | Why | How to push |
|---|---|---|---|
| **Context window** | ~70 K tokens | 109 GB weights + ~1 GB per 8 K tokens of q8_0 KV + compute scratch must all fit inside `iogpu.wired_limit_mb` (120 GB). At 65 K we already sit at ~117 GB → ~3 GB spare. | `KV_TYPE_V="q4_0"` first (saves ~2 GB at 65 K). Beyond ~80 K you must shrink the weights (smaller quant). The model's declared 196 K ceiling is unreachable on this hardware at UD-IQ4_XS. |
| **GPU working set** | 120 GB (`IOGPU_WIRED_LIMIT_MB=122880`) | macOS needs ≥ 6–8 GB for Finder / WindowServer / background apps. `persist-iogpu.sh` refuses values > 96 % of RAM. | Close everything else or accept instability. Not recommended. |
| **Parallel slots** | 1 (`LLAMA_PARALLEL=1`) | Each extra slot duplicates the full KV cache. At 65 K ctx there's zero headroom for slot #2. | Drop `CTX` to 16 K first, then try `LLAMA_PARALLEL=2`. Re-bench — prefill throughput will drop. |
| **Generation throughput** | ~48 tok/s single-user | Measured by `make smoke` on a warm server. Thermals introduce ±5 tok/s swings under sustained load. | Little to do — MoE expert routing dominates. Keep the chassis cool. |
| **Prefill throughput** | `BATCH_SIZE=2048` / `UBATCH_SIZE=512` | Baseline captured by `make bench`. | Raising `UBATCH_SIZE` needs more compute scratch — you're already tight. Lowering it hurts PP. Rarely worth touching. |
| **Model swap** | `make down` first | Weights can't overlap in the GPU working set — you must release 109 GB before loading a different model. | Normal `down → edit m27.env → up` cycle. |
| **Reboot persistence** | LaunchDaemon fires at boot | The plist from `make persist-iogpu` re-applies the sysctl before you ever run `make up`. | Nothing — one knob, set once. `make doctor` catches it if someone `bootout`s or deletes the plist. |

### Failure modes to recognize

- **Metal OOM on first request after `make up`** → `iogpu.wired_limit_mb` got reverted somehow. Run `make doctor` — it reports the exact fix.
- **Empty `content`, big `reasoning_content`, `finish_reason=length`** → `max_tokens` too small for a reasoning model. Not a server bug.
- **`llama_params_fit_impl: need to reduce device memory by NNNN MiB`** in `make logs` → over the wired cap at load time. Raise the cap (if you have headroom) or drop `CTX` / switch `KV_TYPE_V="q4_0"`.
- **`make up` succeeds but `make smoke` hangs for > 120 s** → thermal throttling or unexpected RAM pressure. `make down`, check Activity Monitor, retry.

## Bumping the llama.cpp pin

The `third_party/llama.cpp` submodule is intentionally pinned. To bump it:

```bash
cd third_party/llama.cpp
git fetch && git checkout <new-commit>
cd ../..
make clean install     # rebuild against the new commit
make bench             # record new baseline
make eval              # confirm coding + tool-calling still pass
git add third_party/llama.cpp configs/m27.env  # update the pin comment too
git commit -m "chore: bump llama.cpp to <new-commit> (bench/eval validated)"
```

Treat the bench/eval JSON deltas as your reproducibility receipts.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `make install` fails at cmake | Run `xcode-select --install`, then retry. `make doctor` will tell you what's missing. |
| `make doctor` FAILs on `iogpu.wired_limit_mb` | Run `make persist-iogpu` (one sudo prompt; installs the LaunchDaemon **and** applies the sysctl live). Required on a fresh machine and after `IOGPU_WIRED_LIMIT_MB` changes. |
| `make smoke` returns HTTP 500; `make logs` shows `kIOGPUCommandBufferCallbackErrorOutOfMemory` | Apple's GPU wired cap is too low. Sequence: `make down` → `make persist-iogpu` → `make up`. The Metal backend stays in an error state after the first OOM, so a plain retry will keep 500-ing until you bounce the server. |
| Empty `content` with `finish_reason=length` despite high `completion_tokens` | MiniMax-M2 is a reasoning model; the thought stream goes into `message.reasoning_content` and eats your `max_tokens` before the answer starts. Bump `max_tokens` to ≥ 2048 for simple prompts, ≥ 4096 for complex ones. Don't disable thinking — the eval thresholds assume it's on. |
| `port 8765 in use` | `lsof -nP -iTCP:8765 -sTCP:LISTEN` to find the offender; or change `LLAMA_PORT` in `configs/m27.env`. |
| `make status` reports "zombie tmux session" | `make down && make up`. |
| `make bench` 30 % below baseline | Check Activity Monitor for memory pressure; verify `THREADS` matches `sysctl hw.perflevel0.physicalcpu`. |
| `make eval` tool-calling < 80 % | Confirm `--jinja` is in `up.sh`; bump the llama.cpp pin (`cd third_party/llama.cpp && git fetch && git checkout master && cd ../.. && make clean install`). |
| `make eval` `ModuleNotFoundError: openai` | `python3 -m pip install --user --break-system-packages openai` (Homebrew Python on macOS needs the override). `make doctor` warns when missing. |
| Garbled output / mojibake | Almost always chat template. `make logs` for tokenizer warnings. |

## Layout

```
configs/m27.env             # all tunables (model, ctx, KV, port, sampling, paths, iogpu cap)
scripts/install.sh          # brew + cmake + auto-detect threads (idempotent)
scripts/persist-iogpu.sh    # LaunchDaemon installer for iogpu.wired_limit_mb (sudo)
scripts/doctor.sh           # preflight: hardware, tools, build, model shards, iogpu cap
scripts/pull-model.sh       # hf CLI download (resume-safe, 108 GB)
scripts/up.sh               # tmux + llama-server with full Metal config
scripts/down.sh             # kill the m27 tmux session
scripts/status.sh           # tmux + port + /v1/models healthcheck
scripts/smoke.sh            # one-shot sanity check
scripts/bench.{sh,py}       # streaming PP/TG/TTFT/peak RSS measurement
scripts/eval-coding.sh      # runs both eval scripts
scripts/eval/coding.py      # 10-task coding mini-eval (≥7/10)
scripts/eval/coding/*.json  # the 10 tasks
scripts/eval/tools.py       # tool-calling eval (≥12/15)
results/                    # committed JSON artifacts (smoke, bench, eval)
third_party/llama.cpp/      # git submodule, pinned commit
```

## Reference

- Unsloth doc: <https://unsloth.ai/docs/models/minimax-m27>
- Model: <https://huggingface.co/unsloth/MiniMax-M2.7-GGUF>
- llama.cpp: <https://github.com/ggml-org/llama.cpp>
