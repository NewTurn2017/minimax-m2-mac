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

# 2. Download UD-IQ4_XS GGUF shards to ~/models (~108 GB, 30–90 min)
make pull-model

# 3. Start the server (tmux session "m27", port 8765)
make up                     # ~30–60s for model load on first run
make status                 # confirm
make smoke                  # one-shot Fibonacci sanity check

# 4. Baseline measurements
make bench                  # PP/TG/TTFT/peak RSS → results/bench/
make eval                   # coding eval + tool-calling eval → results/eval/

# 5. Stop the server (frees ~108 GB)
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
| Longer context (128 K) | `CTX="131072"`, keep `KV_TYPE_*="q8_0"`; expect lower TG tok/s |
| Higher accuracy (slower) | `MODEL_QUANT="Q8_0"` (243 GB; will exceed 128 GB unless you accept SSD offload) |
| Different port | `LLAMA_PORT="…"` |
| Manual P-core override | `THREADS=8 make up` (the env file's `THREADS` line auto-detects via `sysctl hw.perflevel0.physicalcpu` and respects an inherited value) |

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
| `OOM` during model load | `make logs` to see the last lines; reduce `CTX` to 32768 in `configs/m27.env` or set `KV_TYPE_*="q4_0"`; close other large apps. |
| `port 8765 in use` | `lsof -nP -iTCP:8765 -sTCP:LISTEN` to find the offender; or change `LLAMA_PORT` in `configs/m27.env`. |
| `make status` reports "zombie tmux session" | `make down && make up`. |
| `make bench` 30 % below baseline | Check Activity Monitor for memory pressure; verify `THREADS` matches `sysctl hw.perflevel0.physicalcpu`. |
| `make eval` tool-calling < 80 % | Confirm `--jinja` is in `up.sh`; bump the llama.cpp pin (`cd third_party/llama.cpp && git fetch && git checkout master && cd ../.. && make clean install`). |
| `make eval` `ModuleNotFoundError: openai` | `python3 -m pip install --user --break-system-packages openai` (Homebrew Python on macOS needs the override). `make doctor` warns when missing. |
| Garbled output / mojibake | Almost always chat template. `make logs` for tokenizer warnings. |

## Layout

```
configs/m27.env             # all tunables (model, ctx, KV, port, sampling, paths)
scripts/install.sh          # brew + cmake + auto-detect threads (idempotent)
scripts/doctor.sh           # preflight: hardware, tools, build, model shards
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
