#!/usr/bin/env bash
# scripts/doctor.sh — preflight environment check.
# Reports each item as PASS / WARN / FAIL with a one-line "next step" on FAIL.
# Exits 0 if no FAILs (WARN is allowed), 1 if any FAIL.

set -uo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

fails=0
warns=0

pass() { printf "  \033[32mPASS\033[0m  %s\n" "$*"; }
warn() { printf "  \033[33mWARN\033[0m  %s\n" "$*"; warns=$((warns+1)); }
fail() { printf "  \033[31mFAIL\033[0m  %s\n         → %s\n" "$1" "$2"; fails=$((fails+1)); }

echo "── doctor ────────────────────────────────────────────────"

# Host
if [[ "$(uname -s)" == "Darwin" ]]; then
  pass "host: macOS $(sw_vers -productVersion)"
else
  fail "host: $(uname -s)" "this stack targets macOS only"
fi

# xcode-select (Command Line Tools)
if xcode-select -p >/dev/null 2>&1; then
  pass "xcode-select: $(xcode-select -p)"
else
  fail "xcode-select missing" "run: xcode-select --install"
fi

# Hardware
chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
mem_gb=$(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024))
if [[ "$mem_gb" -ge 96 ]]; then
  pass "memory: ${mem_gb} GB ($chip)"
else
  warn "memory: ${mem_gb} GB — UD-IQ4_XS needs ≥120 GB headroom"
fi

# iogpu.wired_limit_mb — Apple's default (~88% of RAM) is too low for 65k ctx.
iogpu_cur="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)"
if [[ "$iogpu_cur" -ge "${IOGPU_WIRED_LIMIT_MB:-0}" ]] && [[ "$iogpu_cur" -gt 0 ]]; then
  pass "iogpu.wired_limit_mb: $iogpu_cur (≥ $IOGPU_WIRED_LIMIT_MB)"
else
  fail "iogpu.wired_limit_mb: $iogpu_cur (need ≥ $IOGPU_WIRED_LIMIT_MB for 65k ctx)" \
    "run: make persist-iogpu"
fi

# P-core count (informational; THREADS auto-detects from this)
pcores="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 0)"
if [[ "$pcores" -gt 0 ]]; then
  pass "P-cores: $pcores (THREADS auto-detect uses this)"
else
  warn "could not read hw.perflevel0.physicalcpu — THREADS will fall back to 10"
fi

# Disk
free_gb=$(df -g / | awk 'NR==2 {print $4}')
if [[ "$free_gb" -ge 150 ]]; then
  pass "disk: ${free_gb} GB free"
else
  fail "disk: only ${free_gb} GB free" "need ≥150 GB for the 108 GB model + headroom"
fi

# Brew tools
for bin in brew cmake git tmux jq lsof; do
  if command -v "$bin" >/dev/null 2>&1; then
    pass "$bin: $(command -v "$bin")"
  else
    fail "$bin missing" "run: make install"
  fi
done

# Hugging Face CLI
if command -v hf >/dev/null 2>&1; then
  pass "hf: $(hf --version 2>&1 | head -1)"
else
  fail "hf missing" "run: make install"
fi

# Python
if command -v python3 >/dev/null 2>&1; then
  pass "python3: $(python3 --version 2>&1)"
else
  fail "python3 missing" "install Python 3.11+"
fi

# openai SDK (required by scripts/eval/tools.py)
if python3 -c 'import openai' 2>/dev/null; then
  pass "python: openai $(python3 -c 'import openai;print(openai.__version__)')"
else
  warn "python: openai SDK not installed (needed for 'make eval' tool-calling test)"
fi

# llama.cpp submodule (sources)
if [[ -f "$LLAMA_DIR/CMakeLists.txt" ]]; then
  submodule_sha="$(git -C "$LLAMA_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  pass "llama.cpp submodule: $submodule_sha"
else
  fail "llama.cpp submodule not initialized" "run: git submodule update --init --recursive"
fi

# llama.cpp build artifact
if [[ -x "$LLAMA_SERVER" ]]; then
  pass "llama-server built: $LLAMA_SERVER"
else
  fail "llama-server not built" "run: make install"
fi

# Model shards
shard_count=0
if [[ -d "$MODEL_DIR/$MODEL_QUANT" ]]; then
  shard_count=$(find "$MODEL_DIR/$MODEL_QUANT" -name "MiniMax-M2.7-${MODEL_QUANT}-*-of-*.gguf" | wc -l | tr -d ' ')
fi
if [[ "$shard_count" -eq 4 ]]; then
  pass "model shards: 4/4 in $MODEL_DIR/$MODEL_QUANT"
elif [[ "$shard_count" -gt 0 ]]; then
  warn "model shards: $shard_count/4 — partial download"
else
  fail "model shards: 0/4" "run: make pull-model"
fi

echo "──────────────────────────────────────────────────────────"
echo "  fails=$fails  warns=$warns"
[[ "$fails" -eq 0 ]]
