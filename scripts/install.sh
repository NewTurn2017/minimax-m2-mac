#!/usr/bin/env bash
# scripts/install.sh — install brew deps and build llama.cpp with Metal.
#
# Idempotent: re-running with everything in place is a no-op (~1s).

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[install]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[install ERROR]\033[0m %s\n" "$*" >&2; }

# 1. Verify host
if [[ "$(uname -s)" != "Darwin" ]]; then
  err "This installer targets macOS only. Got: $(uname -s)"
  exit 1
fi

# 2. Verify brew
if ! command -v brew >/dev/null 2>&1; then
  err "Homebrew not found. Install from https://brew.sh first."
  exit 1
fi

# 3. Brew formulas
deps=(cmake git tmux jq lsof)
missing=()
for f in "${deps[@]}"; do
  brew list --formula "$f" >/dev/null 2>&1 || missing+=("$f")
done
if (( ${#missing[@]} > 0 )); then
  log "Installing brew formulas: ${missing[*]}"
  brew install "${missing[@]}"
else
  log "Brew formulas already present: ${deps[*]}"
fi

# 4. Hugging Face Hub CLI (pipx is preferred for global CLIs; fall back to pip --user)
if ! command -v hf >/dev/null 2>&1; then
  if command -v pipx >/dev/null 2>&1; then
    log "Installing huggingface_hub via pipx"
    pipx install "huggingface_hub[cli,hf_transfer]"
  else
    log "pipx not found; installing huggingface_hub via pip --user"
    python3 -m pip install --user "huggingface_hub[cli,hf_transfer]"
  fi
else
  log "hf CLI already present: $(hf --version 2>&1 | head -1)"
fi

# 5. shellcheck (developer convenience)
brew list --formula shellcheck >/dev/null 2>&1 || brew install shellcheck

# 6. Ensure llama.cpp submodule is initialized (defensive — a clone without
#    --recurse-submodules would otherwise hit a confusing "no CMakeLists.txt"
#    error from cmake below).
if [[ ! -f "$LLAMA_DIR/CMakeLists.txt" ]]; then
  log "Initializing llama.cpp submodule"
  git submodule update --init --recursive third_party/llama.cpp
fi

# 7. Build llama.cpp (Metal ON, CUDA OFF — Metal is on by default on macOS).
#    CUDA 13.2 reportedly produces gibberish — irrelevant on Apple Silicon, but
#    the Unsloth docs flag it for portability if this repo is cloned to a CUDA
#    host. Do not enable -DGGML_CUDA on Mac.
if [[ -x "$LLAMA_SERVER" ]]; then
  log "llama-server already built at $LLAMA_SERVER — skipping build"
else
  log "Building llama.cpp (this takes 5–15 minutes on Apple Silicon)"
  cmake "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON \
    -DLLAMA_CURL=ON
  cmake --build "$LLAMA_DIR/build" --config Release -j --clean-first \
    --target llama-cli llama-server llama-gguf-split
fi

[[ -x "$LLAMA_SERVER" ]] || { err "llama-server missing after build: $LLAMA_SERVER"; exit 1; }
log "llama-server: $("$LLAMA_SERVER" --version 2>&1 | head -1)"

log "Install complete."
