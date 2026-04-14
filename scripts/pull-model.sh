#!/usr/bin/env bash
# scripts/pull-model.sh — download MiniMax-M2.7 GGUF shards via hf CLI.
# Idempotent: re-running resumes partial downloads or skips when complete.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[pull-model]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[pull-model ERROR]\033[0m %s\n" "$*" >&2; }

if ! command -v hf >/dev/null 2>&1; then
  err "hf CLI missing. Run 'make install' first."
  exit 1
fi

: "${MODEL_REPO:?MODEL_REPO not set in configs/m27.env}"
: "${MODEL_QUANT:?MODEL_QUANT not set in configs/m27.env}"
: "${MODEL_DIR:?MODEL_DIR not set in configs/m27.env}"

mkdir -p "$MODEL_DIR"

# Already complete? (4 shards present)
existing=0
if [[ -d "$MODEL_DIR/$MODEL_QUANT" ]]; then
  existing=$(find "$MODEL_DIR/$MODEL_QUANT" -name "MiniMax-M2.7-${MODEL_QUANT}-*-of-*.gguf" 2>/dev/null | wc -l | tr -d ' ')
fi
if [[ "$existing" -eq 4 ]]; then
  log "Already have 4/4 shards in $MODEL_DIR/$MODEL_QUANT — nothing to do."
  exit 0
fi

log "Downloading $MODEL_REPO ($MODEL_QUANT) to $MODEL_DIR"
log "This is ~108 GB and will take 30–90 minutes depending on bandwidth."

# hf_transfer accelerates downloads if installed (we install it via install.sh)
export HF_HUB_ENABLE_HF_TRANSFER=1

hf download "$MODEL_REPO" \
  --local-dir "$MODEL_DIR" \
  --include "${MODEL_QUANT}/*"

# Sanity check after download
final=$(find "$MODEL_DIR/$MODEL_QUANT" -name "MiniMax-M2.7-${MODEL_QUANT}-*-of-*.gguf" 2>/dev/null | wc -l | tr -d ' ')
if [[ "$final" -ne 4 ]]; then
  err "Expected 4 shards, found $final in $MODEL_DIR/$MODEL_QUANT"
  exit 1
fi

[[ -f "$MODEL_SHARD_PATH" ]] || { err "First shard missing at expected path: $MODEL_SHARD_PATH"; exit 1; }

log "Done: 4/4 shards present at $MODEL_DIR/$MODEL_QUANT"
log "Total size: $(du -sh "$MODEL_DIR/$MODEL_QUANT" | cut -f1)"
