#!/usr/bin/env bash
# scripts/up.sh — start llama-server in tmux session "$TMUX_SESSION".
# Idempotent: if already serving on $LLAMA_PORT, prints "already running" and exits 0.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[up]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[up ERROR]\033[0m %s\n" "$*" >&2; }

# 1. Already running on LLAMA_PORT?
if lsof -nP -iTCP:"$LLAMA_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  log "Something is already listening on :$LLAMA_PORT — assuming m27 is up."
  log "Use 'make status' to confirm or 'make down' to stop."
  exit 0
fi

# 2. tmux session exists but port not open → zombie, kill it first
if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
  log "tmux session '$TMUX_SESSION' exists but port :$LLAMA_PORT not listening — killing zombie session"
  tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
fi

# 3. Preconditions
[[ -x "$LLAMA_SERVER" ]]      || { err "llama-server not built: $LLAMA_SERVER. Run 'make install'."; exit 1; }
[[ -f "$MODEL_SHARD_PATH" ]]  || { err "Model shard missing: $MODEL_SHARD_PATH. Run 'make pull-model'."; exit 1; }
command -v tmux >/dev/null    || { err "tmux not installed. Run 'make install'."; exit 1; }

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/llama-server.log"
: > "$LOG_FILE"  # truncate

log "Starting llama-server in tmux session '$TMUX_SESSION' on $LLAMA_HOST:$LLAMA_PORT"
log "Model: $MODEL_SHARD_PATH"
log "Context: $CTX, KV: $KV_TYPE_K/$KV_TYPE_V, parallel: $LLAMA_PARALLEL, threads: $THREADS"

# 4. Build the command (single string for tmux, args quoted)
INNER_CMD="\"$LLAMA_SERVER\" \
  --model \"$MODEL_SHARD_PATH\" \
  --alias \"$ALIAS\" \
  --host \"$LLAMA_HOST\" --port \"$LLAMA_PORT\" \
  --ctx-size \"$CTX\" \
  --cache-type-k \"$KV_TYPE_K\" --cache-type-v \"$KV_TYPE_V\" \
  --parallel \"$LLAMA_PARALLEL\" \
  --n-gpu-layers \"$NGL\" \
  --threads \"$THREADS\" --threads-batch \"$THREADS_BATCH\" \
  --batch-size \"$BATCH_SIZE\" --ubatch-size \"$UBATCH_SIZE\" \
  --temp \"$TEMP\" --top-p \"$TOP_P\" --top-k \"$TOP_K\" --min-p \"$MIN_P\" \
  --jinja \
  2>&1 | tee -a \"$LOG_FILE\""

CMD="bash -c 'set -o pipefail; $INNER_CMD'"

tmux new-session -d -s "$TMUX_SESSION" "$CMD"

# 5. Wait for /v1/models to respond (cold load of 108 GB shard can take ~60–120s)
READY_TIMEOUT="${READY_TIMEOUT:-120}"
log "Waiting for /v1/models to respond (timeout ${READY_TIMEOUT}s)…"
for i in $(seq 1 "$READY_TIMEOUT"); do
  if curl -fsS -m 1 "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" >/dev/null 2>&1; then
    log "Server is up after ${i}s. Endpoint: http://${LLAMA_HOST}:${LLAMA_PORT}/v1"
    log "Logs: $LOG_FILE  (or run 'make logs')"
    exit 0
  fi
  sleep 1
done

err "Server did not become ready within ${READY_TIMEOUT}s."
err "Check: make logs   |   tmux attach -t $TMUX_SESSION   |   tail -50 $LOG_FILE"
exit 1
