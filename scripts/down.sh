#!/usr/bin/env bash
# scripts/down.sh — kill the m27 tmux session.
# Idempotent: missing session is a successful no-op.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[down]\033[0m %s\n" "$*"; }

if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
  log "Killing tmux session '$TMUX_SESSION'"
  tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
else
  log "No tmux session '$TMUX_SESSION' — already down."
fi

# Belt-and-suspenders: confirm the port is no longer listening
if lsof -nP -iTCP:"$LLAMA_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  log "WARNING: something is still listening on :$LLAMA_PORT (not our tmux session)."
  log "Run: lsof -nP -iTCP:$LLAMA_PORT -sTCP:LISTEN"
fi

log "Done."
