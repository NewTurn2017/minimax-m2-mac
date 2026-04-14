#!/usr/bin/env bash
# scripts/smoke.sh — single-shot sanity check against the running server.
# Sends a Fibonacci prompt, asserts the response contains 'def ' and >= 20 tokens,
# and that generation throughput is >= 15 tok/s. Writes results/smoke/smoke-YYYY-MM-DD.txt.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[smoke]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[smoke ERROR]\033[0m %s\n" "$*" >&2; }

if ! curl -fsS -m 2 "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" >/dev/null 2>&1; then
  err "Server not reachable on http://${LLAMA_HOST}:${LLAMA_PORT}. Run 'make up' first."
  exit 1
fi

DATE_TAG="$(date +%Y-%m-%d)"
OUT="$LOG_DIR/smoke/smoke-${DATE_TAG}.txt"
mkdir -p "$(dirname "$OUT")"

PROMPT='Write a Python function that returns the n-th Fibonacci number. Return only code, no prose.'

start=$(python3 -c 'import time;print(time.time())')

response=$(curl -fsS -m 120 "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data @- <<EOF
{
  "model": "$ALIAS",
  "messages": [{"role": "user", "content": "$PROMPT"}],
  "temperature": $TEMP,
  "top_p": $TOP_P,
  "max_tokens": 2048
}
EOF
)

end=$(python3 -c 'import time;print(time.time())')
elapsed=$(python3 -c "print(round($end - $start, 2))")

content=$(echo "$response" | jq -r '.choices[0].message.content // ""')
tokens=$(echo "$response" | jq -r '.usage.completion_tokens // 0')

{
  echo "── smoke @ $(date -u +%FT%TZ) ──"
  echo "elapsed_s=$elapsed"
  echo "completion_tokens=$tokens"
  echo "tg_tokps=$(python3 -c "print(round($tokens / max($elapsed, 0.001), 2))")"
  echo "── response ──"
  echo "$content"
} | tee "$OUT"

# Pass conditions
if ! grep -q 'def ' <<<"$content"; then
  err "Response did not contain 'def '. See $OUT"
  exit 1
fi
if [[ "$tokens" -lt 20 ]]; then
  err "Response had only $tokens tokens (need ≥20). See $OUT"
  exit 1
fi
tps_ok=$(python3 -c "print(1 if ($tokens / max($elapsed,0.001)) >= 15 else 0)")
if [[ "$tps_ok" -ne 1 ]]; then
  err "Generation throughput below 15 tok/s. See $OUT"
  exit 1
fi

log "PASS"
