#!/usr/bin/env bash
# scripts/bench.sh — source m27.env then exec bench.py.

set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

# Export everything bench.py needs
export LLAMA_HOST LLAMA_PORT ALIAS TEMP TOP_P TOP_K MIN_P MODEL_QUANT CTX KV_TYPE_K KV_TYPE_V REPO_ROOT

DATE_TAG="$(date +%Y-%m-%d)"
OUT="$LOG_DIR/bench/bench-${DATE_TAG}.json"
mkdir -p "$(dirname "$OUT")"

exec python3 scripts/bench.py --out "$OUT" "$@"
