#!/usr/bin/env bash
# scripts/eval-coding.sh — source m27.env then run the coding eval.
# Task 14 will extend this to also run the tool-calling eval.

set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

export LLAMA_HOST LLAMA_PORT ALIAS TEMP TOP_P TOP_K MIN_P REPO_ROOT

DATE_TAG="$(date +%Y-%m-%d)"
mkdir -p "$LOG_DIR/eval"

rc=0
set +e
python3 scripts/eval/coding.py --out "$LOG_DIR/eval/coding-${DATE_TAG}.json"
rc=$(( rc | $? ))
python3 scripts/eval/tools.py  --out "$LOG_DIR/eval/tools-${DATE_TAG}.json"
rc=$(( rc | $? ))
set -e
exit "$rc"
