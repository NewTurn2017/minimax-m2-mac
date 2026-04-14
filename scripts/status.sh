#!/usr/bin/env bash
# scripts/status.sh — report whether m27 is running and reachable.

set -uo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

green() { printf "\033[32m%s\033[0m" "$*"; }
red()   { printf "\033[31m%s\033[0m" "$*"; }
yellow(){ printf "\033[33m%s\033[0m" "$*"; }

session_up="no"
port_up="no"
http_up="no"

if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then session_up="yes"; fi
if lsof -nP -iTCP:"$LLAMA_PORT" -sTCP:LISTEN >/dev/null 2>&1; then port_up="yes"; fi
if curl -fsS -m 2 "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" >/dev/null 2>&1; then http_up="yes"; fi

printf "tmux session '%s': " "$TMUX_SESSION"
if [[ "$session_up" == "yes" ]]; then green up; else red down; fi
printf "\nport :%s listening: " "$LLAMA_PORT"
if [[ "$port_up" == "yes" ]]; then green up; else red down; fi
printf "\n/v1/models reachable: "
if [[ "$http_up" == "yes" ]]; then green ok; else red no; fi
printf "\n"

if [[ "$session_up" == "yes" && "$http_up" == "yes" ]]; then
  models=$(curl -fsS -m 2 "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" | jq -r '.data[0].id // "?"')
  printf "model alias: %s\n" "$models"
  exit 0
elif [[ "$session_up" == "yes" && "$port_up" == "no" ]]; then
  yellow "STATE: zombie tmux session — kill it with 'make down'"; printf "\n"
  exit 2
elif [[ "$session_up" == "no" && "$port_up" == "yes" ]]; then
  yellow "STATE: port held by something else (not our tmux session)"; printf "\n"
  exit 2
else
  exit 1
fi
