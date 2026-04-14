#!/usr/bin/env bash
# scripts/persist-iogpu.sh — persist Apple's iogpu.wired_limit_mb across reboots.
#
# Installs a LaunchDaemon at /Library/LaunchDaemons/local.m27.iogpu-wired-limit.plist
# that runs `sysctl iogpu.wired_limit_mb=$IOGPU_WIRED_LIMIT_MB` at boot, so `make up`
# can always claim enough GPU working set for MiniMax-M2.7 at 65k ctx without the
# Metal command-buffer OOM. Also applies the value live so no reboot is needed.
#
# Idempotent: re-running with the plist already installed and matching is a no-op
# (one sudo-cached verification, no writes, no launchctl reload).

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1
# shellcheck source=/dev/null
source "$REPO_ROOT/configs/m27.env"

log() { printf "\033[36m[persist-iogpu]\033[0m %s\n" "$*"; }
err() { printf "\033[31m[persist-iogpu ERROR]\033[0m %s\n" "$*" >&2; }

if [[ "$(uname -s)" != "Darwin" ]]; then
  err "This script targets macOS only. Got: $(uname -s)"
  exit 1
fi

: "${IOGPU_WIRED_LIMIT_MB:?IOGPU_WIRED_LIMIT_MB not set in configs/m27.env}"

LABEL="local.m27.iogpu-wired-limit"
PLIST_PATH="/Library/LaunchDaemons/${LABEL}.plist"

# Guardrail: never cap above 96% of total RAM — macOS needs breathing room.
total_mb=$(( $(sysctl -n hw.memsize) / 1024 / 1024 ))
max_safe_mb=$(( total_mb * 96 / 100 ))
if (( IOGPU_WIRED_LIMIT_MB > max_safe_mb )); then
  err "IOGPU_WIRED_LIMIT_MB ($IOGPU_WIRED_LIMIT_MB) > 96% of total RAM ($max_safe_mb MiB). Refusing."
  exit 1
fi

log "Target: iogpu.wired_limit_mb=$IOGPU_WIRED_LIMIT_MB (of ${total_mb} MiB total)"
log "Requesting sudo (one-time) to write $PLIST_PATH and reload the LaunchDaemon"
sudo -v

TMP_PLIST="$(mktemp)"
trap 'rm -f "$TMP_PLIST"' EXIT
cat >"$TMP_PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/sbin/sysctl</string>
        <string>iogpu.wired_limit_mb=${IOGPU_WIRED_LIMIT_MB}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
PLIST

if sudo test -f "$PLIST_PATH" && sudo cmp -s "$TMP_PLIST" "$PLIST_PATH"; then
  log "LaunchDaemon already installed and matches current config: $PLIST_PATH"
else
  log "Installing LaunchDaemon → $PLIST_PATH"
  sudo install -m 644 -o root -g wheel "$TMP_PLIST" "$PLIST_PATH"
  if sudo launchctl print "system/${LABEL}" >/dev/null 2>&1; then
    log "Unloading previous instance"
    sudo launchctl bootout "system/${LABEL}" >/dev/null 2>&1 || true
  fi
  log "Bootstrapping LaunchDaemon"
  sudo launchctl bootstrap system "$PLIST_PATH"
fi

current="$(sysctl -n iogpu.wired_limit_mb)"
if [[ "$current" != "$IOGPU_WIRED_LIMIT_MB" ]]; then
  log "Applying live: iogpu.wired_limit_mb $current → $IOGPU_WIRED_LIMIT_MB"
  sudo sysctl -w "iogpu.wired_limit_mb=$IOGPU_WIRED_LIMIT_MB" >/dev/null
fi

final="$(sysctl -n iogpu.wired_limit_mb)"
if [[ "$final" != "$IOGPU_WIRED_LIMIT_MB" ]]; then
  err "Expected iogpu.wired_limit_mb=$IOGPU_WIRED_LIMIT_MB, got $final"
  exit 1
fi

log "OK — iogpu.wired_limit_mb=$final (will persist via $PLIST_PATH)"
