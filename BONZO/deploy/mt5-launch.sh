#!/usr/bin/env bash
# BONZO Level 1 — headless MetaTrader 5 launcher (spec §3).
#
# Starts a private Xvfb display (no desktop environment) and runs the MT5
# terminal inside it under Wine, pointing the terminal at the startup INI that
# performs auto-login and enables algorithmic trading.  This is the ExecStart of
# bonzo-mt5.service; it runs in the foreground and systemd restarts it on exit.
#
# Why /config: — https://www.metatrader5.com/en/terminal/help/start_advanced/start
#   terminal64.exe /config:<file>  loads [Common] Login/Password/Server,
#   [Experts] AllowLiveTrading=1 and [StartUp] Symbol/Period at startup.  This is
#   the supported way to log in and enable algo trading with no GUI interaction.

set -euo pipefail

: "${WINEPREFIX:?WINEPREFIX must be set (e.g. /home/bonzo/.wine-mt5)}"
DISPLAY="${DISPLAY:-:99}"
MT5_CONFIG="${MT5_CONFIG:-}"
RUNDIR="${RUNDIR:-/run/bonzo}"
export DISPLAY WINEPREFIX
export WINEDEBUG="${WINEDEBUG:--all}"   # keep Wine quiet and cheap

log() { printf '[mt5-launch] %s\n' "$*"; }
die() { printf '[mt5-launch] error: %s\n' "$*" >&2; exit 1; }

find_terminal() {
  local base="$WINEPREFIX/drive_c" f
  for f in \
    "$base/Program Files/MetaTrader 5/terminal64.exe" \
    "$base/Program Files/MetaTrader 5/metatrader64.exe"; do
    [[ -f "$f" ]] && { printf '%s' "$f"; return 0; }
  done
  find "$base/Program Files" -maxdepth 2 -type f \
    \( -iname 'terminal64.exe' -o -iname 'metatrader64.exe' \) 2>/dev/null | head -n1
}

MT5_EXE="${MT5_EXE:-$(find_terminal || true)}"
[[ -n "$MT5_EXE" ]] || die "MT5 terminal not found under $WINEPREFIX (run setup_headless_mt5.sh)"
[[ -f "$MT5_EXE" ]] || die "MT5 terminal path is not a file: $MT5_EXE"

mkdir -p "$RUNDIR"
rm -f "$RUNDIR/mt5.ready"

# -- 1. private X server (headless) ----------------------------------------- #
Xvfb "$DISPLAY" -screen 0 1280x1024x24 -nolisten tcp &
XVFB_PID=$!
cleanup() { kill "$XVFB_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for _ in $(seq 1 100); do
  [[ -e "/tmp/.X11-unix/X${DISPLAY#:}" ]] && break
  sleep 0.1
done

# -- 2. build the terminal arguments ---------------------------------------- #
ARGS=()
if [[ -n "$MT5_CONFIG" && -f "$MT5_CONFIG" ]]; then
  win_path="$(winepath -w "$MT5_CONFIG" 2>/dev/null || printf '%s' "$MT5_CONFIG")"
  ARGS+=("/config:$win_path")
  log "using startup config: $MT5_CONFIG"
else
  log "WARNING: no startup config found at '$MT5_CONFIG'; the terminal will use its own database"
fi

# -- 3. launch the terminal (foreground, so systemd supervises it) ----------- #
log "launching: wine $MT5_EXE ${ARGS[*]:-}"
touch "$RUNDIR/mt5.ready"
exec wine "$MT5_EXE" ${ARGS[@]+"${ARGS[@]}"}
