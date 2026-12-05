#!/usr/bin/env bash
# BONZO Level 1 — headless MetaTrader 5 + Wine setup (spec §3, Gate A).
#
# Creates a private win64 Wine prefix and installs the MT5 terminal inside it,
# using a throw-away Xvfb display.  No desktop environment is installed and no
# interactive MT5 window is ever required.
#
# Reference: https://www.metatrader5.com/en/terminal/help/start_advanced/install_linux
# The official MetaQuotes Linux helper is `mt5linux.sh`; this script performs the
# same steps explicitly so the environment is reproducible and inspectable.
#
# Run as the service user (the prefix is owned by it):
#   sudo -u bonzo -H WINEPREFIX=/home/bonzo/.wine-mt5 \
#        bash BONZO/deploy/setup_headless_mt5.sh
#
# Installer source, in order of preference:
#   MT5_INSTALLER=/path/to/mt5setup.exe      # a file you already have
#   MT5_INSTALLER_URL=https://...            # a broker-branded installer URL
#   (default) the MetaQuotes generic installer
#
# Idempotent: if the terminal is already installed it exits without reinstalling.

set -euo pipefail

WINEPREFIX="${WINEPREFIX:-$HOME/.wine-mt5}"
export WINEPREFIX
export WINEARCH=win64
# Skip the Mono/Gecko install dialogs — they would block a headless install.
export WINEDLLOVERRIDES="mscoree,mshtml="
export DISPLAY="${DISPLAY:-:99}"

DEFAULT_URL="https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe"
MT5_INSTALLER="${MT5_INSTALLER:-}"
MT5_INSTALLER_URL="${MT5_INSTALLER_URL:-$DEFAULT_URL}"

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[[ "$(id -u)" -ne 0 ]] || log "running as root — the Wine prefix will be owned by root; prefer 'sudo -u <user>'"
command -v wine >/dev/null || die "wine not found; run deploy/install_debian13.sh first"
command -v Xvfb >/dev/null || die "Xvfb not found; run deploy/install_debian13.sh first"

find_terminal() {
  local base="$WINEPREFIX/drive_c"
  local f
  for f in \
    "$base/Program Files/MetaTrader 5/terminal64.exe" \
    "$base/Program Files/MetaTrader 5/metatrader64.exe"; do
    [[ -f "$f" ]] && { printf '%s' "$f"; return 0; }
  done
  find "$base/Program Files" -maxdepth 2 -type f \
    \( -iname 'terminal64.exe' -o -iname 'metatrader64.exe' \) 2>/dev/null | head -n1
}

# --------------------------------------------------------------------------- #
log "1/4  initialising the win64 Wine prefix at $WINEPREFIX"
mkdir -p "$WINEPREFIX"
if [[ ! -d "$WINEPREFIX/drive_c" ]]; then
  xvfb-run -a wineboot -i >/dev/null 2>&1 || true
fi
wine --version

existing="$(find_terminal)"
if [[ -n "$existing" ]]; then
  log "terminal already installed: $existing"
  printf 'Re-run with a fresh WINEPREFIX to reinstall.\n'
  exit 0
fi

log "2/4  obtaining the MT5 installer"
if [[ -n "$MT5_INSTALLER" ]]; then
  [[ -f "$MT5_INSTALLER" ]] || die "MT5_INSTALLER not found: $MT5_INSTALLER"
  installer="$MT5_INSTALLER"
else
  installer="$(mktemp -d)/mt5setup.exe"
  log "     downloading $MT5_INSTALLER_URL"
  curl -fL --retry 3 -o "$installer" "$MT5_INSTALLER_URL" \
    || die "download failed; set MT5_INSTALLER=/path/to/broker-installer.exe and retry"
fi

log "3/4  running the installer silently under Xvfb (this downloads ~150 MiB)"
# The MetaQuotes installer supports /auto for an unattended install.
xvfb-run -a wine "$installer" /auto || true

log "4/4  waiting for terminal64.exe to appear"
terminal=""
for _ in $(seq 1 60); do
  terminal="$(find_terminal)"
  [[ -n "$terminal" ]] && break
  sleep 5
done
[[ -n "$terminal" ]] || die "terminal64.exe did not appear under $WINEPREFIX after install"

cat <<EOF

MT5 installed: $terminal
Wine version:  $(wine --version)

The terminal is NOT yet logged in.  A startup INI is generated from
/etc/bonzo/env by `deploy/bonzo-ops.sh render-mt5-config`; the terminal reads it
at launch via the /config: switch.  See docs/bonzo_level1_ec2_deployment.md §5.

Data directory (main mode) lives under:
  $WINEPREFIX/drive_c/users/<user>/AppData/Roaming/MetaQuotes/Terminal/<instance_id>/
(Find it via the file `origin.txt` in each candidate directory.)
EOF
