#!/usr/bin/env bash
# BONZO Level 1 — operational helper (spec §9, §10).
#
# One entry point for the day-to-day commands an operator needs on EC2.  It is
# deliberately thin: process supervision is systemd's job; this script only
# drives it and runs the one-shot BONZO commands.
#
#   bonzo-ops.sh start-mt5        start the headless MT5 terminal service
#   bonzo-ops.sh stop-mt5         stop it
#   bonzo-ops.sh restart-mt5      restart it
#   bonzo-ops.sh start-bonzo      start the BONZO bot service (validates first)
#   bonzo-ops.sh stop-bonzo       stop the bot
#   bonzo-ops.sh restart-bonzo    restart the bot
#   bonzo-ops.sh status           systemd status for both units + BONZO state
#   bonzo-ops.sh validate         run `python -m bonzo validate` (no orders)
#   bonzo-ops.sh reconcile        run `python -m bonzo reconcile` against the terminal
#   bonzo-ops.sh resources        print a resource snapshot (RSS/swap/CPU)
#   bonzo-ops.sh logs [unit]      tail the journal (default: both units)
#   bonzo-ops.sh wait-ready       block until MT5 is up (used by bonzo.service)
#   bonzo-ops.sh render-mt5-config  render the terminal startup INI from /etc/bonzo/env
#   bonzo-ops.sh shell            show the resolved paths (debug)
#
# No credentials are printed by this script.  The rendered INI is mode 0600.

set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ENV="${BONZO_DEPLOY_ENV:-/etc/bonzo/deploy.env}"

# Fall back to the checked-out defaults when /etc/bonzo/deploy.env is absent
# (e.g. running from a dev box).
if [[ -f "$DEPLOY_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$DEPLOY_ENV"
else
  BONZO_PROJECT="${BONZO_PROJECT:-$(cd "$SELF_DIR/.." && pwd)}"
  BONZO_PY="${BONZO_PY:-$BONZO_PROJECT/../.venv-live/bin/python}"
  BONZO_CONFIG="${BONZO_CONFIG:-$BONZO_PROJECT/config/level1.ec2.json}"
  BONZO_ENV_FILE="${BONZO_ENV_FILE:-/etc/bonzo/env}"
  BONZO_STATE_DIR="${BONZO_STATE_DIR:-/var/lib/bonzo/state}"
  WINEPREFIX="${WINEPREFIX:-$HOME/.wine-mt5}"
  DISPLAY="${DISPLAY:-:99}"
  MT5_CONFIG="${MT5_CONFIG:-/etc/bonzo/mt5/bonzo-mt5.ini}"
  RUNDIR="${RUNDIR:-/run/bonzo}"
fi

MT5_UNIT="bonzo-mt5.service"
BONZO_UNIT="bonzo.service"

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
need_root() { [[ "$(id -u)" -eq 0 ]] || die "'$1' needs root (systemd control)"; }

render_mt5_config() {
  [[ -f "$BONZO_ENV_FILE" ]] || die "credentials file not found: $BONZO_ENV_FILE"
  # shellcheck disable=SC1090
  login="$(sed -n 's/^[[:space:]]*MT5_LOGIN=//p' "$BONZO_ENV_FILE" | tail -n1)"
  password="$(sed -n 's/^[[:space:]]*MT5_PASSWORD=//p' "$BONZO_ENV_FILE" | tail -n1)"
  server="$(sed -n 's/^[[:space:]]*MT5_SERVER=//p' "$BONZO_ENV_FILE" | tail -n1)"
  [[ -n "$login" && -n "$password" && -n "$server" ]] \
    || die "MT5_LOGIN/MT5_PASSWORD/MT5_SERVER missing in $BONZO_ENV_FILE"

  mkdir -p "$(dirname "$MT5_CONFIG")"
  umask 077
  cat > "$MT5_CONFIG" <<EOF
; Rendered by bonzo-ops.sh — contains credentials; keep mode 0600.
; Read by the terminal via the /config: switch (spec docs §5).
[Common]
Login=$login
Password=$password
Server=$server
KeepPrivate=1

[Experts]
AllowLiveTrading=1
AllowDllImport=1
Enabled=1
Account=0
Profile=0

[StartUp]
Symbol=XAUUSD
Period=M5
EOF
  chmod 600 "$MT5_CONFIG"
  printf 'wrote %s (mode 0600)\n' "$MT5_CONFIG"
}

wait_ready() {
  local timeout="${2:-180}" waited=0
  while (( waited < timeout )); do
    if [[ -e "$RUNDIR/mt5.ready" ]]; then
      # The marker only proves the launcher started; give the terminal time to
      # log in before the caller runs its own validation.
      sleep 5
      printf 'MT5 launcher ready (waited %ss)\n' "$waited"
      return 0
    fi
    sleep 2; waited=$((waited + 2))
  done
  die "timed out after ${timeout}s waiting for $RUNDIR/mt5.ready"
}

cmd="${1:-}"
shift || true

case "$cmd" in
  start-mt5)   need_root "$cmd"; systemctl start "$MT5_UNIT"   ;;
  stop-mt5)    need_root "$cmd"; systemctl stop "$MT5_UNIT"    ;;
  restart-mt5) need_root "$cmd"; systemctl restart "$MT5_UNIT" ;;
  start-bonzo)   need_root "$cmd"; systemctl start "$BONZO_UNIT"   ;;
  stop-bonzo)    need_root "$cmd"; systemctl stop "$BONZO_UNIT"    ;;
  restart-bonzo) need_root "$cmd"; systemctl restart "$BONZO_UNIT" ;;

  status)
    systemctl --no-pager --full status "$MT5_UNIT"  || true
    systemctl --no-pager --full status "$BONZO_UNIT" || true
    printf '\n-- BONZO state --\n'
    "$BONZO_PY" -m bonzo status --config "$BONZO_CONFIG" --state-dir "$BONZO_STATE_DIR" || true
    ;;

  validate)
    exec "$BONZO_PY" -m bonzo validate \
      --config "$BONZO_CONFIG" --env-file "$BONZO_ENV_FILE" --state-dir "$BONZO_STATE_DIR"
    ;;

  reconcile)
    exec "$BONZO_PY" -m bonzo reconcile \
      --config "$BONZO_CONFIG" --env-file "$BONZO_ENV_FILE" --state-dir "$BONZO_STATE_DIR"
    ;;

  resources)
    "$BONZO_PY" -m bonzo status --config "$BONZO_CONFIG" --state-dir "$BONZO_STATE_DIR" \
      | sed -n '/resource snapshot/,$p'
    printf '\n-- top processes --\n'
    ps -o pid,rss,%cpu,etime,comm -C wine64,terminal64.exe,python3.13 --sort=-rss 2>/dev/null \
      || ps -eo pid,rss,%cpu,etime,comm --sort=-rss | head -n 15
    ;;

  logs)
    unit="${1:-}"
    if [[ -z "$unit" ]]; then
      journalctl -u "$MT5_UNIT" -u "$BONZO_UNIT" -n 200 --no-pager
    else
      journalctl -u "$unit" -n 200 -f
    fi
    ;;

  wait-ready) wait_ready "$@" ;;
  render-mt5-config) render_mt5_config ;;

  shell)
    cat <<EOF
BONZO_PROJECT=$BONZO_PROJECT
BONZO_PY=$BONZO_PY
BONZO_CONFIG=$BONZO_CONFIG
BONZO_ENV_FILE=$BONZO_ENV_FILE
BONZO_STATE_DIR=$BONZO_STATE_DIR
WINEPREFIX=$WINEPREFIX
DISPLAY=$DISPLAY
MT5_CONFIG=$MT5_CONFIG
RUNDIR=$RUNDIR
EOF
    ;;

  *)
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
