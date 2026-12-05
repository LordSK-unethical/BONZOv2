#!/usr/bin/env bash
# BONZO Level 1 — Python <-> MT5 terminal connectivity smoke test (spec §3).
#
# Proves that the official MetaTrader5 Python integration can actually reach the
# running Wine-hosted terminal — installing the terminal is not enough.  Prints
# terminal/account facts but NEVER the password.
#
# Run on EC2 after the terminal is up:
#   BONZO/deploy/mt5-connection-test.sh
#
# Exits 0 only when initialize() succeeds and account_info() is available.

set -euo pipefail
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ENV="${BONZO_DEPLOY_ENV:-/etc/bonzo/deploy.env}"
# shellcheck disable=SC1090
[[ -f "$DEPLOY_ENV" ]] && source "$DEPLOY_ENV"

BONZO_PY="${BONZO_PY:-/opt/bonzo/.venv-live/bin/python}"
BONZO_ENV_FILE="${BONZO_ENV_FILE:-/etc/bonzo/env}"
MT5_PATH="${MT5_PATH:-}"

"$BONZO_PY" - "$BONZO_ENV_FILE" "$MT5_PATH" <<'PY'
import os, sys

env_file, mt5_path = sys.argv[1], sys.argv[2]

# Read the three credentials the same way the bot does (never printed).
creds = {}
if os.path.isfile(env_file):
    for line in open(env_file, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        creds[k.strip()] = v.strip()

try:
    import MetaTrader5 as mt5
except ImportError as exc:
    sys.exit(f"FAIL: MetaTrader5 is not installed in this interpreter: {exc}")

kwargs = {}
if mt5_path:
    kwargs["path"] = mt5_path
for key, arg in (("MT5_LOGIN", "login"), ("MT5_PASSWORD", "password"), ("MT5_SERVER", "server")):
    if creds.get(key):
        kwargs[arg] = int(creds[key]) if arg == "login" else creds[key]

if not mt5.initialize(**kwargs):
    sys.exit(f"FAIL: mt5.initialize() -> last_error={mt5.last_error()}")

term = mt5.terminal_info()
acct = mt5.account_info()
print("PASS: mt5.initialize() succeeded")
print(f"  terminal : {getattr(term, 'name', '?')} build={getattr(term, 'build', '?')} "
      f"connected={getattr(term, 'connected', '?')}")
if acct is None:
    mt5.shutdown()
    sys.exit("FAIL: account_info() returned None (not logged in?)")
demo = int(getattr(acct, "trade_mode", -1)) in (0, 1)
print(f"  account  : login={acct.login} server={acct.server} "
      f"currency={acct.currency} trade_mode={acct.trade_mode} demo={demo}")
print(f"  balance  : {acct.balance}  equity={acct.equity}  margin_free={acct.margin_free}")
mt5.shutdown()
sys.exit(0)
PY
