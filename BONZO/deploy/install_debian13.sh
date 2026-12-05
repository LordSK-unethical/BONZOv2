#!/usr/bin/env bash
# BONZO Level 1 — Debian 13 (trixie) x86_64 host bootstrap (spec §3, §9, Gate A).
#
# Installs exactly what the BONZO runtime needs and nothing else:
#   * Python 3.13 (Debian 13 default `python3`) + venv + pip;
#   * Wine (win64, plus i386 for the MT5 installer) and its fonts/winbind deps;
#   * Xvfb + xauth for a headless display (NO desktop environment);
#   * the `bonzo` service user, runtime/log/state directories and the
#     virtualenv with the package installed editable (incl. the `live` extra).
#
# It does NOT install the MT5 terminal (run deploy/setup_headless_mt5.sh next)
# and it contains NO credentials.
#
# Usage (as root):
#   sudo REPO_DIR="/path/to/AI Trading" bash BONZO/deploy/install_debian13.sh
#
# REPO_DIR is optional: when set, the runtime is copied to $BONZO_ROOT with the
# research datasets and gone-through training artefacts excluded (spec §2 — the
# EC2 box must carry only the runtime). When unset, $BONZO_ROOT must already
# contain the checkout.
#
# Idempotent: safe to re-run.

set -euo pipefail

BONZO_USER="${BONZO_USER:-bonzo}"
BONZO_HOME="${BONZO_HOME:-/home/$BONZO_USER}"
BONZO_ROOT="${BONZO_ROOT:-/opt/bonzo}"
BONZO_PROJECT="${BONZO_PROJECT:-$BONZO_ROOT/BONZO}"
BONZO_VENV="${BONZO_VENV:-$BONZO_ROOT/.venv-live}"
REPO_DIR="${REPO_DIR:-}"

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[[ "$(id -u)" -eq 0 ]] || die "must run as root (use sudo)"

# --------------------------------------------------------------------------- #
log "1/7  apt: enabling i386 (the MT5 installer is a 32-bit PE) and updating"
dpkg --add-architecture i386
export DEBIAN_FRONTEND=noninteractive
apt-get update -y

log "2/7  apt: installing runtime + Wine + headless display packages"
apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg git rsync unzip tini \
  python3 python3-venv python3-pip \
  xvfb xauth \
  wine wine64 wine32 \
  winbind fonts-wine fonts-liberation \
  libgl1-mesa-dri libglx-mesa0 mesa-utils \
  procps psmisc

log "3/7  creating service user and directories"
if ! id -u "$BONZO_USER" >/dev/null 2>&1; then
  useradd --create-home --home-dir "$BONZO_HOME" --shell /usr/sbin/nologin "$BONZO_USER"
fi
install -d -m 0755 -o "$BONZO_USER" -g "$BONZO_USER" "$BONZO_ROOT"
install -d -m 0755 "$BONZO_PROJECT"
install -d -m 0750 -o "$BONZO_USER" -g "$BONZO_USER" /var/lib/bonzo /var/lib/bonzo/state
install -d -m 0750 -o "$BONZO_USER" -g "$BONZO_USER" /var/log/bonzo
install -d -m 0755 /etc/bonzo
install -d -m 0700 -o "$BONZO_USER" -g "$BONZO_USER" /etc/bonzo/mt5

# --------------------------------------------------------------------------- #
log "4/7  deploying the runtime checkout"
if [[ -n "$REPO_DIR" ]]; then
  [[ -d "$REPO_DIR" ]] || die "REPO_DIR does not exist: $REPO_DIR"
  # Only the runtime ships to EC2 (spec §2): drop research datasets, the
  # ablation experiments, caches and any local virtualenvs.
  rsync -a --delete \
    --exclude '.git/' \
    --exclude '.venv*/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude 'BONZO/data/' \
    --exclude 'BONZO/reports/' \
    --exclude 'BONZO/benchmarks/' \
    --exclude 'BONZO/training/experiments/bonzo_feature_ablation_*' \
    --exclude '*.parquet' --exclude '*.feather' --exclude '*.html' --exclude '*.ipynb' \
    "$REPO_DIR"/ "$BONZO_ROOT"/
  chown -R "$BONZO_USER:$BONZO_USER" "$BONZO_ROOT"
else
  [[ -d "$BONZO_PROJECT" ]] || die "$BONZO_PROJECT not found; set REPO_DIR= or copy the checkout first"
fi

log "5/7  creating the Python 3.13 virtualenv and installing BONZO[live]"
if [[ ! -x "$BONZO_VENV/bin/python" ]]; then
  "$(command -v python3)" -m venv "$BONZO_VENV"
fi
"$BONZO_VENV/bin/python" -m pip install --upgrade pip >/dev/null
# `[live]` pulls the official MetaTrader5 bridge; psutil powers the resource probe.
"$BONZO_VENV/bin/python" -m pip install -e "${BONZO_PROJECT}[live]" psutil
chown -R "$BONZO_USER:$BONZO_USER" "$BONZO_VENV"
"$BONZO_VENV/bin/python" -c "import sys; print('python', sys.version.split()[0])"

# --------------------------------------------------------------------------- #
log "6/7  writing /etc/bonzo/deploy.env (non-secret paths)"
cat > /etc/bonzo/deploy.env <<EOF
BONZO_HOME=$BONZO_HOME
BONZO_ROOT=$BONZO_ROOT
BONZO_PROJECT=$BONZO_PROJECT
BONZO_VENV=$BONZO_VENV
BONZO_PY=$BONZO_VENV/bin/python
BONZO_CONFIG=$BONZO_PROJECT/config/level1.ec2.json
BONZO_ENV_FILE=/etc/bonzo/env
BONZO_STATE_DIR=/var/lib/bonzo/state
BONZO_LOG_DIR=/var/log/bonzo
WINEPREFIX=$BONZO_HOME/.wine-mt5
DISPLAY=:99
MT5_CONFIG=/etc/bonzo/mt5/bonzo-mt5.ini
RUNDIR=/run/bonzo
EOF
chmod 0644 /etc/bonzo/deploy.env

log "7/7  installing example configuration"
if [[ ! -f "$BONZO_PROJECT/config/level1.ec2.json" ]]; then
  cp "$BONZO_PROJECT/config/level1.example.json" "$BONZO_PROJECT/config/level1.ec2.json"
  chown "$BONZO_USER:$BONZO_USER" "$BONZO_PROJECT/config/level1.ec2.json"
  printf '    created %s (trading_enabled=false, demo_only=true)\n' \
    "$BONZO_PROJECT/config/level1.ec2.json"
fi

cat <<EOF

Host bootstrap complete.

Next steps (see BONZO/docs/bonzo_level1_ec2_deployment.md):
  1. Deploy credentials:   sudo install -m 600 BONZO/deploy/env.example /etc/bonzo/env
                           sudo chown $BONZO_USER:$BONZO_USER /etc/bonzo/env && sudo -e /etc/bonzo/env
  2. Install MT5 headless: sudo WINEPREFIX=$BONZO_HOME/.wine-mt5 bash BONZO/deploy/setup_headless_mt5.sh
  3. Render the terminal startup INI (auto-login + algo trading):
                           sudo -u $BONZO_USER BONZO/deploy/bonzo-ops.sh render-mt5-config
  4. Install the systemd units (see the deployment guide, §6).

Wine version:  $(wine --version 2>/dev/null || echo 'not found')
EOF
