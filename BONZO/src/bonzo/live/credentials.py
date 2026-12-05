"""Secure MT5 credential handling (spec §4).

Credentials are supplied through a protected environment file (``KEY=VALUE``)
or the process environment.  They are **never** hardcoded, never written to the
configuration file, and never included in log records:

* :class:`MT5Credentials` masks the password in ``repr``/``str``/``asdict``;
* :meth:`MT5Credentials.log_fields` exposes only the non-secret identity fields;
* :func:`load_credentials` refuses world/group-readable files (POSIX) and fails
  closed when any required value is missing.

Expected keys::

    MT5_LOGIN=12345678
    MT5_PASSWORD=super-secret
    MT5_SERVER=MetaQuotes-Demo

The ``--env-file`` is intended to be created with ``chmod 600`` and listed in
``.gitignore``.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

LOGIN_KEY = "MT5_LOGIN"
PASSWORD_KEY = "MT5_PASSWORD"
SERVER_KEY = "MT5_SERVER"


class CredentialsError(RuntimeError):
    """Raised when credentials are missing, malformed or insecurely stored."""


@dataclass(frozen=True)
class MT5Credentials:
    """Validated MT5 login credentials.  The password is never rendered."""

    login: int
    password: str
    server: str

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"MT5Credentials(login={self.login}, "
            f"server={self.server!r}, password='***')"
        )

    __str__ = __repr__

    def log_fields(self) -> dict[str, object]:
        """Safe, non-secret fields for structured logging."""

        return {"login": int(self.login), "server": str(self.server)}

    def asdict(self) -> dict[str, object]:
        """Secret-free representation (safe to persist/serialise)."""

        return {"login": int(self.login), "server": str(self.server)}


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse a simple ``KEY=VALUE`` file; values are never logged here."""

    target = Path(path)
    if not target.is_file():
        raise CredentialsError(f"environment file not found: {target}")
    values: dict[str, str] = {}
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _check_permissions(path: Path) -> list[str]:
    """Return warnings; raise only for clearly insecure POSIX permissions."""

    if os.name != "posix":  # pragma: no cover - Windows has no POSIX mode bits
        return []
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & (stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH):
        raise CredentialsError(
            f"refusing to read credentials from {path}: permissions {oct(mode)} "
            "allow group/other access; run `chmod 600` on the file"
        )
    return []


def load_credentials(
    env_file: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    require: bool = True,
) -> MT5Credentials | None:
    """Load and validate MT5 credentials.

    Precedence: explicit ``env_file`` values override the process environment.
    When ``require`` is true (default) every missing field raises
    :class:`CredentialsError`; when false, ``None`` is returned instead of
    raising so callers can degrade gracefully.
    """

    merged: dict[str, str] = dict(environ if environ is not None else os.environ)
    if env_file is not None:
        path = Path(env_file)
        _check_permissions(path)
        merged.update(parse_env_file(path))

    login_raw = merged.get(LOGIN_KEY, "").strip()
    password = merged.get(PASSWORD_KEY, "")
    server = merged.get(SERVER_KEY, "").strip()

    missing = [key for key, value in ((LOGIN_KEY, login_raw), (PASSWORD_KEY, password), (SERVER_KEY, server)) if not str(value).strip()]
    if missing:
        if require:
            raise CredentialsError(
                "missing required MT5 credential(s): "
                + ", ".join(missing)
                + " (provide an --env-file with chmod 600 or set them in the environment)"
            )
        return None

    try:
        login = int(login_raw)
    except ValueError as exc:
        raise CredentialsError(f"{LOGIN_KEY} must be an integer login id") from exc
    if login <= 0:
        raise CredentialsError(f"{LOGIN_KEY} must be a positive login id")

    return MT5Credentials(login=login, password=password, server=server)
