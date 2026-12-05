"""Credential handling tests (spec §4).

The password must never be hardcoded, never leak into logs/reprs and the loader
must fail closed when values are missing or the file is not protected.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bonzo.live.credentials import (
    LOGIN_KEY,
    PASSWORD_KEY,
    SERVER_KEY,
    CredentialsError,
    MT5Credentials,
    load_credentials,
    parse_env_file,
)

SECRET = "s3cr3t-pass-should-never-leak"
GOOD = {LOGIN_KEY: "12345678", PASSWORD_KEY: SECRET, SERVER_KEY: "MetaQuotes-Demo"}


def _write_env(path: Path, *, mode: int = 0o600, values: dict[str, str] | None = None) -> Path:
    payload = dict(GOOD if values is None else values)
    path.write_text("\n".join(f"{k}={v}" for k, v in payload.items()) + "\n", encoding="utf-8")
    os.chmod(path, mode)
    return path


# -- parsing ---------------------------------------------------------------- #
def test_parse_env_file_handles_comments_quotes_and_export(tmp_path):
    path = tmp_path / "creds.env"
    path.write_text(
        "# a comment\n"
        "\n"
        "export MT5_LOGIN=42\n"
        'MT5_PASSWORD="quoted secret"\n'
        "MT5_SERVER='MetaQuotes-Demo'\n"
        "IGNORED_LINE\n",
        encoding="utf-8",
    )
    values = parse_env_file(path)
    assert values[LOGIN_KEY] == "42"
    assert values[PASSWORD_KEY] == "quoted secret"
    assert values[SERVER_KEY] == "MetaQuotes-Demo"


def test_parse_env_file_missing_raises(tmp_path):
    with pytest.raises(CredentialsError):
        parse_env_file(tmp_path / "does-not-exist.env")


# -- loading ---------------------------------------------------------------- #
def test_load_from_environment_only():
    creds = load_credentials(environ=dict(GOOD))
    assert isinstance(creds, MT5Credentials)
    assert creds.login == 12345678
    assert creds.server == "MetaQuotes-Demo"
    assert creds.password == SECRET


def test_env_file_overrides_environment(tmp_path):
    path = _write_env(tmp_path / "creds.env", values={**GOOD, LOGIN_KEY: "999"})
    creds = load_credentials(path, environ=dict(GOOD))
    assert creds is not None
    assert creds.login == 999


def test_missing_credentials_fail_closed():
    with pytest.raises(CredentialsError):
        load_credentials(environ={LOGIN_KEY: "1"})


def test_require_false_returns_none_instead_of_raising():
    assert load_credentials(environ={}, require=False) is None


def test_non_integer_login_rejected():
    with pytest.raises(CredentialsError):
        load_credentials(environ={**GOOD, LOGIN_KEY: "not-a-number"})


def test_non_positive_login_rejected():
    with pytest.raises(CredentialsError):
        load_credentials(environ={**GOOD, LOGIN_KEY: "0"})


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits only")
def test_insecure_permissions_rejected(tmp_path):
    path = _write_env(tmp_path / "creds.env", mode=0o644)
    with pytest.raises(CredentialsError):
        load_credentials(path, environ={})


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits only")
def test_owner_only_permissions_accepted(tmp_path):
    path = _write_env(tmp_path / "creds.env", mode=0o600)
    creds = load_credentials(path, environ={})
    assert creds is not None and creds.login == 12345678


# -- secret hygiene --------------------------------------------------------- #
def test_password_never_rendered():
    creds = MT5Credentials(login=12345678, password=SECRET, server="MetaQuotes-Demo")
    assert SECRET not in repr(creds)
    assert SECRET not in str(creds)
    assert "***" in repr(creds)


def test_log_fields_and_asdict_are_secret_free():
    creds = MT5Credentials(login=12345678, password=SECRET, server="MetaQuotes-Demo")
    for payload in (creds.log_fields(), creds.asdict()):
        rendered = repr(payload)
        assert SECRET not in rendered
        assert "password" not in payload
        assert payload["login"] == 12345678
        assert payload["server"] == "MetaQuotes-Demo"
