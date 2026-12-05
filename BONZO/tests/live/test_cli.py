"""CLI surface tests (spec §6, §7).

Only argument parsing and the pre-flight refusals are exercised here; the
terminal-touching commands require a real MT5 install and are covered by the
EC2 deployment tests.
"""

from __future__ import annotations

import pytest

from bonzo.live.cli import main, parse_args


def test_default_command_is_run():
    args = parse_args(["--config", "cfg.json"])
    assert args.command == "run"


def test_validate_only_alias_selects_validate():
    args = parse_args(["--config", "cfg.json", "--validate-only"])
    assert args.validate_only is True


def test_demo_order_without_volume_refuses():
    # No MT5 install is needed: the volume guard runs first.
    assert main(["demo-order", "--config", "cfg.json"]) == 3


def test_cleanup_without_record_id_refuses():
    assert main(["cleanup", "--config", "cfg.json"]) == 3


def test_command_choices_rejected():
    with pytest.raises(SystemExit):
        parse_args(["nonsense", "--config", "cfg.json"])
