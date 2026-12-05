"""Startup validation tests (spec §6).

Every check is exercised through the real :class:`StartupValidator` with a
deterministic mock terminal.  Failure paths must keep the bot's trading
disabled (i.e. the overall report must be ``FAIL``).
"""

from __future__ import annotations

from bonzo.live.config import Level1Config, LoggingConfig, ModelPaths, MT5Config
from bonzo.live.features import LiveFeatureEngine
from bonzo.live.mt5_interface import (
    ACCOUNT_TRADE_MODE_REAL,
    AccountInfo,
    SymbolInfo,
    Tick,
)
from bonzo.live.startup import CHECKS, STATUS_FAIL, STATUS_PASS, StartupValidator, run_validation

from mock_mt5 import MockMT5, make_candles

WINDOW = 800
WARMUP = 800


def _config(tmp_path, model_paths, **overrides) -> Level1Config:
    mt5 = dict(
        symbol="XAUUSD",
        window_bars=WINDOW,
        warmup_bars=WARMUP,
        trading_enabled=False,
        demo_only=True,
    )
    mt5.update(overrides)
    return Level1Config(
        model=model_paths,
        mt5=MT5Config(**mt5),
        logging=LoggingConfig(console=False, log_dir=str(tmp_path / "logs")),
    )


def _seeded_mock(**kwargs) -> MockMT5:
    candles = make_candles(1000)
    forming = make_candles(1, start=candles[-1].time + 300)[0]
    kwargs.setdefault("candles", candles)
    kwargs.setdefault("forming", forming)
    return MockMT5(**kwargs)


def _run(tmp_path, model_paths, mock, test_logger, **overrides):
    config = _config(tmp_path, model_paths, **overrides)
    return StartupValidator(config, mock, test_logger).run()


def _by_key(report):
    return {check.key: check for check in report.checks}


# -- happy path ------------------------------------------------------------- #
def test_full_startup_validation_passes(tmp_path, model_paths, test_logger):
    report = _run(tmp_path, model_paths, _seeded_mock(), test_logger)
    assert report.passed, report.render()
    assert len(report.checks) == len(CHECKS)
    assert all(check.status == STATUS_PASS for check in report.checks), report.render()
    assert report.failures == ()


def test_report_exposes_all_checks_in_spec_order(tmp_path, model_paths, test_logger):
    report = _run(tmp_path, model_paths, _seeded_mock(), test_logger)
    assert [c.key for c in report.checks] == [key for key, _, _ in CHECKS]
    payload = report.to_dict()
    assert payload["passed"] is True
    assert payload["failures"] == []
    assert "overall: PASS" in report.render()


# -- configuration / model -------------------------------------------------- #
def test_missing_model_artifact_fails(tmp_path, model_paths, test_logger):
    models = tmp_path / "models"
    models.mkdir()
    for name in ("random_forest.joblib", "feature_manifest.json", "class_mapping.json", "training_metadata.json"):
        (models / name).write_text("{}", encoding="utf-8")
    (tmp_path / "training_config.json").write_text("{}", encoding="utf-8")
    placeholder = ModelPaths.from_experiment_dir(tmp_path)
    (models / "class_mapping.json").unlink()

    report = _run(tmp_path, placeholder, _seeded_mock(), test_logger)
    checks = _by_key(report)
    assert checks["model_artifact"].status == STATUS_FAIL
    assert checks["model_loads"].status != STATUS_PASS
    assert report.passed is False


def test_missing_config_fails(tmp_path, model_paths, test_logger):
    report = StartupValidator(None, _seeded_mock(), test_logger).run()
    assert _by_key(report)["config_loads"].status == STATUS_FAIL
    assert report.passed is False


def test_feature_parity_failure_blocks_inference(tmp_path, model_paths, test_logger, monkeypatch):
    import pandas as pd

    def _bad_build(self, frame, raw_pivots):  # noqa: ANN001
        return pd.DataFrame({"wrong_column": [1.0, 2.0, 3.0]})

    monkeypatch.setattr(LiveFeatureEngine, "build", _bad_build)
    report = _run(tmp_path, model_paths, _seeded_mock(), test_logger)
    checks = _by_key(report)
    assert checks["feature_parity"].status == STATUS_FAIL
    assert checks["inference"].status != STATUS_PASS
    assert report.passed is False


# -- terminal / account ----------------------------------------------------- #
def test_terminal_init_failure_fails(tmp_path, model_paths, test_logger):
    report = _run(tmp_path, model_paths, _seeded_mock(init_ok=False), test_logger)
    checks = _by_key(report)
    assert checks["terminal_reachable"].status == STATUS_FAIL
    assert report.passed is False


def test_live_account_is_rejected(tmp_path, model_paths, test_logger):
    account = AccountInfo(
        login=1,
        server="Live-Server",
        currency="USD",
        leverage=100,
        trade_mode=ACCOUNT_TRADE_MODE_REAL,
    )
    report = _run(tmp_path, model_paths, _seeded_mock(account=account), test_logger)
    checks = _by_key(report)
    assert checks["demo_account"].status == STATUS_FAIL
    assert report.passed is False


def test_broker_server_mismatch_fails(tmp_path, model_paths, test_logger):
    # expected_server is a validator argument, not a config field.
    config = _config(tmp_path, model_paths)
    report = StartupValidator(config, _seeded_mock(), test_logger, expected_server="Some-Other-Server").run()
    assert _by_key(report)["broker_server"].status == STATUS_FAIL
    assert report.passed is False


# -- symbol / market data --------------------------------------------------- #
def test_invalid_symbol_fails(tmp_path, model_paths, test_logger):
    info = SymbolInfo(
        name="XAUUSD",
        description="",
        digits=2,
        point=0.01,
        spread=20,
        trade_contract_size=100.0,
        trade_mode=0,
    )
    report = _run(tmp_path, model_paths, _seeded_mock(symbol_info=info), test_logger)
    assert _by_key(report)["symbol_tradable"].status == STATUS_FAIL
    assert report.passed is False


def test_missing_quote_fails(tmp_path, model_paths, test_logger):
    bad_tick = Tick(time=1_700_000_000, bid=0.0, ask=0.0, last=0.0, volume=0)
    report = _run(tmp_path, model_paths, _seeded_mock(tick=bad_tick), test_logger)
    assert _by_key(report)["market_data"].status == STATUS_FAIL
    assert report.passed is False


def test_insufficient_history_fails(tmp_path, model_paths, test_logger):
    report = _run(tmp_path, model_paths, MockMT5(candles=make_candles(100)), test_logger)
    checks = _by_key(report)
    assert checks["history_available"].status == STATUS_FAIL
    assert report.passed is False


def test_run_validation_wrapper_matches_validator(tmp_path, model_paths, test_logger):
    config = _config(tmp_path, model_paths)
    report = run_validation(config, _seeded_mock(), test_logger)
    assert report.passed is True
