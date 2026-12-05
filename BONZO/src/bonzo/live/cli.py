"""Unified CLI for the BONZO Level 1 deployment (spec §6, §7, §9, §10).

Commands::

    python -m bonzo validate      --config <cfg> [--env-file <env>]
    python -m bonzo run           --config <cfg> [--env-file <env>]
    python -m bonzo demo-order    --config <cfg> --volume 0.01 --direction BUY --confirm-demo-order
    python -m bonzo cleanup       --config <cfg> --record-id <id> --confirm-cleanup
    python -m bonzo reconcile     --config <cfg>
    python -m bonzo status        --config <cfg>

The default command is ``run``; ``--validate-only`` is accepted as a backwards
compatible alias for ``validate``.  Credentials are read from ``--env-file`` or
the process environment and are never logged.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

from .config import Level1Config
from .credentials import CredentialsError, load_credentials
from .demo_execution import DEFAULT_TEST_MAGIC, DemoExecutionError, DemoExecutor
from .mt5_interface import RealMT5
from .reconciliation import ExecutionStateStore, Reconciler
from .resources import render as render_resources
from .resources import snapshot as resource_snapshot
from .startup import StartupValidator

DEFAULT_STATE_DIR = "BONZO/state"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bonzo", description="BONZO Level 1 XAUUSD M5 trading bot")
    parser.add_argument("command", nargs="?", default="run",
                        choices=["validate", "run", "demo-order", "cleanup", "reconcile", "status"])
    parser.add_argument("--config", required=True, help="Path to a Level1Config JSON file.")
    parser.add_argument("--mt5-path", default=None, help="Explicit path to terminal64.exe (rarely needed).")
    parser.add_argument("--env-file", default=None, help="Protected credentials file (chmod 600).")
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR, help="Directory for durable execution state.")
    parser.add_argument("--server", default=None, help="Expected broker server name (extra validation).")
    parser.add_argument("--validate-only", action="store_true", help="Alias for the 'validate' command.")

    # demo-order / cleanup
    parser.add_argument("--volume", type=float, default=None, help="Explicit test volume for demo-order.")
    parser.add_argument("--direction", default="BUY", choices=["BUY", "SELL"], help="Demo order direction.")
    parser.add_argument("--test-magic", type=int, default=DEFAULT_TEST_MAGIC, help="Dedicated demo test magic.")
    parser.add_argument("--confirm-demo-order", action="store_true", help="Required to place the demo order.")
    parser.add_argument("--record-id", default=None, help="Execution record id for cleanup.")
    parser.add_argument("--confirm-cleanup", action="store_true", help="Required to close the test position.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON where applicable.")
    return parser.parse_args(argv)


def _build_mt5(args: argparse.Namespace):
    """Create the MT5 adapter using credentials if they are available."""

    credentials = load_credentials(args.env_file, require=False)
    if credentials is None:
        return RealMT5(args.mt5_path), None
    mt5 = RealMT5(
        args.mt5_path,
        login=credentials.login,
        password=credentials.password,
        server=credentials.server,
    )
    return mt5, credentials


def _load_config(path: str) -> Level1Config | None:
    try:
        return Level1Config.load(path)
    except Exception as exc:  # noqa: BLE001 - report and let validation continue
        print(f"config error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def _state_store(args: argparse.Namespace) -> ExecutionStateStore:
    return ExecutionStateStore(Path(args.state_dir) / "execution_state.json")


# -- commands --------------------------------------------------------------- #
def cmd_validate(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    mt5, credentials = _build_mt5(args)
    expected_server = credentials.server if credentials else args.server
    report = StartupValidator(config, mt5, expected_server=expected_server).run()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print(report.render())
    return 0 if report.passed else 2


def cmd_run(args: argparse.Namespace) -> int:
    from .engine import BonzoLevel1Engine
    from .logging_utils import setup_logging

    config = _load_config(args.config)
    if config is None:
        return 1
    mt5, _ = _build_mt5(args)
    logger = setup_logging(config.logging)

    engine = BonzoLevel1Engine.build(config, mt5=mt5, logger=logger)

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("shutdown_signal", "shutdown signal received", signal=signum)
        engine.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        engine.run_forever()
    finally:
        engine.shutdown()
    return 0


def cmd_demo_order(args: argparse.Namespace) -> int:
    if args.volume is None:
        print("demo-order error: --volume is required (no lot size is invented)", file=sys.stderr)
        return 3
    config = _load_config(args.config)
    if config is None:
        return 1
    mt5, _ = _build_mt5(args)
    if not mt5.initialize():
        code, message = mt5.last_error()
        print(f"demo-order error: MT5 initialize failed ({code}): {message}", file=sys.stderr)
        return 1
    from .logging_utils import setup_logging

    logger = setup_logging(config.logging)
    store = _state_store(args)
    executor = DemoExecutor(mt5, config.mt5, logger, store, test_magic=args.test_magic)
    try:
        result = executor.submit(args.direction, float(args.volume), confirmed=bool(args.confirm_demo_order))
    except DemoExecutionError as exc:
        print(f"demo-order refused: {exc}", file=sys.stderr)
        return 3
    payload = result.to_dict()
    print(json.dumps(payload, indent=2, default=str) if args.json else _render_demo_result(payload))
    if result.ok and result.record is not None:
        print(f"record_id={result.record.record_id}  (use this id for cleanup)")
    return 0 if result.ok else 3


def cmd_cleanup(args: argparse.Namespace) -> int:
    if not args.record_id:
        print("cleanup error: --record-id is required", file=sys.stderr)
        return 3
    config = _load_config(args.config)
    if config is None:
        return 1
    mt5, _ = _build_mt5(args)
    if not mt5.initialize():
        code, message = mt5.last_error()
        print(f"cleanup error: MT5 initialize failed ({code}): {message}", file=sys.stderr)
        return 1
    from .logging_utils import setup_logging

    logger = setup_logging(config.logging)
    store = _state_store(args)
    executor = DemoExecutor(mt5, config.mt5, logger, store, test_magic=args.test_magic)
    try:
        result = executor.cleanup(args.record_id, confirmed=bool(args.confirm_cleanup))
    except DemoExecutionError as exc:
        print(f"cleanup refused: {exc}", file=sys.stderr)
        return 3
    payload = result.to_dict()
    print(json.dumps(payload, indent=2, default=str) if args.json else _render_demo_result(payload))
    return 0 if result.ok else 3


def cmd_reconcile(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    if config is None:
        return 1
    mt5, _ = _build_mt5(args)
    if not mt5.initialize():
        code, message = mt5.last_error()
        print(f"reconcile error: MT5 initialize failed ({code}): {message}", file=sys.stderr)
        return 1
    from .logging_utils import setup_logging

    logger = setup_logging(config.logging)
    store = _state_store(args)
    reconciler = Reconciler(mt5, config.mt5, logger)
    report = reconciler.reconcile(store)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print(report.render())
    return 0 if report.ok else 4


def cmd_status(args: argparse.Namespace) -> int:
    store = _state_store(args)
    payload = {
        "halted": store.halted,
        "halt_reason": store.halt_reason,
        "records": len(store.records()),
        "open_records": [
            {"record_id": r.record_id, "state": r.state, "position_id": r.position_id, "direction": r.direction}
            for r in store.open_records()
        ],
        "resources": resource_snapshot().to_dict(),
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print("BONZO status")
        print("-" * 48)
        print(f"  halted:        {store.halted}")
        if store.halted:
            print(f"  halt_reason:   {store.halt_reason}")
        print(f"  records:       {len(store.records())}")
        print(f"  open records:  {len(store.open_records())}")
        print(render_resources(resource_snapshot()))
    return 0


def _render_demo_result(payload: dict) -> str:
    lines = ["BONZO demo execution", "-" * 48, f"  ok:      {payload['ok']}", f"  stage:   {payload['stage']}", f"  message: {payload['message']}"]
    position = payload.get("position")
    if position:
        lines.append(
            f"  position ticket={position['ticket']} {position['symbol']} "
            f"vol={position['volume']} open={position['price_open']}"
        )
    deal = payload.get("deal")
    if deal:
        lines.append(f"  deal ticket={deal['ticket']} order={deal['order']} position_id={deal['position_id']}")
    record = payload.get("record")
    if record:
        lines.append(f"  record id={record['record_id']} state={record['state']}")
    return "\n".join(lines)


_COMMANDS = {
    "validate": cmd_validate,
    "run": cmd_run,
    "demo-order": cmd_demo_order,
    "cleanup": cmd_cleanup,
    "reconcile": cmd_reconcile,
    "status": cmd_status,
}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.validate_only:
        args.command = "validate"
    try:
        return _COMMANDS[args.command](args)
    except CredentialsError as exc:
        print(f"credential error: {exc}", file=sys.stderr)
        return 1
