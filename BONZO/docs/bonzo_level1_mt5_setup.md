# BONZO Level 1 — MetaTrader 5 terminal setup

The bot never logs in to a broker itself. It connects to an **already running**
MetaTrader 5 terminal via the terminal's local Python API. This document covers
installing and preparing that terminal.

---

## 1. Why the Python version matters

The official `MetaTrader5` PyPI package is the bridge between Python and the
terminal. At the time of writing it publishes wheels **only for Python 3.13** on
Windows. Therefore:

- The **live entry point** must run on **Python 3.13**.
- The **training pipeline and the automated test suite** can run on any supported
  interpreter; the tests use a mocked MT5 interface and do not need the package.

`bonzo.live.mt5_interface.RealMT5` defers the `import MetaTrader5` until the
first live connection, so importing the package on another interpreter is safe.

---

## 2. Install the terminal (Windows)

1. Download the MT5 terminal from your broker (a **demo** account is sufficient
   for Level 1) or from the MetaQuotes site.
2. Install and launch it, then **log in to your demo account**.
3. In the terminal, enable algorithmic trading:
   **Tools → Options → Expert Advisors →** check **"Allow algorithmic trading"**
   (sometimes shown as "Allow automated trading"). The Python API respects this
   switch; if it is off, `order_send` is rejected.
4. Open the **Market Watch** and make sure the symbol **XAUUSD** is visible.
   If your broker names it differently (e.g. `XAUUSD.m`, `GOLD`), set that exact
   name in the config's `mt5.symbol`.
5. Optionally enable historical data: right-click the XAUUSD M5 chart and scroll
   back so the terminal downloads M5 history. The bot requests ≥ `warmup_bars`
   completed candles at startup.

> The terminal must stay **running and logged in** the whole time the bot runs.

---

## 3. Install the Python bridge

On the machine that runs the bot (Python 3.13, typically the same Windows host as
the terminal):

```powershell
py -3.13 -m venv .venv-live
.\.venv-live\Scripts\python.exe -m pip install -e ".[live]"
```

Verify the bridge can see the terminal:

```powershell
.\.venv-live\Scripts\python.exe -c "import MetaTrader5 as mt5; print(mt5.initialize()); print(mt5.terminal_info()); print(mt5.account_info())"
```

You should see the terminal path, `connected: True`, and your **demo** account.

---

## 4. Linux / macOS via Wine (alternative)

The MetaTrader5 Python package does not run natively on Linux/macOS. The
supported pattern is the `mt5linux` bridge: run MT5 under Wine with its bundled
Python, expose the RPC bridge, and connect from Linux.

```bash
python -m pip install mt5linux
# Start the Wine-side MT5 + rpyc server following the mt5linux instructions,
# then point the bot at the bridge host/port.
```

Because `RealMT5` uses the native `MetaTrader5` module by default, using Wine
requires wiring the bridge into `bonzo.live.mt5_interface.RealMT5` (or supplying
a custom `MT5Interface` implementation) — the interface is a `Protocol`, so any
object implementing it can be passed to `BonzoLevel1Engine.build(config, mt5=...)`.
For Level 1 forward testing the recommended path is a native Windows host.

---

## 5. Multiple independent instances

The intended deployment is one terminal + one Python process per instance, each
with its own:

- config file (`level1.<instance>.json`),
- `mt5.magic` (unique per instance),
- `logging.log_dir` (separate log directory),
- demo account (optional, but isolates exposure).

`RealMT5` (and therefore `mt5.initialize`) connects to **one** terminal. To run
several instances against different terminals, run each process in an environment
whose MT5 installation/path resolves to the intended terminal (see
`--mt5-path` in the entry point, or separate Wine prefixes).

---

## 6. Startup checklist

Before enabling `trading_enabled`:

- [ ] Terminal is running and logged in to a **demo** account.
- [ ] "Allow algorithmic trading" is enabled in the terminal.
- [ ] `XAUUSD` (or your broker's exact name) is in Market Watch and tradeable.
- [ ] `python scripts/run_bonzo_level1.py --config <cfg> --validate-only` exits 0.
- [ ] `mt5.symbol`, `mt5.magic`, `mt5.lot`, `mt5.max_spread_points` are set for
      your broker's contract specification.
- [ ] You have read `docs/bonzo_level1_known_limitations.md`.
