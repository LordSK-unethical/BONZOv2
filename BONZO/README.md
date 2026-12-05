# BONZO Level 1 — AI-assisted XAUUSD M5 trading bot

BONZO Level 1 is an integrated, modular Python trading bot that connects to a
running MetaTrader 5 terminal and trades **XAUUSD M5**. It consumes the existing
four-class structural-leg Random Forest, interprets market structure, validates
Fibonacci AOI (area-of-interest) setups, produces a BUY/SELL interpretation and
executes trades with position management and reversal.

> **The model predicts structural movement, not trading decisions.** The Random
> Forest output is a *structural class*, never an order instruction. The bot's
> strategy layer is the only place that turns structure into a direction.

The existing model, training artifacts and dataset are **read-only** and are not
retrained, modified or overwritten by anything in this package.

---

## 1. Pipeline

```
MT5 market data
  -> rolling candle manager        (data.py)
  -> feature engineering           (features.py)
  -> Random Forest inference       (inference.py)
  -> structural intelligence       (structure.py)
  -> Fibonacci AOI validation      (fibonacci.py)
  -> counter-trend / conflict      (strategy.py)
  -> final BUY / SELL              (strategy.py)
  -> position management           (execution.py)
  -> MT5 execution                 (execution.py)
```

Each module is independently testable; `engine.py` orchestrates one cycle per
newly completed candle.

---

## 2. Requirements

| Component | Requirement |
|---|---|
| OS for live bot | Windows with a MetaTrader 5 terminal, **or** Linux/Mac via Wine + `mt5linux` |
| Python for the **live bot** | **3.13** — the `MetaTrader5` PyPI package publishes wheels for 3.13 only |
| Python for **tests / tooling** | any supported interpreter (3.10+) with the deps below |
| Runtime libs | `numpy`, `pandas`, `scikit-learn`, `joblib`, `pyarrow` |
| Live lib | `MetaTrader5` (only imported by `mt5_interface.RealMT5`) |

The bot code imports cleanly on any interpreter. Calling `RealMT5()` on a
non-3.13 interpreter raises `RuntimeError: MetaTrader5 is not installed. The live
bot must run on Python 3.13.`

---

## 3. Installation

```bash
cd "BONZO"

# Editable install with the live + test + ml extras
python -m pip install -e ".[live,test,ml]"
```

For the test/tooling interpreter you can omit the `live` extra (MetaTrader5 is
not needed to run the automated suite — the suite uses a mocked MT5 interface).

The extras are declared in [`pyproject.toml`](pyproject.toml):

- `live` → `MetaTrader5>=5.0.45`
- `test` → `pytest`, `pyarrow`, `scikit-learn`, `joblib`
- `ml`   → `pyarrow`, `scikit-learn`, `joblib`

---

## 4. Configuration

Copy the template and edit it:

```bash
cp BONZO/config/level1.example.json BONZO/config/level1.json
```

[`config/level1.example.json`](config/level1.example.json) lists every setting.
Key safety defaults out of the box:

| Field | Default | Meaning |
|---|---|---|
| `mt5.trading_enabled` | `false` | **No orders are sent until you set this to `true`** |
| `mt5.demo_only` | `true` | Live accounts are refused; the bot fails closed |
| `mt5.allow_counter_trend` | `true` | Counter-trend RF classes allowed (spec §8) |
| `mt5.window_bars` | `800` | Inference window (≥ 800 enforced) |
| `mt5.warmup_bars` | `5000` | Feature warm-up history (≥ `window_bars`; see the parity report) |
| `mt5.aoi_price_reference` | `completed_close` | Price used for AOI membership (`completed_close` or `live`) |

**No credentials are stored here.** The MT5 terminal must already be running and
logged in; the bot only connects to the running terminal.

---

## 5. Running

```bash
# Validate startup (connect, seed the window, check schema + model), then exit.
python BONZO/scripts/run_bonzo_level1.py --config BONZO/config/level1.json --validate-only

# Run the live loop (Ctrl-C / SIGTERM triggers a clean shutdown).
python BONZO/scripts/run_bonzo_level1.py --config BONZO/config/level1.json
```

The entry point lives at [`scripts/run_bonzo_level1.py`](scripts/run_bonzo_level1.py).
Always run `--validate-only` first.

---

## 6. Tests

```bash
cd "BONZO"
python -m pytest tests/live -q
```

The live suite uses a mocked MT5 interface and **never sends real orders**.
See [`docs/bonzo_level1_test_report.md`](docs/bonzo_level1_test_report.md).

---

## 7. Documentation

| Document | Contents |
|---|---|
| [docs/bonzo_level1_implementation_plan.md](docs/bonzo_level1_implementation_plan.md) | Module architecture, component design, resolved decisions |
| [docs/bonzo_level1_mt5_setup.md](docs/bonzo_level1_mt5_setup.md) | MetaTrader 5 terminal setup (Windows / Wine) |
| [docs/bonzo_level1_demo_deployment.md](docs/bonzo_level1_demo_deployment.md) | Running independent demo instances |
| [docs/bonzo_level1_strategy_decision_flow.md](docs/bonzo_level1_strategy_decision_flow.md) | Exact strategy decision flow (RF, BOS/CHoCH, AOI, counter-trend) |
| [docs/bonzo_level1_feature_parity_report.md](docs/bonzo_level1_feature_parity_report.md) | Live-vs-training feature parity + warm-up requirement |
| [docs/bonzo_level1_test_report.md](docs/bonzo_level1_test_report.md) | Automated test results |
| [docs/bonzo_level1_known_limitations.md](docs/bonzo_level1_known_limitations.md) | Known limitations and unresolved strategy decisions |

---

## 8. Safety

- **Demo-only by default.** Live-account trading is refused unless
  `demo_only=false` is explicitly configured *and* the account is verified.
- **Trading disabled by default.** `trading_enabled=false` must be changed
  explicitly before any order is authorized.
- The bot manages **only** positions carrying its configured `magic` number and
  symbol; unrelated manual positions are never touched.
- Order results are validated against MT5 return codes and reconciled against
  actual positions — a successful Python call is never assumed to be an executed
  order.

Research / educational use. Trade at your own risk.
