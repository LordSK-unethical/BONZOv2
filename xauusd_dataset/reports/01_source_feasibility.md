# 01 - Source Availability & Feasibility Report

Generated: 2026-12-03 20:55 UTC

## 1. Objective

Acquire genuine XAUUSD M5 OHLCV history and test whether 5,000,000 non-synthetic records are attainable.

## 2. Sources investigated

| Source | Access tested | XAUUSD coverage | M5 depth | Volume | Verdict |
|---|---|---|---|---|---|
| **Dukascopy Bank freeserv** | HTTP JSON API, no account | 2003-05-05 -> present | unlimited (paged) | provider-native | **selected** |
| MetaTrader 5 - WinProfx-Live | local terminal + Python API | daily from 2010-02-02 | ~2025-07-09 -> present, 100,000 bars (terminal cap) | broker tick volume | cross-check only |
| Pepperstone | no accessible login/API on this machine | n/a | n/a | n/a | not accessible |
| HistData.com | web form (fragile POST token) | ~2009 -> present | M1 only | tick volume | covered by Dukascopy, not used |
| Yahoo Finance `GC=F` | public endpoint | 60 days of 5m | 60 days | futures contract volume | insufficient / wrong instrument |
| OANDA, FXCM, Polygon, Databento, Refinitiv | account or paid | n/a | n/a | n/a | not used (no account / paid) |
| LBMA, Stooq | public | daily only | none | n/a | insufficient timeframe |

## 3. Measured coverage of the selected source

- First genuine candle: **2003-05-05T00:00:00+00:00**
- Last genuine candle: **2026-12-03T20:25:00+00:00**
- Calendar span: **23.58 years**
- Rows retained: **1,700,699**
- Raw pages archived: **295** (29.0 MB gzip)

### Bars per calendar year

| year | candles | days_covered | first_close | last_close |
| --- | --- | --- | --- | --- |
| 2003 | 35688 | 203 | 340.51 | 415.13 |
| 2004 | 65511 | 314 | 414.64 | 437.56 |
| 2005 | 72204 | 316 | 437.43 | 515.43 |
| 2006 | 74904 | 313 | 515.76 | 635.85 |
| 2007 | 76851 | 350 | 636.16 | 833.05 |
| 2008 | 78236 | 362 | 833.01 | 879.89 |
| 2009 | 78019 | 361 | 880.03 | 1096.09 |
| 2010 | 77791 | 365 | 1096.07 | 1420.39 |
| 2011 | 77908 | 362 | 1418.92 | 1564.8 |
| 2012 | 76863 | 314 | 1564.95 | 1674.77 |
| 2013 | 70795 | 311 | 1673.12 | 1205.39 |
| 2014 | 70572 | 310 | 1203.94 | 1183.7 |
| 2015 | 70856 | 311 | 1184.09 | 1060.88 |
| 2016 | 70883 | 310 | 1064.86 | 1150.31 |
| 2017 | 70592 | 309 | 1152.03 | 1302.62 |
| 2018 | 70843 | 312 | 1302.97 | 1282.18 |
| 2019 | 70859 | 312 | 1281.45 | 1516.92 |
| 2020 | 71117 | 312 | 1520.5 | 1897.76 |
| 2021 | 70878 | 310 | 1908.85 | 1829.06 |
| 2022 | 70941 | 310 | 1830.51 | 1823.46 |
| 2023 | 70638 | 309 | 1826.74 | 2062.69 |
| 2024 | 71172 | 313 | 2065.21 | 2624.26 |
| 2025 | 70906 | 312 | 2624.9 | 4318.68 |
| 2026 | 65672 | 288 | 4326.8 | 3748.71 |

## 4. Feasibility of 5,000,000 rows

XAUUSD trades about 23 hours per day, 5 days per week (276 M5 candles per full trading day, ~70,000-78,000 per year).

| Calculation | Result |
|---|---|
| 5,000,000 candles x 5 minutes | 25,000,000 minutes |
| Continuous trading time required | **47.6 years, 24/7** |
| Calendar time required at 24/5 | **~66.5 years** |
| Electronic M5 spot-gold history that exists | **23.6 years (2003-05-05 -> 2026-12-03)** |
| Maximum genuine rows obtainable | **1,700,699** |
| Target reached | **34.0%** |
| Rows that would have to be invented | 3,299,301 |

**Verdict: 5,000,000 M5 rows is not achievable from genuine data.** The complete electronic history of XAUUSD M5 contains approximately 1,700,699 candles. Any larger number requires synthetic rows, duplicated timestamps, mixed broker feeds or a different timeframe - all excluded by the project rules.

Validation of completeness: a 24/5 calendar over the same span would contain ~1,772,022 M5 slots; the dataset holds 96.0% of them. The remainder is closed-market time (holidays, early closes) and the sparse 2003-2005 era.

## 5. Why Dukascopy

- Only free, scriptable source with >20 years of spot XAUUSD M5 history.
- Native UTC timestamps, no DST ambiguity, consistent 5-minute grid.
- Transparent tick-derived OHLC, immutable raw pages can be archived.
- MetaTrader 5 (WinProfx) cannot satisfy the depth requirement: its server returns daily data from 2010 but M5 only for roughly the last 17 months.

## 6. Limitations

- Single provider (Dukascopy BID). Broker quotes differ; MT5 differences are quantified in `03_provenance.md`.
- Volume is Dukascopy provider-native, not exchange real volume.
- 2003-2005 is sparsely traded; those gaps are genuine and preserved.
- 628 flat candles (open=high=low=close) exist in the source and are retained.
- Dukascopy contains some Saturday candles in 2005-2011; they are preserved as source-specific weekend sessions and documented, not deleted.
