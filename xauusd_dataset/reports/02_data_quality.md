# 02 - Data Quality Summary

Generated: 2026-12-03 20:55 UTC

Rows: **1,700,699**  |  2003-05-05T00:00:00+00:00 -> 2026-12-03T20:25:00+00:00

Full detail: `validation/quality_report.md`.

## Integrity checks

| check | violations |
| --- | --- |
| null_cells | 0 |
| non_finite_prices | 0 |
| non_finite_volume | 0 |
| non_positive_prices | 0 |
| negative_volume | 0 |
| high_below_open | 0 |
| high_below_close | 0 |
| low_above_open | 0 |
| low_above_close | 0 |
| high_below_low | 0 |
| off_grid_timestamps | 0 |
| duplicate_timestamps | 0 |
| ordering_violations | 0 |
| zero_range_candles | 628 |

## Gaps

| class | gaps | total_hours | max_hours |
| --- | --- | --- | --- |
| weekend | 991 | 48605.8 | 76.5 |
| holiday_or_suspension | 366 | 10432.2 | 44.1 |
| intraday_thin | 18324 | 3633.6 | 0.4 |
| daily_session_break | 3140 | 3571.2 | 2.9 |
| unexpected_gap | 1442 | 786.8 | 0.8 |

Weekend gaps are genuine market closures. Intraday gaps are flagged and preserved, never filled.

## Suspicious price moves

- Flagged jumps (|robust z| > 8 or |return| > 2%): **7,412**
- Flagged abnormal ranges: **410**
- Rows carrying any audit flag: **7,467** (0.4%)
- Nothing was deleted; flagged rows are in `validation/flagged_rows.parquet`.

Largest 10 absolute returns:

| timestamp | prev_close | close | return_pct | robust_z | gap_minutes |
| --- | --- | --- | --- | --- | --- |
| 2005-10-08 07:55 | 456.065 | 440.108 | -3.562 | -85.74 | 5.0 |
| 2005-10-15 10:55 | 454.679 | 440.456 | -3.178 | -76.51 | 5.0 |
| 2026-03-23 11:05 | 4282.205 | 4406.475 | 2.861 | 68.87 | 5.0 |
| 2005-10-15 14:55 | 455.24 | 468.268 | 2.822 | 67.93 | 5.0 |
| 2015-07-20 01:25 | 1131.108 | 1102.659 | -2.547 | -61.33 | 5.0 |
| 2021-08-08 22:55 | 1719.695 | 1681.698 | -2.234 | -53.79 | 5.0 |
| 2008-10-16 13:35 | 834.682 | 816.46 | -2.207 | -53.14 | 5.0 |
| 2026-02-02 01:05 | 4755.255 | 4653.965 | -2.153 | -51.83 | 5.0 |
| 2013-09-18 18:00 | 1312.632 | 1339.493 | 2.026 | 48.77 | 5.0 |
| 2013-10-17 07:55 | 1293.927 | 1320.257 | 2.014 | 48.5 | 5.0 |

## Coverage anomalies

- Days covered: **7,589**
- Days below 50% of their weekday median: **85** (holidays, early closes, thin early era)
- Flat candles (open=high=low=close): **628**
- Saturday candles: **3,648** in 2005 and 2007-2011; a few carry extreme prints (e.g. 2005-10-08). They are source records, preserved and flagged.

## Independent MT5 cross-check

- Overlapping bars: **98,898**
- Correlation: **0.9999995**
- Median difference: **$0.245** (0.60 bps)
- 95% absolute difference: **$0.50**

## Artefacts

- `validation/gaps.csv`, `gap_summary.csv`
- `validation/jumps.csv`, `abnormal_ranges.csv`
- `validation/flagged_rows.parquet`
- `validation/daily_coverage.csv`, `yearly_stats.csv`
- `validation/summary.json`
