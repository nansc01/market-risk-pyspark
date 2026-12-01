# Data contract

## Bronze

**bronze_prices**: one row per ticker, trade date and ingest version, as received.

| Column | Type | Notes |
|---|---|---|
| trade_date | date | Business day |
| ticker | string | Instrument identifier |
| asset_class | string | Equity, Rates, FX, Commodity |
| close_price | double | May be null or invalid in the raw feed |
| _ingest_seq | long | Version number; higher = later correction |
| _source, _ingested_at | string, timestamp | Lineage metadata |

**bronze_positions**: desk, ticker, quantity (double; negative = short).

## Silver

**silver_prices**: exactly one valid row per (ticker, trade_date).

- Latest `_ingest_seq` wins.
- `close_price` must be non-null and > 0. Failing rows go to `silver_rejected_prices` with a `reject_reason`.
- `prev_close` = previous valid price for the ticker; `daily_return` = close_price / prev_close − 1.

## Gold

| Metric | Definition |
|---|---|
| Position P&L | quantity × (close_price − prev_close) |
| Desk P&L | Sum of position P&L for the desk and day |
| VaR 99% 1-day | −(1st percentile of the desk's last 250 daily P&L values), historical simulation, linear interpolation |
| ES 97.5% 1-day | −(mean of daily P&L at or below its 2.5th percentile), same window |
| Annualized P&L vol | Sample standard deviation of daily desk P&L × √252 |
| Net / gross exposure | Sum of quantity × latest price; gross uses absolute values |
| VaR backtest | For each day, VaR from the previous 250 days; an exception is a day when P&L < −VaR |
| Basel zone | Exceptions over the latest 250 backtest days: 0–4 Green, 5–9 Yellow, 10+ Red |

## Quality rules (`dq_results`)

| Check | Layer | Rule | On failure |
|---|---|---|---|
| raw_null_price | Bronze | Count null or NaN prices | HANDLED (quarantined) |
| raw_non_positive_price | Bronze | Count prices ≤ 0 | HANDLED (quarantined) |
| raw_duplicate_rows | Bronze | Count extra versions of a key | HANDLED (latest wins) |
| silver_unique_ticker_date | Silver | One row per key | FAIL: stops the pipeline |
| silver_completeness | Silver | Valid rows ≥ 99% of tickers × dates | FAIL: stops the pipeline |
| silver_stale_price | Silver | Same price 4 days in a row | WARN |
| silver_return_outlier | Silver | abs(daily return) > 25% | WARN |
