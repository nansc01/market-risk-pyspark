# Market Risk Data Pipeline (PySpark + Delta Lake on Databricks)

A production-style pipeline that turns a raw, imperfect market data feed into **trusted, visualization-ready market risk datasets**: desk P&L, historical VaR, expected shortfall, volatility, exposure and a VaR backtest with Basel traffic-light zones.

It follows a **medallion architecture** (bronze → silver → gold) on **Delta Lake**, enforces a **data quality gate**, and validates every gold metric against an **independent NumPy implementation**. The Spark code was drafted with AI assistance (Claude), so that check is a deliberate human-in-the-loop control.

```mermaid
flowchart LR
  A[Raw market feed<br/>prices + positions] --> B[(Bronze<br/>as landed + ingest metadata)]
  B --> C{Silver<br/>latest version per key<br/>quarantine bad rows<br/>returns}
  C -->|rejected| Q[(silver_rejected_prices)]
  C --> G{Quality gate<br/>dq_results}
  G -->|PASS| D[(Gold<br/>desk P&L, VaR, ES,<br/>exposure, backtest)]
  D --> V[Views for AI/BI dashboard<br/>and Genie]
  D --> N[NumPy reference<br/>validation]
```

## What it does

| Layer | Tables | Logic |
|---|---|---|
| Bronze | `bronze_prices`, `bronze_positions` | Raw feed landed as-is with `_source` and `_ingested_at` |
| Silver | `silver_prices`, `silver_rejected_prices`, `dq_results` | Keep the latest version of each ticker/day (late corrections win), quarantine null and non-positive prices, compute daily returns, run quality checks |
| Gold | `gold_desk_daily_pnl`, `gold_desk_risk`, `gold_var_backtest`, `gold_backtest_summary` | Position and desk P&L, 1-day 99% historical VaR, 97.5% expected shortfall, annualized P&L volatility, net and gross exposure, rolling VaR backtest |
| Views | `vw_desk_risk_dashboard`, `vw_var_backtest_chart` | Visualization-ready views for dashboards and conversational analytics |

The data is synthetic (11 instruments across equities, rates, FX and commodities; 3 desks; 2 years of business days), generated with correlated price paths and a few market stress days. The raw feed has deliberate defects so the quality gate has real work to do: null prices, non-positive prices, duplicate rows from late corrections, and a stale-price run.

Metric definitions, schemas and quality rules are in [docs/data_contract.md](docs/data_contract.md).

## Results

Run end to end on **Databricks Free Edition (serverless compute)**. The run is seeded, so it is reproducible, and the notebook's validation step confirmed the Spark output matches the NumPy reference:

| Desk | 1-day VaR 99% | ES 97.5% | Annualized P&L vol | Worst day | Backtest exceptions (250 days) | Basel zone |
|---|---|---|---|---|---|---|
| Equities | $151.7K | $153.4K | $1.15M | −$185.9K | 5 | Yellow |
| Macro | $77.9K | $76.6K | $584K | −$91.7K | 7 | Yellow |
| Rates | $40.2K | $41.6K | $310K | −$56.0K | 4 | Green |

**Finding:** two desks land in the yellow zone. Historical VaR built on the prior 250 days underestimated the stress days that followed, which is exactly the kind of signal a market risk dashboard should surface.

Quality gate on the raw feed: 22 null prices and 5 non-positive prices quarantined, 55 late corrections resolved, a stale-price run flagged as a warning, and silver completeness of 99.5% (threshold 99%).

## How AI was used, and how it was validated

- The pipeline code was drafted with AI assistance (Claude).
- Every gold metric is recomputed with an independent NumPy/pandas implementation (`src/market_risk/reference.py`), both in the notebook and in unit tests. The run is trusted only if they match (relative tolerance 1e-9).
- Unit tests cover deduplication, quarantine rules, returns and P&L, risk metrics, the backtest and the quality gate. They run automatically on every push through GitHub Actions (`.github/workflows/ci.yml`).
- Metric definitions were reviewed by hand and written down in the data contract before any code was trusted.

## Run it on Databricks Free Edition

1. Sign up for [Databricks Free Edition](https://www.databricks.com/learn/free-edition).
2. **Workspace → Create → Git folder**, and paste this repository's URL.
3. Open `notebooks/market_risk_pipeline`, attach **serverless** compute, and click **Run all**. Tables are written to `workspace.market_risk`.
4. Dashboard: **New → Dashboard**, add datasets from `vw_desk_risk_dashboard` and `vw_var_backtest_chart`, then chart VaR by desk and P&L against the VaR threshold over time.
5. Conversational analytics: **New → Genie space** on the gold tables, then ask questions like "Which desk had the most VaR exceptions?"

## Run the tests locally

```bash
pip install -r requirements-dev.txt   # needs Java 17
pytest -q
```

## Project structure

```
notebooks/market_risk_pipeline.py   Databricks notebook (bronze → silver → gold → validation → views)
src/market_risk/data_gen.py         Synthetic market data and feed defects
src/market_risk/transforms.py       Spark transformations for each layer
src/market_risk/quality.py          Data quality checks and the quality gate
src/market_risk/reference.py        Independent NumPy implementations for validation
tests/                              PySpark unit tests
docs/data_contract.md               Schemas, metric definitions, quality rules
```
