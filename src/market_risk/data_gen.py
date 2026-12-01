"""Synthetic but realistic market data so the project runs anywhere with no downloads.

Prices follow correlated geometric Brownian motion with a few stress days (fat tails).
`inject_issues` then adds the kinds of problems real feeds have, so the quality
gate has something to catch: null prices, bad (non-positive) prices, duplicate
rows from late corrections, and a stale-price run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ticker: (asset_class, annual_vol, start_price)
INSTRUMENTS = {
    "EQ_TECH":    ("Equity",    0.30, 180.0),
    "EQ_BANKS":   ("Equity",    0.25,  95.0),
    "EQ_ENERGY":  ("Equity",    0.32,  70.0),
    "EQ_HEALTH":  ("Equity",    0.20, 140.0),
    "RT_UST2Y":   ("Rates",     0.03, 100.0),
    "RT_UST10Y":  ("Rates",     0.09,  98.0),
    "RT_CORP_IG": ("Rates",     0.07, 105.0),
    "FX_EURUSD":  ("FX",        0.08,   1.08),
    "FX_USDJPY":  ("FX",        0.10, 150.0),
    "CM_OIL":     ("Commodity", 0.38,  78.0),
    "CM_GOLD":    ("Commodity", 0.15, 2050.0),
}

# desk, ticker, quantity (negative = short)
POSITIONS = [
    ("Equities", "EQ_TECH", 12000), ("Equities", "EQ_BANKS", 20000),
    ("Equities", "EQ_ENERGY", -15000), ("Equities", "EQ_HEALTH", 8000),
    ("Rates", "RT_UST2Y", 60000), ("Rates", "RT_UST10Y", -35000), ("Rates", "RT_CORP_IG", 40000),
    ("Macro", "FX_EURUSD", 2_500_000), ("Macro", "FX_USDJPY", -9000),
    ("Macro", "CM_OIL", 25000), ("Macro", "CM_GOLD", -600), ("Macro", "EQ_TECH", -4000),
]


def generate_prices(n_days: int = 504, seed: int = 42, start: str = "2024-01-02") -> pd.DataFrame:
    """Clean daily closing prices in long format: trade_date, ticker, asset_class, close_price."""
    rng = np.random.default_rng(seed)
    tickers = list(INSTRUMENTS)
    classes = np.array([INSTRUMENTS[t][0] for t in tickers])
    vols = np.array([INSTRUMENTS[t][1] for t in tickers]) / np.sqrt(252)
    starts = np.array([INSTRUMENTS[t][2] for t in tickers])

    k = len(tickers)
    corr = np.full((k, k), 0.15)
    corr[classes[:, None] == classes[None, :]] = 0.6
    np.fill_diagonal(corr, 1.0)
    z = rng.standard_normal((n_days, k)) @ np.linalg.cholesky(corr).T
    stress = rng.choice(np.arange(1, n_days), size=6, replace=False)
    z[stress] *= 3.5  # a few market-wide stress days -> fat tails

    log_rets = z * vols - 0.5 * vols**2
    log_rets[0] = 0.0
    prices = starts * np.exp(np.cumsum(log_rets, axis=0))

    dates = pd.bdate_range(start, periods=n_days)
    df = pd.DataFrame(prices, index=dates, columns=tickers).stack().reset_index()
    df.columns = ["trade_date", "ticker", "close_price"]
    df["asset_class"] = df["ticker"].map(lambda t: INSTRUMENTS[t][0])
    df["trade_date"] = df["trade_date"].dt.date
    return df[["trade_date", "ticker", "asset_class", "close_price"]]


def inject_issues(clean: pd.DataFrame, seed: int = 7) -> tuple[pd.DataFrame, dict]:
    """Return a raw feed with realistic defects, plus a log of what was injected."""
    rng = np.random.default_rng(seed)
    raw = clean.copy().reset_index(drop=True)
    raw["_ingest_seq"] = 1
    n = len(raw)

    # stale run first: one ticker's price frozen for 5 consecutive days
    t_rows = raw.index[raw["ticker"] == "RT_CORP_IG"]
    mid = len(t_rows) // 2
    stale_rows = t_rows[mid:mid + 5]
    raw.loc[stale_rows, "close_price"] = raw.loc[stale_rows[0], "close_price"]
    free = np.setdiff1d(np.arange(n), stale_rows)

    null_idx = rng.choice(free, size=max(1, int(n * 0.004)), replace=False)
    raw.loc[null_idx, "close_price"] = np.nan
    free = np.setdiff1d(free, null_idx)

    neg_idx = rng.choice(free, size=5, replace=False)
    raw.loc[neg_idx, "close_price"] = -raw.loc[neg_idx, "close_price"].abs()
    free = np.setdiff1d(free, neg_idx)

    # late corrections: a second, slightly different version of ~1% of rows (seq 2 wins)
    dup_idx = rng.choice(free, size=int(n * 0.01), replace=False)
    dups = raw.loc[dup_idx].copy()
    dups["close_price"] = dups["close_price"] * 1.001
    dups["_ingest_seq"] = 2

    raw = pd.concat([raw, dups], ignore_index=True)
    log = {"null_prices": len(null_idx), "non_positive_prices": len(neg_idx),
           "late_corrections": len(dup_idx), "stale_days": len(stale_rows) - 1}
    return raw, log


def positions_frame() -> pd.DataFrame:
    return pd.DataFrame(POSITIONS, columns=["desk", "ticker", "quantity"])
