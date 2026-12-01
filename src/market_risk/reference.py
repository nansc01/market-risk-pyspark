"""Independent NumPy/pandas implementations of the risk metrics.

Used to validate the Spark (and AI-assisted) code: the notebook and the unit tests
recompute every gold metric here and require the results to match.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def risk_summary_reference(daily: pd.DataFrame, var_level=0.99, es_level=0.975, window_days=250) -> pd.DataFrame:
    rows = []
    for desk, g in daily.sort_values("trade_date").groupby("desk"):
        pnl = g["desk_pnl"].to_numpy()[-window_days:]
        q_es = np.percentile(pnl, (1 - es_level) * 100)
        rows.append({"desk": desk,
                     "var_99_1d": -np.percentile(pnl, (1 - var_level) * 100),
                     "es_975_1d": -pnl[pnl <= q_es].mean(),
                     "annualized_pnl_vol": pnl.std(ddof=1) * np.sqrt(252),
                     "worst_day_pnl": pnl.min()})
    return pd.DataFrame(rows).set_index("desk").sort_index()


def backtest_reference(daily: pd.DataFrame, var_level=0.99, window_days=250) -> pd.DataFrame:
    rows = []
    for desk, g in daily.sort_values("trade_date").groupby("desk"):
        pnl, dates = g["desk_pnl"].to_numpy(), g["trade_date"].to_numpy()
        for i in range(window_days, len(pnl)):
            var = -np.percentile(pnl[i - window_days:i], (1 - var_level) * 100)
            rows.append({"desk": desk, "trade_date": dates[i], "desk_pnl": pnl[i],
                         "var_estimate": var, "exception": int(pnl[i] < -var)})
    return pd.DataFrame(rows)
