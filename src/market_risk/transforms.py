"""Spark transformations for each medallion layer.

Metric definitions (also in docs/data_contract.md):
- daily_return  = close_price / prev_close - 1 (prev_close = previous *valid* price)
- position pnl  = quantity * (close_price - prev_close)
- desk_pnl      = sum of position pnl for the desk and day
- VaR 99% 1-day = -(1st percentile of daily desk P&L), historical simulation
- ES 97.5% 1-day= -(mean of daily desk P&L at or below its 2.5th percentile)
Percentiles use linear interpolation (Spark `percentile`), matching NumPy's default.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def _pct(p: float) -> str:
    return f"{p:.6f}"


# ---------- bronze -> silver ----------

def split_valid_prices(bronze: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Keep the latest version of each (ticker, trade_date); quarantine bad prices.

    Returns (valid, rejected). Rejected rows carry a `reject_reason`.
    """
    latest_first = Window.partitionBy("ticker", "trade_date").orderBy(F.col("_ingest_seq").desc())
    latest = (bronze.withColumn("_rn", F.row_number().over(latest_first))
                    .filter(F.col("_rn") == 1).drop("_rn"))
    reason = (F.when(F.col("close_price").isNull() | F.isnan("close_price"), F.lit("null_price"))
               .when(F.col("close_price") <= 0, F.lit("non_positive_price")))
    tagged = latest.withColumn("reject_reason", reason)
    valid = tagged.filter(F.col("reject_reason").isNull()).drop("reject_reason")
    rejected = tagged.filter(F.col("reject_reason").isNotNull())
    return valid, rejected


def compute_returns(valid: DataFrame) -> DataFrame:
    by_ticker = Window.partitionBy("ticker").orderBy("trade_date")
    return (valid.withColumn("prev_close", F.lag("close_price").over(by_ticker))
                 .withColumn("daily_return", F.col("close_price") / F.col("prev_close") - 1))


# ---------- silver -> gold ----------

def position_pnl(returns: DataFrame, positions: DataFrame) -> DataFrame:
    return (returns.filter(F.col("prev_close").isNotNull())
                   .join(positions, "ticker")
                   .withColumn("pnl", F.col("quantity") * (F.col("close_price") - F.col("prev_close"))))


def desk_daily_pnl(pos_pnl: DataFrame) -> DataFrame:
    return (pos_pnl.groupBy("desk", "trade_date")
                   .agg(F.sum("pnl").alias("desk_pnl"), F.count("*").alias("positions_priced")))


def desk_exposure(returns: DataFrame, positions: DataFrame) -> DataFrame:
    latest = Window.partitionBy("ticker").orderBy(F.col("trade_date").desc())
    last_px = (returns.withColumn("_rn", F.row_number().over(latest))
                      .filter(F.col("_rn") == 1).select("ticker", "close_price"))
    mv = positions.join(last_px, "ticker").withColumn("market_value", F.col("quantity") * F.col("close_price"))
    return mv.groupBy("desk").agg(F.sum("market_value").alias("net_exposure"),
                                  F.sum(F.abs("market_value")).alias("gross_exposure"))


def desk_risk_summary(daily: DataFrame, var_level: float = 0.99, es_level: float = 0.975,
                      window_days: int = 250) -> DataFrame:
    """Historical-simulation VaR / ES / volatility over each desk's most recent `window_days`."""
    newest_first = Window.partitionBy("desk").orderBy(F.col("trade_date").desc())
    recent = (daily.withColumn("_rn", F.row_number().over(newest_first))
                   .filter(F.col("_rn") <= window_days).drop("_rn"))
    q = recent.groupBy("desk").agg(
        F.expr(f"percentile(desk_pnl, {_pct(1 - var_level)})").alias("q_var"),
        F.expr(f"percentile(desk_pnl, {_pct(1 - es_level)})").alias("q_es"),
        F.stddev("desk_pnl").alias("pnl_std"),
        F.min("desk_pnl").alias("worst_day_pnl"),
        F.count("*").alias("obs_days"),
        F.max("trade_date").alias("as_of_date"))
    tail = (recent.join(q.select("desk", "q_es"), "desk")
                  .filter(F.col("desk_pnl") <= F.col("q_es"))
                  .groupBy("desk").agg(F.avg("desk_pnl").alias("tail_mean")))
    return (q.join(tail, "desk")
             .select("desk", "as_of_date", "obs_days",
                     (-F.col("q_var")).alias("var_99_1d"),
                     (-F.col("tail_mean")).alias("es_975_1d"),
                     (F.col("pnl_std") * F.sqrt(F.lit(252.0))).alias("annualized_pnl_vol"),
                     "worst_day_pnl"))


def var_backtest(daily: DataFrame, var_level: float = 0.99, window_days: int = 250) -> DataFrame:
    """Rolling VaR from the previous `window_days` days, compared with the actual P&L that day."""
    prior = Window.partitionBy("desk").orderBy("trade_date").rowsBetween(-window_days, -1)
    return (daily
            .withColumn("var_estimate", -F.expr(f"percentile(desk_pnl, {_pct(1 - var_level)})").over(prior))
            .withColumn("obs_in_window", F.count("desk_pnl").over(prior))
            .filter(F.col("obs_in_window") == window_days)
            .withColumn("exception", (F.col("desk_pnl") < -F.col("var_estimate")).cast("int"))
            .select("desk", "trade_date", "desk_pnl", "var_estimate", "exception"))


def backtest_summary(bt: DataFrame, last_n: int = 250) -> DataFrame:
    """Exceptions over the latest `last_n` backtest days, with the Basel traffic-light zone."""
    newest_first = Window.partitionBy("desk").orderBy(F.col("trade_date").desc())
    recent = bt.withColumn("_rn", F.row_number().over(newest_first)).filter(F.col("_rn") <= last_n)
    agg = recent.groupBy("desk").agg(F.count("*").alias("backtest_days"), F.sum("exception").alias("exceptions"))
    zone = (F.when(F.col("exceptions") <= 4, "Green")
             .when(F.col("exceptions") <= 9, "Yellow").otherwise("Red"))
    return agg.withColumn("basel_zone", zone)
