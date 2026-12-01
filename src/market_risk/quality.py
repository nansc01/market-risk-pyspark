"""Data quality checks and the pipeline's quality gate.

Raw-feed defects (nulls, bad prices, duplicates) are expected: they are counted and
reported as HANDLED because the silver layer quarantines or deduplicates them.
Silver-layer checks are the gate: any FAIL stops the pipeline before gold is written.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def _result(check, layer, failed, total, status):
    return {"check": check, "layer": layer, "failed_rows": int(failed), "total_rows": int(total),
            "fail_rate": round(failed / total, 6) if total else 0.0, "status": status}


def run_checks(bronze: DataFrame, valid: DataFrame, returns: DataFrame,
               min_completeness: float = 0.99, stale_days: int = 3, outlier_return: float = 0.25) -> list[dict]:
    out = []
    total = bronze.count()
    nulls = bronze.filter(F.col("close_price").isNull() | F.isnan("close_price")).count()
    nonpos = bronze.filter(F.col("close_price") <= 0).count()
    dups = total - bronze.select("ticker", "trade_date").distinct().count()
    for name, n in [("raw_null_price", nulls), ("raw_non_positive_price", nonpos), ("raw_duplicate_rows", dups)]:
        out.append(_result(name, "bronze", n, total, "HANDLED" if n else "PASS"))

    v_total = valid.count()
    dup_keys = valid.groupBy("ticker", "trade_date").count().filter(F.col("count") > 1).count()
    out.append(_result("silver_unique_ticker_date", "silver", dup_keys, v_total, "FAIL" if dup_keys else "PASS"))

    expected = bronze.select("ticker").distinct().count() * bronze.select("trade_date").distinct().count()
    missing = expected - v_total
    complete = v_total / expected if expected else 1.0
    out.append(_result("silver_completeness", "silver", missing, expected,
                       "PASS" if complete >= min_completeness else "FAIL"))

    by_ticker = Window.partitionBy("ticker").orderBy("trade_date")
    lagged = valid
    for i in range(1, stale_days + 1):
        lagged = lagged.withColumn(f"_lag{i}", F.lag("close_price", i).over(by_ticker))
    same = F.lit(True)
    for i in range(1, stale_days + 1):
        same = same & (F.col("close_price") == F.col(f"_lag{i}"))
    stale = lagged.filter(same).count()
    out.append(_result("silver_stale_price", "silver", stale, v_total, "WARN" if stale else "PASS"))

    outliers = returns.filter(F.abs("daily_return") > outlier_return).count()
    out.append(_result("silver_return_outlier", "silver", outliers, v_total, "WARN" if outliers else "PASS"))
    return out


def assert_gate(results: list[dict]) -> None:
    failed = [r["check"] for r in results if r["status"] == "FAIL"]
    if failed:
        raise ValueError(f"Data quality gate failed: {failed}")
