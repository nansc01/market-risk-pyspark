import datetime as dt

import numpy as np
import pandas as pd
import pytest

from market_risk import data_gen, quality as Q, reference as R, transforms as T

D = [dt.date(2025, 1, d) for d in range(2, 8)]
BRONZE_COLS = ["trade_date", "ticker", "asset_class", "close_price", "_ingest_seq"]


def test_split_keeps_latest_version_and_quarantines_bad_prices(spark):
    rows = [(D[0], "A", "Equity", 100.0, 1), (D[0], "A", "Equity", 101.0, 2),  # late correction wins
            (D[1], "A", "Equity", None, 1), (D[2], "A", "Equity", -5.0, 1),
            (D[3], "A", "Equity", 102.0, 1)]
    valid, rejected = T.split_valid_prices(spark.createDataFrame(rows, BRONZE_COLS))
    got = {r.trade_date: r.close_price for r in valid.collect()}
    assert got == {D[0]: 101.0, D[3]: 102.0}
    assert sorted(r.reject_reason for r in rejected.collect()) == ["non_positive_price", "null_price"]


def test_returns_and_position_pnl(spark):
    valid = spark.createDataFrame([(D[0], "A", "Equity", 100.0, 1), (D[1], "A", "Equity", 110.0, 1)], BRONZE_COLS)
    returns = T.compute_returns(valid)
    positions = spark.createDataFrame([("X", "A", 10.0), ("Y", "A", -2.0)], ["desk", "ticker", "quantity"])
    pnl = {r.desk: (r.daily_return, r.pnl) for r in T.position_pnl(returns, positions).collect()}
    assert pnl["X"][0] == pytest.approx(0.10)
    assert pnl["X"][1] == pytest.approx(100.0)
    assert pnl["Y"][1] == pytest.approx(-20.0)


@pytest.fixture(scope="module")
def daily_pdf():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-02", periods=320).date
    return pd.concat([pd.DataFrame({"desk": desk, "trade_date": dates,
                                    "desk_pnl": rng.standard_t(4, len(dates)) * scale})
                      for desk, scale in [("Alpha", 1e5), ("Beta", 3e4)]], ignore_index=True)


def test_risk_summary_matches_numpy_reference(spark, daily_pdf):
    got = T.desk_risk_summary(spark.createDataFrame(daily_pdf)).toPandas().set_index("desk").sort_index()
    ref = R.risk_summary_reference(daily_pdf)
    pd.testing.assert_frame_equal(got[ref.columns], ref, check_exact=False, rtol=1e-9, check_dtype=False)


def test_var_backtest_matches_numpy_reference(spark, daily_pdf):
    got = T.var_backtest(spark.createDataFrame(daily_pdf), window_days=60).toPandas()
    ref = R.backtest_reference(daily_pdf, window_days=60)
    got = got.sort_values(["desk", "trade_date"]).reset_index(drop=True)
    ref = ref.sort_values(["desk", "trade_date"]).reset_index(drop=True)
    assert len(got) == len(ref)
    np.testing.assert_allclose(got["var_estimate"], ref["var_estimate"], rtol=1e-9)
    assert (got["exception"].to_numpy() == ref["exception"].to_numpy()).all()


def test_quality_gate_on_generated_feed(spark):
    raw, injected = data_gen.inject_issues(data_gen.generate_prices(n_days=200), seed=1)
    raw["close_price"] = raw["close_price"].astype(object).where(raw["close_price"].notna(), None)
    bronze = spark.createDataFrame(raw)
    valid, rejected = T.split_valid_prices(bronze)
    results = {r["check"]: r for r in Q.run_checks(bronze, valid, T.compute_returns(valid))}
    assert results["raw_null_price"]["failed_rows"] == injected["null_prices"]
    assert results["raw_duplicate_rows"]["failed_rows"] == injected["late_corrections"]
    assert results["silver_unique_ticker_date"]["status"] == "PASS"
    assert rejected.count() == injected["null_prices"] + injected["non_positive_prices"]
    Q.assert_gate(list(results.values()))


def test_gate_fails_on_duplicate_keys(spark):
    rows = [(D[0], "A", "Equity", 100.0, 1), (D[0], "A", "Equity", 100.0, 1)]
    df = spark.createDataFrame(rows, BRONZE_COLS)
    results = Q.run_checks(df, df, T.compute_returns(df))
    with pytest.raises(ValueError):
        Q.assert_gate(results)
