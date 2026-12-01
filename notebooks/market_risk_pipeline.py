# Databricks notebook source
# MAGIC %md
# MAGIC # Market risk data pipeline: bronze → silver → gold on Delta Lake
# MAGIC
# MAGIC Turns a raw, imperfect market data feed into trusted, visualization-ready risk datasets:
# MAGIC
# MAGIC | Layer | Tables | What happens |
# MAGIC |---|---|---|
# MAGIC | **Bronze** | `bronze_prices`, `bronze_positions` | Raw feed landed as-is, with ingest metadata |
# MAGIC | **Silver** | `silver_prices`, `silver_rejected_prices`, `dq_results` | Latest version per ticker/day, bad rows quarantined, returns computed, quality gate |
# MAGIC | **Gold** | `gold_desk_daily_pnl`, `gold_desk_risk`, `gold_var_backtest`, `gold_backtest_summary` | Desk P&L, historical VaR / ES / volatility, VaR backtest with Basel zones |
# MAGIC
# MAGIC Every gold metric is re-computed with an independent NumPy implementation at the end, so the Spark code
# MAGIC (drafted with AI assistance) is validated before anyone builds a dashboard on it.
# MAGIC
# MAGIC **Run:** attach serverless compute, then *Run all*.

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))  # repo's src/ folder (works in a Databricks Git folder)

import pandas as pd
from pyspark.sql import functions as F
from market_risk import data_gen, transforms as T, quality as Q, reference as R

CATALOG = "workspace"   # default catalog in Databricks Free Edition
SCHEMA = "market_risk"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
tbl = lambda name: f"{CATALOG}.{SCHEMA}.{name}"

def save(df, name):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl(name))
    print(f"wrote {tbl(name)}: {spark.table(tbl(name)).count():,} rows")

# COMMAND ----------

# MAGIC %md ## Bronze: land the raw feed

# COMMAND ----------

clean = data_gen.generate_prices(n_days=504, seed=42)
raw, injected = data_gen.inject_issues(clean, seed=7)
print("Defects injected into the raw feed:", injected)

raw_pdf = raw.astype({"close_price": "float64"})
raw_pdf["close_price"] = raw_pdf["close_price"].astype(object).where(raw_pdf["close_price"].notna(), None)

bronze_prices = (spark.createDataFrame(raw_pdf)
                 .withColumn("close_price", F.col("close_price").cast("double"))
                 .withColumn("trade_date", F.col("trade_date").cast("date"))
                 .withColumn("_source", F.lit("synthetic_market_feed"))
                 .withColumn("_ingested_at", F.current_timestamp()))
bronze_positions = spark.createDataFrame(data_gen.positions_frame()).withColumn("quantity", F.col("quantity").cast("double"))

save(bronze_prices, "bronze_prices")
save(bronze_positions, "bronze_positions")

# COMMAND ----------

# MAGIC %md ## Silver: deduplicate, quarantine, compute returns, run the quality gate

# COMMAND ----------

bronze = spark.table(tbl("bronze_prices"))
valid, rejected = T.split_valid_prices(bronze)
silver = T.compute_returns(valid)

dq = Q.run_checks(bronze, valid, silver)
display(pd.DataFrame(dq))
Q.assert_gate(dq)   # stops here if any check FAILs

save(silver, "silver_prices")
save(rejected, "silver_rejected_prices")
save(spark.createDataFrame(pd.DataFrame(dq)).withColumn("run_at", F.current_timestamp()), "dq_results")

# COMMAND ----------

# MAGIC %md ## Gold: desk P&L, risk metrics and VaR backtest

# COMMAND ----------

silver = spark.table(tbl("silver_prices"))
positions = spark.table(tbl("bronze_positions"))

daily = T.desk_daily_pnl(T.position_pnl(silver, positions))
save(daily, "gold_desk_daily_pnl")

daily = spark.table(tbl("gold_desk_daily_pnl"))
risk = T.desk_risk_summary(daily).join(T.desk_exposure(silver, positions), "desk")
save(risk, "gold_desk_risk")

bt = T.var_backtest(daily)
save(bt, "gold_var_backtest")
save(T.backtest_summary(spark.table(tbl("gold_var_backtest"))), "gold_backtest_summary")

display(spark.table(tbl("gold_desk_risk")).orderBy("desk"))
display(spark.table(tbl("gold_backtest_summary")).orderBy("desk"))

# COMMAND ----------

# MAGIC %md ## Validate: Spark results vs an independent NumPy implementation
# MAGIC Human-in-the-loop control for AI-assisted code: the pipeline is only trusted if both agree.

# COMMAND ----------

daily_pdf = spark.table(tbl("gold_desk_daily_pnl")).toPandas()
ref = R.risk_summary_reference(daily_pdf)
got = spark.table(tbl("gold_desk_risk")).toPandas().set_index("desk").sort_index()[ref.columns]
pd.testing.assert_frame_equal(got, ref, check_exact=False, rtol=1e-9, check_dtype=False)

ref_bt = R.backtest_reference(daily_pdf)
got_bt = spark.table(tbl("gold_var_backtest")).toPandas()
assert len(ref_bt) == len(got_bt), (len(ref_bt), len(got_bt))
assert ref_bt["exception"].sum() == got_bt["exception"].sum()
print("Validation passed: Spark risk metrics and backtest match the NumPy reference.")
display(pd.concat({"spark": got, "numpy_reference": ref}, axis=1))

# COMMAND ----------

# MAGIC %md ## Visualization-ready views
# MAGIC Build an AI/BI dashboard (or a Genie space) on these views. See README for steps.

# COMMAND ----------

spark.sql(f"""CREATE OR REPLACE VIEW {tbl('vw_desk_risk_dashboard')} AS
SELECT r.desk, r.as_of_date, r.net_exposure, r.gross_exposure, r.var_99_1d, r.es_975_1d,
       r.annualized_pnl_vol, r.worst_day_pnl, b.exceptions, b.basel_zone
FROM {tbl('gold_desk_risk')} r JOIN {tbl('gold_backtest_summary')} b USING (desk)""")

spark.sql(f"""CREATE OR REPLACE VIEW {tbl('vw_var_backtest_chart')} AS
SELECT desk, trade_date, desk_pnl, -var_estimate AS var_threshold, exception
FROM {tbl('gold_var_backtest')}""")

display(spark.table(tbl("vw_desk_risk_dashboard")).orderBy("desk"))
