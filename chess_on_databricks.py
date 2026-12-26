# Databricks notebook source
# MAGIC %md
# MAGIC # Chess blunders
# MAGIC
# MAGIC Upload `moves.parquet` and `test_predictions.parquet` into a volume, then run this notebook.
# MAGIC Free Edition cannot read a private S3 bucket, so the files go in the volume.

# COMMAND ----------

from pathlib import Path

volume = Path("/Volumes/workspace/default/chess_files")
print("moves exists", (volume / "moves.parquet").exists())
print("preds exists", (volume / "test_predictions.parquet").exists())

# COMMAND ----------

# bronze is the parsed move table
spark.read.parquet(str(volume / "moves.parquet")).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable("workspace.default.bronze_moves")
print("bronze_moves", spark.table("workspace.default.bronze_moves").count())

# COMMAND ----------

# silver drops rows missing clock or eval
spark.sql("""
CREATE OR REPLACE TABLE workspace.default.silver_moves AS
SELECT *
FROM workspace.default.bronze_moves
WHERE clock_start IS NOT NULL
  AND eval_before IS NOT NULL
  AND eval_after IS NOT NULL
""")
print("silver_moves", spark.table("workspace.default.silver_moves").count())

# COMMAND ----------

# gold is silver plus test predictions
spark.table("workspace.default.silver_moves").write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable("workspace.default.gold_moves")
spark.read.parquet(str(volume / "test_predictions.parquet")).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable("workspace.default.gold_predictions")
print("gold_moves", spark.table("workspace.default.gold_moves").count())
print("gold_predictions", spark.table("workspace.default.gold_predictions").count())

# COMMAND ----------

# MAGIC %sql
# MAGIC -- blunder rate by seconds left
# MAGIC SELECT
# MAGIC   CASE
# MAGIC     WHEN clock_start < 30 THEN '0-29s'
# MAGIC     WHEN clock_start < 60 THEN '30-59s'
# MAGIC     WHEN clock_start < 120 THEN '60-119s'
# MAGIC     WHEN clock_start < 300 THEN '2-5 min'
# MAGIC     ELSE '5 min+'
# MAGIC   END AS clock_bucket,
# MAGIC   AVG(CAST(is_blunder AS INT)) AS blunder_rate,
# MAGIC   COUNT(*) AS moves
# MAGIC FROM workspace.default.gold_moves
# MAGIC GROUP BY 1
# MAGIC ORDER BY MIN(clock_start)

# COMMAND ----------

# MAGIC %sql
# MAGIC -- blunder rate by rating band
# MAGIC SELECT rating_band, AVG(CAST(is_blunder AS INT)) AS blunder_rate, COUNT(*) AS moves
# MAGIC FROM workspace.default.gold_moves
# MAGIC GROUP BY rating_band
# MAGIC ORDER BY rating_band

# COMMAND ----------

# MAGIC %sql
# MAGIC -- biggest model misses
# MAGIC SELECT
# MAGIC   m.game_id,
# MAGIC   m.ply,
# MAGIC   m.is_blunder,
# MAGIC   p.pred_boost,
# MAGIC   ABS(p.pred_boost - CAST(m.is_blunder AS INT)) AS abs_error
# MAGIC FROM workspace.default.gold_predictions p
# MAGIC JOIN workspace.default.gold_moves m
# MAGIC   ON p.game_id = m.game_id AND p.ply = m.ply
# MAGIC ORDER BY abs_error DESC
# MAGIC LIMIT 25

# COMMAND ----------

# retrain the boosting model and log to mlflow
import mlflow
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

FEATURES = [
    "mover_elo", "opp_elo", "elo_diff", "is_white", "move_number",
    "clock_start", "clock_frac", "time_trouble", "prev_move_time",
    "eval_before", "n_legal", "material", "in_check",
    "tc_bullet", "tc_blitz", "tc_rapid", "tc_classical",
]
df = pd.read_parquet(volume / "moves.parquet")
df["is_white"] = df["is_white"].astype(int)
df["time_trouble"] = df["time_trouble"].astype(int)
df["in_check"] = df["in_check"].astype(int)
df["tc_bullet"] = (df["tc_band"] == "bullet").astype(int)
df["tc_blitz"] = (df["tc_band"] == "blitz").astype(int)
df["tc_rapid"] = (df["tc_band"] == "rapid").astype(int)
df["tc_classical"] = (df["tc_band"] == "classical").astype(int)
df = df.dropna(subset=FEATURES + ["is_blunder", "game_id"])
x = df[FEATURES]
y = df["is_blunder"].astype(int)
groups = df["game_id"]
train_idx, test_idx = next(
    GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(x, y, groups)
)
model = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=150, random_state=42)
model.fit(x.iloc[train_idx], y.iloc[train_idx])
pred = model.predict_proba(x.iloc[test_idx])[:, 1]
roc = float(roc_auc_score(y.iloc[test_idx], pred))
pr = float(average_precision_score(y.iloc[test_idx], pred))
print("roc_auc", roc, "pr_auc", pr)

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/chess_blunders")
with mlflow.start_run(run_name="databricks_retrain"):
    mlflow.log_metric("roc_auc", roc)
    mlflow.log_metric("pr_auc", pr)
print("logged to mlflow")
