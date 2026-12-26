# Chess blunder analysis

This project asks what drives Lichess blunders, how time pressure changes that by rating and time control, and whether a model can flag a blunder **before** the move is played. A small Gemini audit checks whether the model can spot those same blunders when Stockfish evals are the ground truth.

It is a learning project. Lichess players are not all chess players, and a "blunder" here is an eval drop, not a human coach's label.

## Results

Labeled data: **50,000** annotated games, **2,339,957** moves after move 8. Blunder rate at a 2.0 pawn drop is **15.04%**. SQL recounts the same **351,834** blunders from the eval drop. At 1.0 / 3.0 the rates are **24.05%** and **11.01%**.

Test set: 464,562 moves, game-level split, seed 42. The table uses ROC-AUC and PR-AUC. Confidence intervals resample whole games (200 bootstrap draws).

| Model | ROC-AUC | 95% CI | PR-AUC | 95% CI |
|---|---|---|---|---|
| Base rate | 0.500 | 0.500 to 0.500 | 0.150 | 0.148 to 0.152 |
| Logistic, rating + move number | 0.595 | 0.591 to 0.599 | 0.186 | 0.182 to 0.189 |
| Logistic, clock features | 0.613 | 0.609 to 0.617 | 0.201 | 0.197 to 0.204 |
| **Gradient boosting** | **0.786** | 0.784 to 0.788 | **0.421** | 0.416 to 0.425 |

The boosting model beats the rating-only baseline. Five extra seeds scored ROC-AUC **0.783 to 0.785** (mean **0.784**).

Same boosting model, other blunder cutoffs, same test rows:

| Label | Base rate | ROC-AUC | PR-AUC |
|---|---|---|---|
| Drop > 1.0 | 0.240 | 0.757 | 0.505 |
| Drop > 2.0 | 0.150 | 0.786 | 0.421 |
| Drop > 3.0 | 0.110 | 0.801 | 0.376 |

### Time pressure, rating, time control

Blunder rate by clock left at the start of the turn:

| Clock | Blunder rate | Moves |
|---|---|---|
| 0-29s | 23.0% | 533,788 |
| 30-59s | 13.9% | 297,313 |
| 60-119s | 14.4% | 252,419 |
| 2-5 min | 11.9% | 646,914 |
| 5 min+ | 12.3% | 609,523 |

Time trouble (under 30 seconds) is **23.0%** vs **12.7%** with more time. Lower-rated players blunder more: **22.4%** under 1200, **8.6%** at 2100+. Bullet is **19.8%**; blitz, rapid, and classical sit around **12.8-13.4%**.

A logistic model on seconds left only: 10 seconds less on the clock multiplies blunder odds by **1.006** (about **0.6%** higher odds). That linear clock term is small. The jump is mostly the under-30s bucket. Clock and clock-as-a-fraction overlap, so the 10 second number uses `clock_start` only.

On the test games, boosting ROC-AUC was **0.731** under 1200 and **0.834** at 2100+. By time control it was **0.763** in bullet, **0.776** in classical, **0.789** in blitz, and **0.791** in rapid.

### Confident misses

The eight most confident boosting misses were all real blunders the model scored as almost safe (`pred` about 0.003 to 0.005). Every one of those rows had `eval_before` of **10.0**, the mate cap. The model treated a winning mate score as safe, then the eval still dropped by more than 2 pawns.

### Gemini audit

400 test positions, 200 blunders and 200 non-blunders. Gemini (`gemini-3.5-flash-lite`) returned parseable JSON on all 400.

| | Predicted blunder | Predicted not |
|---|---|---|
| Actual blunder | 198 | 2 |
| Actual not | 191 | 9 |

Precision **0.509**, recall **0.990**, F1 **0.672**. Gemini almost always said "blunder" (389 of 400). On this balanced sample that is close to guessing yes every time. The two misses it called safe: `Qxf2+` (eval drop 7.80) and `e4` (eval drop 4.93). Several false alarms were captures or checks that Stockfish did not score as a 2 pawn drop.

This sample is balanced on purpose, so these rates are not Lichess population rates.

## Data

- Source: [Lichess April 2017 standard rated games](https://database.lichess.org/standard/lichess_db_standard_rated_2017-04.pgn.zst) (CC0). First 400 MB of the compressed file, enough to keep 50,000 games that have both `[%eval]` and `[%clk]`.
- In the first 5,000 games of that month, 8.66% had evals, 99.4% had clocks, and 8.58% had both. Most games are skipped.
- One row is one move. Opening moves 1-8 and the first ply are dropped.
- Eval before the move is the previous eval, flipped to the mover's side. Evals in the PGN are from White's view.
- Mate scores `#N` / `#-N` are capped at ±10. Some April 2017 comments also store large numeric evals past 10; those stayed as written.
- Clock remaining is seconds left **at the start** of the turn. `[%clk]` is time left after the move. Increment is already in that clock.
- Time control bands use base + 40 × increment: bullet, blitz, rapid, classical.
- SQL checks: no null clocks, evals, or ratings; no duplicate `game_id` + ply. 735 rows have `clock_frac` > 5, which increment games can do.

SQL gold tables are in `data/gold/`. Tableau CSVs are in `dashboards/`. Dashboard: [Chess Blunders Dashboard](https://public.tableau.com/app/profile/abhishek.ghosh2682/viz/ChessBlundersDashboard/ChessBlunders).

Athena in `us-east-2` read the same bronze parquet. Data-quality counts matched DuckDB: **2,339,957** rows, **0** null clocks, evals, or ratings. Blunder rates by clock and rating matched the local SQL. The partitioned silver table has **815,115** blitz, **693,850** bullet, **130,572** classical, and **700,420** rapid moves.

Databricks Free Edition read the uploaded parquet from `/Volumes/workspace/default/chess_files`. The notebook built `bronze_moves`, `silver_moves`, and `gold_moves` with **2,339,957** rows, plus `gold_predictions` with **464,562** test rows. Clock and rating blunder rates matched the local SQL. Retraining on Databricks logged MLflow ROC-AUC **0.786** and PR-AUC **0.421**.

## Method

1. Stream the `.pgn.zst` file. Keep a game only if it has eval and clock comments.
2. Label a blunder when the mover's eval drops by more than 2.0. Sensitivity labels use 1.0 and 3.0.
3. Features use only information from before the move: ratings, color, move number, clock, time trouble, previous move time, eval before, legal move count, material, check, time control. Not used: the move played, eval after, time spent on the current move, or the result.
4. Split by `game_id` so the same game is not in train and test.
5. Compare base rate, rating logistic, clock logistic, and histogram gradient boosting. Log runs to MLflow.
6. Run the SQL in `queries.sql` with DuckDB.
7. Audit 400 positions with Gemini. Cache every reply.

## Files

| File | What is in it |
|---|---|
| `src/data.py` | Download, parse, parquet, SQL, S3 upload, Athena queries |
| `src/features.py` | Model columns |
| `src/model.py` | Train, evaluate, Gemini audit |
| `queries.sql` | 14 SQL queries |
| `chess_on_databricks.py` | Databricks notebook: bronze/silver/gold, SQL, retrain |
| `dashboards/` | CSVs for a dashboard |

## How to run

```bash
pip install -r requirements.txt

python -m src.data check
python -m src.data inspect
python -m src.data
python -m src.model
python -m src.data sql
python -m src.model audit
python -m src.data upload
python -m src.data athena
```

`upload` and `athena` do nothing until `AWS_ACCESS_KEY_ID`, `S3_BUCKET`, and `ATHENA_OUTPUT_S3` are set in `.env`. Gemini needs `GEMINI_API_KEY`. Copy `.env.example` to `.env`. Do not commit `.env`.

Databricks Free Edition cannot read a private S3 bucket. Upload `data/moves.parquet` and `data/test_predictions.parquet` to `/Volumes/workspace/default/chess_files`, then run the `chess_on_databricks` notebook.

## Limitations

- A blunder here is an eval drop past a chosen cutoff. Engine depth and the mate cap change that label.
- Lichess April 2017 is one month of online games, not all chess.
- Time pressure and blunders can both follow from a hard position. These rates are correlations.
- Gemini saw a small balanced sample and mostly answered "blunder".
- Local parse, SQL, models, Gemini audit, S3 upload, Athena queries, the Databricks notebook, and the Tableau Public dashboard already ran.
