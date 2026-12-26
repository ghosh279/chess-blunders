# PLAN.md: Chess Blunder Analysis (3-week data science project)

> Put this file in the repo root. In Cursor, say: "Read PLAN.md first and follow it. Work one task at a time and wait for my confirmation before moving on."

## 1. Project summary

**Question:** What drives chess blunders? How much does time pressure raise blunder risk, does it differ by rating band and time control, and can a model predict a blunder before the move is played? A small side experiment tests whether Gemini can recognize blunders when checked against Stockfish evals.

**Goal:** A finished, honest, well-evaluated data science project for data science internship applications. Rigor matters more than complexity.

**Emphasis (most to least):**
1. Modeling and evaluation (baselines, game-level split, AUC/PR-AUC, confidence intervals, MLflow)
2. SQL (cleaning, features, aggregations); Python stays the main language
3. Databricks (bronze/silver/gold tables, MLflow)
4. AWS (S3, Athena, IAM; Lambda optional)
5. Tableau Public dashboard
6. Gemini audit (small add-on, not the focus)

## 2. Hard rules for the AI agent

1. **Zero cost.** Never suggest or create anything that could cost money. AWS allowed: **S3, Athena, IAM, and optionally Lambda**. Do NOT use EC2, SageMaker, Glue, RDS, NAT gateways, load balancers, Bedrock, or Secrets Manager. No paid APIs. Gemini free tier only.
2. **No secrets in code.** Keys and credentials go in `.env` (gitignored) or Lambda environment variables. Provide `.env.example`. Never commit keys or data.
3. **Leakage is the biggest risk.** Features may only use information available *before* the move is played. Split train/test **by game ID**, never by move. Flag any leakage risk you notice.
4. **Explain as you build.** Comment *why* for the split, label definition, features, and metrics. I must be able to explain every design choice in an interview.
5. **Never invent numbers.** No placeholder or made-up results anywhere (README, dashboards, comments). Results come only from real runs.
6. **Verify, don't assume.** Check the Lichess file format and eval coverage, Gemini free-tier limits, what Databricks Free Edition can connect to, and which AWS services the Free plan allows. Tell me if anything differs from this plan.
7. **Keep scope small.** Start with ~50,000 games. Scale up only if everything runs smoothly.
8. **Cache everything expensive.** Every Gemini response is saved to disk, keyed by a hash of the prompt.
9. **One task at a time.** After each task, summarize what you did and wait for my confirmation.

## 3. Repo structure

```
chess-blunders/
├── PLAN.md
├── README.md              # written in week 3 from real results
├── requirements.txt
├── .env.example
├── .gitignore             # data/, .env, *.parquet, cache/
├── src/
│   ├── parse_lichess.py   # PGN -> move-level rows
│   ├── labels.py          # blunder label + eval perspective helpers
│   ├── features.py        # leakage-safe feature builder
│   ├── evaluate.py        # split-by-game, metrics, bootstrap CIs
│   ├── train.py           # baselines + gradient boosting + logistic
│   └── llm_audit.py       # Gemini audit with caching (local; Lambda optional)
├── sql/                   # Databricks + Athena queries, each commented
├── notebooks/
├── data/                  # gitignored
└── dashboards/            # Tableau export CSVs + screenshots
```

## 4. Data facts to verify on Day 2

- Source: https://database.lichess.org (monthly `.pgn.zst`, CC0). Start with a **small, older month**.
- Only some games have engine annotations. Filter to games with `[%eval ...]` and `[%clk ...]`.
- Move comments look like `{ [%eval 0.17] [%clk 0:05:00] }`. Mates appear as `[%eval #3]` / `[%eval #-2]`.
- **Evals are from White's perspective.** Convert to the mover's perspective (multiply by -1 for Black's moves).
- Cap mate scores at ±10 pawns (document this choice).
- Headers include `WhiteElo`, `BlackElo`, `TimeControl` (e.g. `300+3`), `Result`, `Termination`.
- Decompress by streaming (`zstandard`); never load the whole file into memory.

## 5. Definitions

- **Eval before move:** eval after the opponent's previous move (mover's perspective).
- **Eval after move:** eval after this move (mover's perspective). Used for the label only, never as a feature.
- **Blunder (main label):** mover's eval drops by more than **2.0 pawns**. Sensitivity checks at 1.0 and 3.0.
- **Exclude:** moves without eval, the first move of the game, and optionally the first ~8 moves (opening theory), as a documented choice.
- **Time control bands:** bullet, blitz, rapid, classical (base time + 40 x increment). Analyze separately.

## 6. Features (all known BEFORE the move)

Allowed:
- Mover's rating, opponent's rating, rating difference, color
- Move number, time control band
- **Clock remaining at the start of the mover's turn**, and as a fraction of starting time
- Time-trouble flag (e.g. under 30 seconds; document the threshold)
- **Time spent on the mover's PREVIOUS move**
- Eval before move (mover's perspective)
- Legal move count (complexity proxy), material balance, is-in-check

**Not allowed (leakage):** time spent on the current move, eval after the move, the move played, game result, anything from later in the game.

## 7. Evaluation rules

- Split **by game ID** (`GroupShuffleSplit` / `GroupKFold`). Optional stricter variant: split by player.
- Blunders are rare: report **ROC-AUC and PR-AUC**, not accuracy.
- Baselines, in order: (1) base rate, (2) logistic regression on rating + move number only.
- Models: (3) gradient boosting with clock + position features, (4) interpretable logistic regression on clock features for effect sizes ("each 10 seconds less on the clock changes blunder odds by X%").
- Repeat with 5-10 seeds or bootstrap resamples; report confidence intervals.
- Break results down by rating band and time-control band.
- Log every run to **MLflow** (params, metrics, threshold, seed).
- Error analysis: 5-10 confidently wrong predictions with a one-line explanation each.

## 8. AWS setup (Free plan, S3 + Athena + IAM)

- Sign up on the **Free plan** (not Paid). Set a **Zero spend budget** alert immediately. Check Billing/Credits weekly.
- Create a **dedicated IAM user/role** scoped to my bucket only. Do not use root credentials.
- S3 layout: `raw/`, `bronze/`, `silver/`, `gold/`, `results/`. Partition Parquet by time-control band.
- **Athena:** external tables over the Parquet, set a query result location, and run at least 3 queries there (data-quality checks, blunder rate by clock bucket, rating-band summary).
- Query Parquet only (never raw PGN/CSV) to keep scans tiny.
- If Databricks Free Edition can't read S3 directly, export Athena results to CSV and upload to Databricks. Don't spend more than an hour on this.
- **Lambda is optional:** only for the Gemini audit, with the API key in an environment variable. If it's a hassle, run the audit locally.
- Delete large raw files when finished. Never leave anything running.

## 9. SQL requirements (about 10-15 queries, saved in `sql/`)

Each file has a comment saying what question it answers. Python stays the main language; SQL does data shaping and summaries.

- CASE-based cleaning and label query (mate caps, mover perspective, blunder flag)
- Data-quality check (nulls, duplicates, impossible clock values, class balance)
- CTE aggregations with GROUP BY / HAVING (blunder rate by clock bucket, rating band, time control)
- LAG query (time spent on the previous move)
- Running total / rolling window: `SUM() OVER (PARTITION BY game_id ORDER BY move_number)`
- RANK or NTILE query (players by time-trouble blunder rate)
- At least one join (model predictions joined back to the move table to find biggest misses)

## 10. Gemini audit (keep small)

- Test set of **300-500 positions**: balanced blunders/non-blunders as FEN + move played, with Stockfish-derived labels as ground truth.
- Prompt returns strict JSON: `{"blunder": true/false, "reason": "one sentence"}`.
- Cache every response. Respect free-tier limits (backoff, spread over days if needed).
- Metrics: precision, recall, F1, confusion matrix, plus brief error analysis.
- No prompt comparison or extra LLM features unless I'm ahead of schedule.

## 11. Three-week schedule

### Week 1: setup, data, baselines
- **Day 1:** Accounts (AWS Free plan + Zero spend budget, Databricks Free Edition, Gemini key). Repo skeleton, `.gitignore`, `.env.example`, `requirements.txt`.
- **Day 2:** Download a small Lichess file. Stream-read 20 games with python-chess. **Checkpoint:** report how many games have evals and clocks.
- **Day 3:** Write `parse_lichess.py` (one row per move with the fields in section 6, plus eval before/after in mover perspective). Unit-test on a few hand-checked games.
- **Day 4:** Parse ~50,000 games to Parquet. Define labels. Report class balance. **Checkpoint:** labeled dataset exists.
- **Day 5:** AWS: create bucket + IAM user, upload Parquet to S3 with the partitioned layout, create Athena tables, run the first Athena queries.
- **Day 6:** Databricks: bronze/silver tables. Baselines + evaluation harness (`evaluate.py`) + first MLflow runs.
- **Day 7:** Catch-up and 2-3 SQL practice problems.

### Week 2: modeling (core), then Gemini audit
- **Day 8:** Build `features.py`. Review every feature for leakage.
- **Day 9:** Gradient boosting vs. baselines in MLflow. **Checkpoint:** does it beat the rating-only baseline? If not, explain why.
- **Day 10:** Interpretable logistic model; results by rating band and time control.
- **Day 11:** Seeds/bootstrap CIs; threshold sensitivity (1.0 / 2.0 / 3.0).
- **Day 12:** SQL features and aggregations in Databricks (LAG, running totals, RANK/NTILE).
- **Day 13:** Build the Gemini audit set; write and test the prompt on 10 positions; run the full audit with caching.
- **Day 14:** Audit metrics and error analysis; SQL practice. **Checkpoint:** measured Gemini audit result.

### Week 3: analysis, dashboard, write-up
- **Day 15:** Finish SQL analysis (clock-bucket blunder rates, time-trouble streaks, join for biggest misses). Save as gold tables.
- **Day 16:** Model error analysis (5-10 confident misses). Optional: per-player analysis (is time-trouble susceptibility a stable trait?).
- **Day 17-18:** Export gold tables to CSV; build the Tableau Public dashboard (blunder rate vs. seconds remaining by rating band; model comparison with CIs; Gemini audit results). Publish.
- **Day 19:** Optional: run the trained model on my own Lichess games as a case study.
- **Day 20:** README: question, data source, method, results, limitations, how to rerun, dashboard link.
- **Day 21:** Resume bullets from **real** results. Buffer.

## 12. If I fall behind, cut in this order

1. Lambda (run the audit locally)
2. Per-player analysis
3. Threshold sensitivity runs
4. Personal-games case study
5. Tableau polish

**Never cut the evaluation.**

## 13. Limitations to state in the README

- "Blunder" depends on the eval threshold and on engine eval depth/quality.
- Lichess players are not representative of all chess players.
- Sampled subset of one month; results may differ across months and time controls.
- Gemini audit uses a small balanced sample, so rates are not population rates.
- Correlation, not causation: time pressure and blunders both depend on position difficulty.

## 14. Definition of done

- [ ] Parsed, labeled dataset with documented class balance
- [ ] Data in S3 (partitioned Parquet), queried with Athena, scoped IAM access
- [ ] Bronze/silver/gold tables in Databricks
- [ ] Baselines and main model in MLflow with game-level split and CIs
- [ ] Results by rating band and time control
- [ ] 10-15 SQL queries in `sql/` (CTEs, window functions, a join)
- [ ] Gemini audit with precision/recall and error analysis
- [ ] Tableau Public dashboard linked in README
- [ ] README with honest results and limitations
- [ ] No keys, data files, or fabricated numbers committed

## 15. Resume bullet templates (fill ONLY with real results)

- Parsed [N] moves from [X] Lichess games into partitioned Parquet in AWS S3, queried with Athena and Databricks SQL (CTEs, window functions) to build bronze/silver/gold tables.
- Modeled blunder risk with gradient boosting on clock and position features using a game-level split ([X] vs. [Y] AUC against a rating-only baseline), tracked in MLflow.
- Published a Tableau dashboard of blunder rate vs. time pressure by rating band, and audited Gemini's blunder detection against Stockfish on [N] positions ([X]% precision, [Y]% recall).
