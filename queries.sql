-- run with python -m src.data sql

-- name: missing_values
-- count missing values
SELECT
  COUNT(*) AS total_rows,
  SUM(CASE WHEN clock_start IS NULL THEN 1 ELSE 0 END) AS null_clock,
  SUM(CASE WHEN eval_before IS NULL THEN 1 ELSE 0 END) AS null_eval_before,
  SUM(CASE WHEN mover_elo IS NULL THEN 1 ELSE 0 END) AS null_elo
FROM moves;

-- name: duplicate_moves
-- find the same ply saved more than once
SELECT game_id, ply, COUNT(*) AS n
FROM moves
GROUP BY game_id, ply
HAVING COUNT(*) > 1;

-- name: impossible_clock
-- find bad clock times
-- increment can push the clock above the base time
SELECT game_id, ply, clock_start, clock_frac
FROM moves
WHERE clock_start < 0
   OR clock_frac < 0
   OR clock_frac > 5;

-- name: class_balance
-- blunder rate at 1, 2 and 3 pawn drops
SELECT
  COUNT(*) AS moves,
  COUNT(DISTINCT game_id) AS games,
  AVG(CAST(is_blunder_1 AS INTEGER)) AS rate_1,
  AVG(CAST(is_blunder AS INTEGER)) AS rate_2,
  AVG(CAST(is_blunder_3 AS INTEGER)) AS rate_3
FROM moves;

-- name: label_from_eval
-- rebuild the blunder flag from eval drop, mate already capped in python
SELECT
  COUNT(*) AS moves,
  SUM(CASE WHEN eval_before - eval_after > 2.0 THEN 1 ELSE 0 END) AS sql_blunders,
  SUM(CASE WHEN is_blunder THEN 1 ELSE 0 END) AS python_blunders
FROM moves;

-- name: blunder_by_clock
-- blunder rate by seconds left at the start of the turn
SELECT
  CASE
    WHEN clock_start < 30 THEN '0-29s'
    WHEN clock_start < 60 THEN '30-59s'
    WHEN clock_start < 120 THEN '60-119s'
    WHEN clock_start < 300 THEN '2-5 min'
    ELSE '5 min+'
  END AS clock_bucket,
  AVG(CAST(is_blunder AS INTEGER)) AS blunder_rate,
  COUNT(*) AS moves
FROM moves
GROUP BY 1
ORDER BY MIN(clock_start);

-- name: blunder_by_rating
-- blunder rate by rating band
SELECT
  rating_band,
  AVG(CAST(is_blunder AS INTEGER)) AS blunder_rate,
  COUNT(*) AS moves
FROM moves
GROUP BY rating_band
ORDER BY rating_band;

-- name: blunder_by_tc
-- blunder rate by time control
SELECT
  tc_band,
  AVG(CAST(is_blunder AS INTEGER)) AS blunder_rate,
  COUNT(*) AS moves
FROM moves
GROUP BY tc_band
ORDER BY tc_band;

-- name: time_trouble
-- blunder rate with and without time trouble
SELECT
  time_trouble,
  AVG(CAST(is_blunder AS INTEGER)) AS blunder_rate,
  COUNT(*) AS moves
FROM moves
GROUP BY time_trouble;

-- name: clock_by_rating_tc
-- clock bucket by rating and time control, for the dashboard
SELECT
  rating_band,
  tc_band,
  CASE
    WHEN clock_start < 30 THEN '0-29s'
    WHEN clock_start < 60 THEN '30-59s'
    WHEN clock_start < 120 THEN '60-119s'
    WHEN clock_start < 300 THEN '2-5 min'
    ELSE '5 min+'
  END AS clock_bucket,
  AVG(CAST(is_blunder AS INTEGER)) AS blunder_rate,
  COUNT(*) AS moves
FROM moves
GROUP BY 1, 2, 3
HAVING COUNT(*) >= 50
ORDER BY rating_band, tc_band, MIN(clock_start);

-- name: prev_move_time_lag
-- time spent on the previous move using lag
-- clk after last turn is this turn start, increment already in clk
WITH ordered AS (
  SELECT
    game_id,
    ply,
    is_white,
    clock_start,
    tc_inc,
    LAG(clock_start) OVER (
      PARTITION BY game_id, is_white
      ORDER BY ply
    ) AS prev_clock_start
  FROM moves
)
SELECT
  game_id,
  ply,
  prev_clock_start - clock_start + tc_inc AS prev_move_time_sql,
  prev_clock_start,
  clock_start
FROM ordered
WHERE prev_clock_start IS NOT NULL
LIMIT 20;

-- name: running_blunders
-- running blunder count inside each game
SELECT
  game_id,
  ply,
  is_blunder,
  SUM(CAST(is_blunder AS INTEGER)) OVER (
    PARTITION BY game_id
    ORDER BY ply
  ) AS blunders_so_far
FROM moves
ORDER BY game_id, ply
LIMIT 30;

-- name: player_time_trouble
-- players ranked by time trouble blunder rate
WITH player_rates AS (
  SELECT
    mover,
    AVG(CAST(is_blunder AS INTEGER)) AS trouble_blunder_rate,
    COUNT(*) AS trouble_moves
  FROM moves
  WHERE time_trouble
  GROUP BY mover
  HAVING COUNT(*) >= 20
)
SELECT
  mover,
  trouble_blunder_rate,
  trouble_moves,
  RANK() OVER (ORDER BY trouble_blunder_rate DESC) AS rate_rank,
  NTILE(4) OVER (ORDER BY trouble_blunder_rate DESC) AS rate_quartile
FROM player_rates
ORDER BY rate_rank
LIMIT 25;

-- name: biggest_misses
-- model predictions joined back to moves
SELECT
  m.game_id,
  m.ply,
  m.move_number,
  m.rating_band,
  m.tc_band,
  m.clock_start,
  m.is_blunder,
  p.pred_boost,
  ABS(p.pred_boost - CAST(m.is_blunder AS INTEGER)) AS abs_error
FROM predictions p
JOIN moves m
  ON p.game_id = m.game_id
 AND p.ply = m.ply
ORDER BY abs_error DESC
LIMIT 25;
