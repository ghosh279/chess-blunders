# download lichess games, parse moves, run sql
# python -m src.data          parse annotated games to parquet
# python -m src.data inspect  count games with eval + clk
# python -m src.data sql      run queries.sql with duckdb
# python -m src.data upload   copy parquet to s3 if aws keys are set
# python -m src.data athena   make athena tables and run 3 queries

import io
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import chess
import chess.pgn
import pandas as pd
import zstandard
from dotenv import load_dotenv

DATA = Path("data")
PGN_PATH = DATA / "lichess_db_standard_rated_2017-04.pgn.zst"
PART2_PATH = DATA / "lichess_2017-04.part2"
MOVES_PATH = DATA / "moves.parquet"
MAX_GAMES = 50000
# 400 mb prefix, full month is bigger than we need
DOWNLOAD_BYTES = 419430400
LICHESS_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2017-04.pgn.zst"

eval_re = re.compile(r"\[%eval\s+([^\]]+)\]")
clk_re = re.compile(r"\[%clk\s+([^\]]+)\]")

PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

MATE_CAP = 10.0  # cap mate at 10 so one mate doesnt dominate


def parse_eval(eval_text):
    # "0.17" -> 0.17, "#3" -> 10, "#-2" -> -10
    if eval_text is None:
        return None
    text = str(eval_text).strip()
    if text.startswith("#"):
        try:
            mate_in = int(text[1:])
        except ValueError:
            return None
        if mate_in > 0:
            return MATE_CAP
        if mate_in < 0:
            return -MATE_CAP
        return None
    try:
        return float(text)
    except ValueError:
        return None


def to_mover_eval(white_eval, is_white):
    # pgn evals are from white view, flip for black
    if white_eval is None:
        return None
    if is_white:
        return white_eval
    return -white_eval


def eval_drop(eval_before, eval_after):
    # positive drop = position got worse for the mover
    if eval_before is None or eval_after is None:
        return None
    return eval_before - eval_after


def is_blunder(eval_before, eval_after, threshold=2.0):
    drop = eval_drop(eval_before, eval_after)
    if drop is None:
        return None
    return drop > threshold


def parse_clk(clk_text):
    # "0:05:00" -> 300 seconds
    if not clk_text:
        return None
    parts = str(clk_text).strip().split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        h, m, s = nums
        return h * 3600 + m * 60 + s
    if len(nums) == 2:
        m, s = nums
        return m * 60 + s
    return None


def parse_time_control(tc):
    # "300+3" -> 300, 3
    if not tc or tc == "-":
        return None, None
    if "+" not in str(tc):
        try:
            return int(tc), 0
        except ValueError:
            return None, None
    base, inc = str(tc).split("+", 1)
    try:
        return int(base), int(inc)
    except ValueError:
        return None, None


def time_control_band(base, inc):
    # lichess uses base + 40*inc
    if base is None or inc is None:
        return "unknown"
    est = base + 40 * inc
    if est < 180:
        return "bullet"
    if est < 480:
        return "blitz"
    if est < 1500:
        return "rapid"
    return "classical"


def rating_band(elo):
    if elo is None:
        return "unknown"
    if elo < 1200:
        return "<1200"
    if elo < 1500:
        return "1200-1499"
    if elo < 1800:
        return "1500-1799"
    if elo < 2100:
        return "1800-2099"
    return "2100+"


def material_balance(board, is_white):
    # mover material minus opponent material
    white = 0
    black = 0
    for piece_type, value in PIECE_VALUE.items():
        white += len(board.pieces(piece_type, chess.WHITE)) * value
        black += len(board.pieces(piece_type, chess.BLACK)) * value
    if is_white:
        return white - black
    return black - white


def get_eval_clk(comment):
    eval_match = eval_re.search(comment)
    clk_match = clk_re.search(comment)
    eval_text = eval_match.group(1) if eval_match else None
    clk_text = clk_match.group(1) if clk_match else None
    return parse_eval(eval_text), parse_clk(clk_text)


def game_id_from_site(site):
    if not site:
        return None
    return site.rstrip("/").split("/")[-1]


def parse_one_game(game):
    headers = game.headers
    site = headers.get("Site")
    game_id = game_id_from_site(site)
    base, inc = parse_time_control(headers.get("TimeControl"))
    tc_band = time_control_band(base, inc)

    try:
        white_elo = int(headers.get("WhiteElo"))
        black_elo = int(headers.get("BlackElo"))
    except (TypeError, ValueError):
        return []

    # cheap skip, most games have no evals
    has_eval = False
    has_clk = False
    node = game
    while node.variations:
        node = node.variation(0)
        comment = " ".join(node.comments)
        if eval_re.search(comment):
            has_eval = True
        if clk_re.search(comment):
            has_clk = True
        if has_eval and has_clk:
            break
    if not has_eval or not has_clk:
        return []

    nodes = []
    board = game.board()
    node = game
    ply = 0
    while node.variations:
        next_node = node.variation(0)
        ply += 1
        comment = " ".join(next_node.comments)
        white_eval, clk_after = get_eval_clk(comment)
        nodes.append({
            "ply": ply,
            "san": board.san(next_node.move),
            "fen_before": board.fen(),
            "white_eval": white_eval,
            "clk_after": clk_after,
            "n_legal": board.legal_moves.count(),
            "in_check": board.is_check(),
            "is_white": board.turn == chess.WHITE,
            "material": material_balance(board, board.turn == chess.WHITE),
        })
        board.push(next_node.move)
        node = next_node

    rows = []
    # first turn clock is the base time
    last_clk = {True: base, False: base}
    last_spent = {True: None, False: None}
    prev_white_eval = None

    for n in nodes:
        is_white = n["is_white"]
        move_number = (n["ply"] + 1) // 2
        clock_start = last_clk[is_white]
        clk_after = n["clk_after"]
        prev_move_time = last_spent[is_white]
        spent = None
        if clock_start is not None and clk_after is not None and inc is not None:
            # clk is after the move, increment already added
            spent = clock_start - clk_after + inc
            if spent < 0:
                spent = None

        eval_before = to_mover_eval(prev_white_eval, is_white)
        eval_after = to_mover_eval(n["white_eval"], is_white)

        # skip opening moves 1-8, and skip missing eval/clk
        keep = (
            n["ply"] > 1
            and move_number > 8
            and eval_before is not None
            and eval_after is not None
            and clock_start is not None
            and clk_after is not None
            and base is not None
        )

        if keep:
            clock_frac = clock_start / base if base else None
            mover_elo = white_elo if is_white else black_elo
            opp_elo = black_elo if is_white else white_elo
            rows.append({
                "game_id": game_id,
                "ply": n["ply"],
                "move_number": move_number,
                "is_white": is_white,
                "mover_elo": mover_elo,
                "opp_elo": opp_elo,
                "elo_diff": mover_elo - opp_elo,
                "rating_band": rating_band(mover_elo),
                "mover": headers.get("White") if is_white else headers.get("Black"),
                "time_control": headers.get("TimeControl"),
                "tc_base": base,
                "tc_inc": inc,
                "tc_band": tc_band,
                "clock_start": clock_start,
                "clock_frac": clock_frac,
                "time_trouble": clock_start < 30,  # under 30 sec
                "prev_move_time": prev_move_time,
                "eval_before": eval_before,
                "eval_after": eval_after,  # label only, not a feature
                "eval_drop": eval_drop(eval_before, eval_after),
                "is_blunder": is_blunder(eval_before, eval_after, 2.0),
                "is_blunder_1": is_blunder(eval_before, eval_after, 1.0),
                "is_blunder_3": is_blunder(eval_before, eval_after, 3.0),
                "n_legal": n["n_legal"],
                "material": n["material"],
                "in_check": n["in_check"],
                "fen_before": n["fen_before"],  # gemini audit only
                "move_played": n["san"],  # gemini audit only
            })

        if clk_after is not None:
            last_clk[is_white] = clk_after
        last_spent[is_white] = spent
        if n["white_eval"] is not None:
            prev_white_eval = n["white_eval"]

    return rows


def local_pgn(path):
    # onedrive can hang a long stream, so parse a local copy
    path = Path(path)
    dest = Path(tempfile.gettempdir()) / path.name
    if (not dest.exists()) or dest.stat().st_size != path.stat().st_size:
        print("copying pgn to", dest)
        shutil.copyfile(path, dest)
    return dest


def parse_file(path, max_games=MAX_GAMES):
    path = local_pgn(path)
    print("opening", path)
    fh = open(path, "rb")
    print("opened")
    reader = zstandard.ZstdDecompressor().stream_reader(fh)
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    all_rows = []
    kept_games = 0
    seen_games = 0
    try:
        while kept_games < max_games:
            try:
                game = chess.pgn.read_game(text)
            except Exception:
                print("stopped early, file may be incomplete")
                break
            if game is None:
                break
            seen_games += 1
            rows = parse_one_game(game)
            if rows:
                kept_games += 1
                all_rows.extend(rows)
            if seen_games % 5000 == 0:
                print("seen", seen_games, "kept", kept_games, "rows", len(all_rows))
    finally:
        text.close()
        fh.close()

    print("seen games:", seen_games)
    print("kept annotated games:", kept_games)
    print("move rows:", len(all_rows))
    return pd.DataFrame(all_rows)


def check_parser():
    # small hand checks so parse bugs show up fast
    assert parse_eval("0.17") == 0.17
    assert parse_eval("#3") == 10.0
    assert parse_eval("#-2") == -10.0
    assert to_mover_eval(1.5, False) == -1.5
    assert is_blunder(1.0, -1.1, 2.0) is True
    assert parse_clk("0:05:00") == 300

    pgn = """
[Site "https://lichess.org/testhand"]
[White "a"]
[Black "b"]
[WhiteElo "1500"]
[BlackElo "1600"]
[TimeControl "300+0"]
[Result "0-1"]

1. e4 { [%eval 0.2] [%clk 0:05:00] } 1... e5 { [%eval 0.2] [%clk 0:05:00] }
2. Nf3 { [%eval 0.3] [%clk 0:04:58] } 2... Nc6 { [%eval 0.3] [%clk 0:04:58] }
3. Bb5 { [%eval 0.3] [%clk 0:04:56] } 3... a6 { [%eval 0.3] [%clk 0:04:56] }
4. Ba4 { [%eval 0.3] [%clk 0:04:54] } 4... Nf6 { [%eval 0.3] [%clk 0:04:54] }
5. O-O { [%eval 0.3] [%clk 0:04:52] } 5... Be7 { [%eval 0.3] [%clk 0:04:52] }
6. Re1 { [%eval 0.3] [%clk 0:04:50] } 6... b5 { [%eval 0.3] [%clk 0:04:50] }
7. Bb3 { [%eval 0.3] [%clk 0:04:48] } 7... d6 { [%eval 0.3] [%clk 0:04:48] }
8. c3 { [%eval 0.3] [%clk 0:04:46] } 8... O-O { [%eval 0.3] [%clk 0:04:46] }
9. d4 { [%eval -2.0] [%clk 0:04:40] } 9... exd4 { [%eval -2.0] [%clk 0:04:44] }
0-1
"""
    game = chess.pgn.read_game(io.StringIO(pgn))
    rows = parse_one_game(game)
    assert rows[0]["move_number"] == 9
    assert rows[0]["eval_before"] == 0.3
    assert rows[0]["eval_after"] == -2.0
    assert rows[0]["is_blunder"] is True
    assert rows[0]["clock_start"] == 286
    assert rows[0]["prev_move_time"] == 2
    print("parser checks passed")


def download_prefix():
    # only grab the start of the month file
    DATA.mkdir(exist_ok=True)
    if PGN_PATH.exists() and PGN_PATH.stat().st_size >= DOWNLOAD_BYTES:
        print("pgn already", PGN_PATH.stat().st_size, "bytes")
        return
    part2_need = DOWNLOAD_BYTES - 104857600
    if PART2_PATH.exists() and PGN_PATH.exists() and PGN_PATH.stat().st_size == 104857600:
        if PART2_PATH.stat().st_size >= part2_need:
            # join the 2 range downloads
            with open(PGN_PATH, "ab") as out, open(PART2_PATH, "rb") as inp:
                while True:
                    chunk = inp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            print("joined parts, pgn bytes", PGN_PATH.stat().st_size)
            return
        print("part2 still downloading,", PART2_PATH.stat().st_size, "bytes")
        return
    if PGN_PATH.exists():
        print("using existing pgn,", PGN_PATH.stat().st_size, "bytes")
        return
    print("downloading first", DOWNLOAD_BYTES, "bytes")
    req = urllib.request.Request(LICHESS_URL, headers={"Range": f"bytes=0-{DOWNLOAD_BYTES - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(PGN_PATH, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    print("saved", PGN_PATH, PGN_PATH.stat().st_size)


def inspect_coverage(path, n_games=5000):
    # day 2 check: how many games have eval and clk
    fh = open(path, "rb")
    reader = zstandard.ZstdDecompressor().stream_reader(fh)
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    games = with_eval = with_clk = with_both = 0
    try:
        while games < n_games:
            try:
                game = chess.pgn.read_game(text)
            except Exception:
                print("stopped early, file may be incomplete")
                break
            if game is None:
                break
            games += 1
            comments = []
            node = game
            while node.variations:
                node = node.variation(0)
                comments.append(" ".join(node.comments))
            blob = " ".join(comments)
            has_eval = bool(eval_re.search(blob))
            has_clk = bool(clk_re.search(blob))
            with_eval += int(has_eval)
            with_clk += int(has_clk)
            with_both += int(has_eval and has_clk)
    finally:
        text.close()
        fh.close()
    print("games_scanned:", games)
    print("with_eval:", with_eval)
    print("with_clk:", with_clk)
    print("with_eval_and_clk:", with_both)
    if games:
        print("eval_rate:", round(with_eval / games, 4))
        print("clk_rate:", round(with_clk / games, 4))
        print("eval_and_clk_rate:", round(with_both / games, 4))


def save_partitions(df):
    # one parquet per time control, athena can skip the rest
    root = DATA / "silver"
    for band, part in df.groupby("tc_band"):
        folder = root / f"tc_band={band}"
        folder.mkdir(parents=True, exist_ok=True)
        part.to_parquet(folder / "moves.parquet", index=False)
        print("partition", band, len(part))


def load_queries(path="queries.sql"):
    # each query starts with a line like -- name: class_balance
    parts = re.split(r"^-- name: (\w+)\n", Path(path).read_text(encoding="utf-8"), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def run_sql():
    import duckdb

    if not MOVES_PATH.exists():
        raise SystemExit("run python -m src.data first")

    con = duckdb.connect()
    con.execute(f"CREATE VIEW moves AS SELECT * FROM read_parquet('{MOVES_PATH.as_posix()}')")
    pred_path = DATA / "test_predictions.parquet"
    if pred_path.exists():
        con.execute(
            f"CREATE VIEW predictions AS SELECT * FROM read_parquet('{pred_path.as_posix()}')"
        )

    out_dir = Path("dashboards")
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_dir = DATA / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)

    for name, query in load_queries().items():
        query = query.strip()
        if not query:
            continue
        # skip prediction join until model preds exist
        if "predictions" in query and not pred_path.exists():
            print("skip", name, "(no predictions yet)")
            continue
        print("===", name, "===")
        df = con.execute(query).df()
        print(df.head(12).to_string(index=False))
        df.to_csv(gold_dir / f"{name}.csv", index=False)
        # small tables for tableau
        if name in ["blunder_by_clock", "blunder_by_rating", "blunder_by_tc", "clock_by_rating_tc", "time_trouble"]:
            df.to_csv(out_dir / f"{name}.csv", index=False)
        print()


def upload_s3():
    load_dotenv()
    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("AWS_ACCESS_KEY_ID")
    if not bucket or not key:
        print("aws keys or bucket not set, skip upload")
        return
    import boto3

    s3 = boto3.client("s3")
    s3.upload_file(str(MOVES_PATH), bucket, "bronze/moves.parquet")
    print("uploaded bronze/moves.parquet")
    silver = DATA / "silver"
    if silver.exists():
        for path in silver.rglob("*.parquet"):
            key = "silver/" + path.relative_to(silver).as_posix()
            s3.upload_file(str(path), bucket, key)
            print("uploaded", key)
    gold = DATA / "gold"
    if gold.exists():
        for path in gold.glob("*.csv"):
            s3.upload_file(str(path), bucket, "gold/" + path.name)
            print("uploaded gold/" + path.name)


# columns in the parquet files. tc_band stays here for bronze
MOVE_COLS = """
  game_id string,
  ply bigint,
  move_number bigint,
  is_white boolean,
  mover_elo bigint,
  opp_elo bigint,
  elo_diff bigint,
  rating_band string,
  mover string,
  time_control string,
  tc_base bigint,
  tc_inc bigint,
  tc_band string,
  clock_start bigint,
  clock_frac double,
  time_trouble boolean,
  prev_move_time double,
  eval_before double,
  eval_after double,
  eval_drop double,
  is_blunder boolean,
  is_blunder_1 boolean,
  is_blunder_3 boolean,
  n_legal bigint,
  material bigint,
  in_check boolean,
  fen_before string,
  move_played string
"""

# silver is partitioned by tc_band, so that col is not in the file list
SILVER_COLS = MOVE_COLS.replace("  tc_band string,\n", "")


def wait_athena(athena, qid):
    while True:
        st = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        state = st["State"]
        if state in ("SUCCEEDED", "FAILED", "CANCELLED"):
            if state != "SUCCEEDED":
                raise SystemExit(st.get("StateChangeReason", state))
            return
        time.sleep(1)


def athena_sql(athena, sql, database=None):
    kwargs = {
        "QueryString": sql,
        "ResultConfiguration": {"OutputLocation": os.getenv("ATHENA_OUTPUT_S3")},
    }
    if database:
        kwargs["QueryExecutionContext"] = {"Database": database}
    qid = athena.start_query_execution(**kwargs)["QueryExecutionId"]
    wait_athena(athena, qid)
    return qid


def print_athena(athena, qid):
    rows = athena.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"]
    for row in rows:
        vals = [c.get("VarCharValue", "") for c in row["Data"]]
        print("\t".join(vals))


def run_athena():
    load_dotenv()
    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("AWS_ACCESS_KEY_ID")
    out = os.getenv("ATHENA_OUTPUT_S3")
    if not bucket or not key or not out:
        print("aws keys, bucket, or athena output not set, skip athena")
        return
    import boto3

    athena = boto3.client("athena")
    db = "chess_blunders"
    athena_sql(athena, f"CREATE DATABASE IF NOT EXISTS {db}")
    athena_sql(
        athena,
        f"""
        CREATE EXTERNAL TABLE IF NOT EXISTS {db}.moves (
        {MOVE_COLS}
        )
        STORED AS PARQUET
        LOCATION 's3://{bucket}/bronze/'
        """,
    )
    athena_sql(
        athena,
        f"""
        CREATE EXTERNAL TABLE IF NOT EXISTS {db}.silver_moves (
        {SILVER_COLS}
        )
        PARTITIONED BY (tc_band string)
        STORED AS PARQUET
        LOCATION 's3://{bucket}/silver/'
        """,
    )
    # pick up tc_band= folders already on s3
    athena_sql(athena, f"MSCK REPAIR TABLE {db}.silver_moves", db)

    queries = {
        "missing_values": f"""
            SELECT
              COUNT(*) AS total_rows,
              SUM(CASE WHEN clock_start IS NULL THEN 1 ELSE 0 END) AS null_clock,
              SUM(CASE WHEN eval_before IS NULL THEN 1 ELSE 0 END) AS null_eval_before,
              SUM(CASE WHEN mover_elo IS NULL THEN 1 ELSE 0 END) AS null_elo
            FROM {db}.moves
        """,
        "blunder_by_clock": f"""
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
            FROM {db}.moves
            GROUP BY 1
            ORDER BY MIN(clock_start)
        """,
        "blunder_by_rating": f"""
            SELECT
              rating_band,
              AVG(CAST(is_blunder AS INTEGER)) AS blunder_rate,
              COUNT(*) AS moves
            FROM {db}.moves
            GROUP BY rating_band
            ORDER BY rating_band
        """,
    }
    results_dir = DATA / "results"
    results_dir.mkdir(exist_ok=True)
    for name, sql in queries.items():
        print("===", name, "===")
        qid = athena_sql(athena, sql, db)
        print_athena(athena, qid)
        print()


def main():
    DATA.mkdir(exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "parse"

    if cmd == "sql":
        run_sql()
        return
    if cmd == "upload":
        upload_s3()
        return
    if cmd == "athena":
        run_athena()
        return
    if cmd == "check":
        check_parser()
        return
    if cmd == "inspect":
        inspect_coverage(PGN_PATH)
        return
    if cmd == "download":
        download_prefix()
        return

    check_parser()
    download_prefix()
    print("pgn exists", PGN_PATH.exists())
    if not PGN_PATH.exists():
        raise SystemExit("missing " + str(PGN_PATH))

    df = parse_file(PGN_PATH, MAX_GAMES)
    df.to_parquet(MOVES_PATH, index=False)
    save_partitions(df)
    print("wrote", MOVES_PATH)
    if len(df):
        print("games:", df["game_id"].nunique())
        print("blunder rate 2.0:", round(df["is_blunder"].mean(), 4))
        print("blunder rate 1.0:", round(df["is_blunder_1"].mean(), 4))
        print("blunder rate 3.0:", round(df["is_blunder_3"].mean(), 4))


if __name__ == "__main__":
    main()
