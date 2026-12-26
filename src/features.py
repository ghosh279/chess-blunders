# features known before the move
# dont use current move time, eval after, the move, or result

FEATURE_COLS = [
    "mover_elo",
    "opp_elo",
    "elo_diff",
    "is_white",
    "move_number",
    "clock_start",
    "clock_frac",
    "time_trouble",
    "prev_move_time",
    "eval_before",
    "n_legal",
    "material",
    "in_check",
    "tc_bullet",
    "tc_blitz",
    "tc_rapid",
    "tc_classical",
]

# simple baseline: rating + move number
BASELINE_COLS = ["mover_elo", "move_number"]

# clock features for the logistic model
CLOCK_COLS = ["clock_start", "clock_frac", "time_trouble", "prev_move_time"]


def add_model_columns(df):
    # one hot time control
    out = df.copy()
    out["tc_bullet"] = (out["tc_band"] == "bullet").astype(int)
    out["tc_blitz"] = (out["tc_band"] == "blitz").astype(int)
    out["tc_rapid"] = (out["tc_band"] == "rapid").astype(int)
    out["tc_classical"] = (out["tc_band"] == "classical").astype(int)
    out["is_white"] = out["is_white"].astype(int)
    out["time_trouble"] = out["time_trouble"].astype(int)
    out["in_check"] = out["in_check"].astype(int)
    return out


def make_xy(df, cols, label_col="is_blunder"):
    clean = df.dropna(subset=cols + [label_col, "game_id"]).copy()
    x = clean[cols]
    y = clean[label_col].astype(int)
    groups = clean["game_id"]
    return x, y, groups, clean
