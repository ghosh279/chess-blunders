# train blunder models and optionally run the gemini audit
# python -m src.model
# python -m src.model audit
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import BASELINE_COLS, CLOCK_COLS, FEATURE_COLS, add_model_columns, make_xy

DATA = Path("data")
MOVES_PATH = DATA / "moves.parquet"
PRED_PATH = DATA / "test_predictions.parquet"
RESULTS = DATA / "results"
CACHE = Path("cache")
SEED = 42
N_BOOT = 200
AUDIT_N = 400  # 200 blunders + 200 not
GEMINI_MODEL = "gemini-3.5-flash-lite"


# ---- scoring ----


def split_by_game(x, y, groups, seed=SEED):
    # same game cant sit in train and test
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(x, y, groups))
    return train_idx, test_idx


def score_probs(y_true, y_score):
    y_true = np.array(y_true)
    out = {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "base_rate": float(y_true.mean()) if len(y_true) else None,
        "roc_auc": None,
        "pr_auc": None,
    }
    if len(np.unique(y_true)) >= 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    if y_true.sum() > 0:
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    return out


def bootstrap_ci(y_true, y_score, groups, n_boot=N_BOOT, seed=SEED):
    # resample games, not moves
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    groups = np.array(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    buckets = [np.where(inv == i)[0] for i in range(len(uniq))]
    roc_vals = []
    pr_vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([buckets[i] for i in pick])
        scored = score_probs(y_true[idx], y_score[idx])
        if scored["roc_auc"] is not None:
            roc_vals.append(scored["roc_auc"])
        if scored["pr_auc"] is not None:
            pr_vals.append(scored["pr_auc"])
    out = {"n_boot": n_boot}
    if roc_vals:
        out["roc_auc_ci_low"] = float(np.percentile(roc_vals, 2.5))
        out["roc_auc_ci_high"] = float(np.percentile(roc_vals, 97.5))
    if pr_vals:
        out["pr_auc_ci_low"] = float(np.percentile(pr_vals, 2.5))
        out["pr_auc_ci_high"] = float(np.percentile(pr_vals, 97.5))
    return out


def fit_logistic(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return model.fit(x, y)


def fit_boost(x, y, seed=SEED):
    # faster gradient boosting, works on this many rows
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.08,
        max_iter=150,
        random_state=seed,
    )
    return model.fit(x, y)


def by_group(df, group_col, y_col, score_col):
    rows = []
    for name, part in df.groupby(group_col):
        scored = score_probs(part[y_col], part[score_col])
        scored[group_col] = name
        rows.append(scored)
    return rows


def clock_odds(train, cols):
    # unscaled logistic so coef is per 1 second / 1 unit
    model = LogisticRegression(max_iter=500)
    model.fit(train[cols], train["is_blunder"].astype(int))
    coefs = dict(zip(cols, model.coef_[0]))
    clock_coef = coefs.get("clock_start")
    odds_10s_less = None
    if clock_coef is not None:
        # 10 seconds less on the clock
        odds_10s_less = float(np.exp(-10 * clock_coef))
    return {
        "coefs": {k: float(v) for k, v in coefs.items()},
        "intercept": float(model.intercept_[0]),
        "odds_ratio_10s_less": odds_10s_less,
        "pct_odds_change_10s_less": None if odds_10s_less is None else float((odds_10s_less - 1) * 100),
    }


def confident_misses(test, n=8):
    # high predicted chance but not a blunder, or low chance and it was
    df = test.copy()
    df["abs_err"] = np.where(
        df["is_blunder"].astype(int) == 1,
        1 - df["pred_boost"],
        df["pred_boost"],
    )
    wrong = df[
        ((df["pred_boost"] >= 0.7) & (df["is_blunder"] == False))
        | ((df["pred_boost"] <= 0.15) & (df["is_blunder"] == True))
    ]
    if len(wrong) < n:
        wrong = df.sort_values("abs_err", ascending=False)
    rows = []
    for row in wrong.sort_values("abs_err", ascending=False).head(n).itertuples():
        if row.is_blunder:
            note = "model thought safe, eval dropped a lot"
        else:
            note = "model thought blunder, eval held"
        rows.append({
            "game_id": row.game_id,
            "move_number": int(row.move_number),
            "is_blunder": bool(row.is_blunder),
            "pred_boost": float(row.pred_boost),
            "clock_start": float(row.clock_start),
            "eval_before": float(row.eval_before),
            "note": note,
        })
    return rows


def train_one(df, label_col, cols, kind, seed=SEED):
    # same rows for every model so the comparison is fair
    _, _, _, clean = make_xy(df, FEATURE_COLS, label_col)
    x = clean[cols]
    y = clean[label_col].astype(int)
    groups = clean["game_id"]
    train_idx, test_idx = split_by_game(x, y, groups, seed)
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_test = groups.iloc[test_idx]
    clean_test = clean.iloc[test_idx].copy()

    if kind == "base":
        rate = float(y_train.mean())
        pred = np.full(len(y_test), rate)
        model = None
    elif kind == "boost":
        model = fit_boost(x_train, y_train, seed)
        pred = model.predict_proba(x_test)[:, 1]
    else:
        model = fit_logistic(x_train, y_train)
        pred = model.predict_proba(x_test)[:, 1]

    scored = score_probs(y_test, pred)
    scored.update(bootstrap_ci(y_test, pred, g_test, seed=seed))
    clean_test["pred"] = pred
    clean_test["y"] = y_test.to_numpy()
    return model, scored, clean_test


def main_train():
    if not MOVES_PATH.exists():
        raise SystemExit("run python -m src.data first")

    df = add_model_columns(pd.read_parquet(MOVES_PATH))
    RESULTS.mkdir(parents=True, exist_ok=True)

    runs = [
        ("base_rate", FEATURE_COLS, "base", "is_blunder"),
        ("rating_move", BASELINE_COLS, "logit", "is_blunder"),
        ("clock_logit", CLOCK_COLS, "logit", "is_blunder"),
        ("boost", FEATURE_COLS, "boost", "is_blunder"),
        ("boost_t1", FEATURE_COLS, "boost", "is_blunder_1"),
        ("boost_t3", FEATURE_COLS, "boost", "is_blunder_3"),
    ]

    results = {"models": {}, "by_rating": {}, "by_tc": {}, "seeds": []}
    test_pred = None

    mlflow.set_experiment("chess_blunders")
    for name, cols, kind, label in runs:
        model, scored, test = train_one(df, label, cols, kind)
        results["models"][name] = scored
        print(name, scored)

        with mlflow.start_run(run_name=name):
            mlflow.log_params({
                "model": name,
                "label": label,
                "seed": SEED,
                "n_features": len(cols),
            })
            for key in ["roc_auc", "pr_auc", "base_rate", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc_ci_low", "pr_auc_ci_high"]:
                if scored.get(key) is not None:
                    mlflow.log_metric(key, scored[key])

        if name == "boost":
            test_pred = test
            results["by_rating"] = by_group(test, "rating_band", "y", "pred")
            results["by_tc"] = by_group(test, "tc_band", "y", "pred")
            results["misses"] = confident_misses(test.assign(is_blunder=test["y"], pred_boost=test["pred"]))

    # 5 seeds for the main boosting model
    seed_scores = []
    for seed in [1, 2, 3, 4, 5]:
        _, scored, _ = train_one(df, "is_blunder", FEATURE_COLS, "boost", seed=seed)
        seed_scores.append(scored["roc_auc"])
        print("seed", seed, "roc_auc", scored["roc_auc"])
    results["seeds"] = {
        "roc_auc": seed_scores,
        "mean": float(np.mean(seed_scores)),
        "low": float(np.min(seed_scores)),
        "high": float(np.max(seed_scores)),
    }

    # clock effect sizes on the train split from seed 42
    _, _, _, clean = make_xy(df, FEATURE_COLS, "is_blunder")
    x = clean[FEATURE_COLS]
    y = clean["is_blunder"].astype(int)
    groups = clean["game_id"]
    train_idx, _ = split_by_game(x, y, groups, SEED)
    train = clean.iloc[train_idx]
    results["clock_odds"] = clock_odds(train, CLOCK_COLS)
    # clock_start and clock_frac overlap, so 10s odds use clock_start only
    results["clock_odds_seconds"] = clock_odds(train, ["clock_start"])
    print("clock odds", results["clock_odds"])
    print("clock odds seconds", results["clock_odds_seconds"])

    dash = Path("dashboards")
    dash.mkdir(exist_ok=True)
    rows = []
    for name, scored in results["models"].items():
        rows.append({"model": name, **scored})
    pd.DataFrame(rows).to_csv(dash / "model_metrics.csv", index=False)

    # save test preds for sql join
    keep = [
        "game_id", "ply", "move_number", "rating_band", "tc_band",
        "clock_start", "eval_before", "is_blunder", "pred",
    ]
    out = test_pred[keep].rename(columns={"pred": "pred_boost"})
    out.to_parquet(PRED_PATH, index=False)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", PRED_PATH)
    print("wrote", RESULTS / "metrics.json")


# ---- gemini audit ----


def prompt_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_gemini_json(text):
    if not text:
        return None
    blob = text.strip()
    if blob.startswith("```"):
        blob = blob.strip("`")
        blob = blob.replace("json", "", 1).strip()
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        start = blob.find("{")
        end = blob.rfind("}")
        if start < 0 or end < 0:
            return None
        try:
            data = json.loads(blob[start:end + 1])
        except json.JSONDecodeError:
            return None
    if "blunder" not in data:
        return None
    return {
        "blunder": bool(data["blunder"]),
        "reason": str(data.get("reason", "")),
    }


def ask_gemini(client, prompt):
    # wait and try again if free tier says slow down
    for attempt in range(6):
        try:
            resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            return resp.text
        except Exception as error:
            wait = 5 * (attempt + 1)
            print("gemini error", type(error).__name__, "wait", wait)
            time.sleep(wait)
    return None


def build_audit_set(df):
    blunders = df[df["is_blunder"] == True]
    ok = df[df["is_blunder"] == False]
    n = min(AUDIT_N // 2, len(blunders), len(ok))
    a = blunders.sample(n=n, random_state=SEED)
    b = ok.sample(n=n, random_state=SEED)
    return pd.concat([a, b]).sample(frac=1, random_state=SEED).reset_index(drop=True)


def audit_metrics(rows):
    tp = fp = tn = fn = 0
    bad = 0
    for row in rows:
        if row.get("gemini_blunder") is None:
            bad += 1
            continue
        actual = bool(row["is_blunder"])
        pred = bool(row["gemini_blunder"])
        if actual and pred:
            tp += 1
        elif (not actual) and pred:
            fp += 1
        elif (not actual) and (not pred):
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "n": tp + fp + tn + fn,
        "parse_fail": bad,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main_audit():
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY missing in .env")
    if not MOVES_PATH.exists():
        raise SystemExit("run python -m src.data first")

    CACHE.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(MOVES_PATH)
    sample = build_audit_set(df)
    client = genai.Client(api_key=key)

    rows = []
    for i, row in sample.iterrows():
        prompt = (
            "chess position audit. reply with json only, no markdown.\n"
            '{"blunder": true or false, "reason": "one sentence"}\n'
            f"fen: {row['fen_before']}\n"
            f"move played: {row['move_played']}\n"
            "was this move a blunder?"
        )
        path = CACHE / (prompt_hash(prompt) + ".json")
        if path.exists():
            parsed = json.loads(path.read_text(encoding="utf-8"))
        else:
            text = ask_gemini(client, prompt)
            parsed = parse_gemini_json(text)
            path.write_text(json.dumps({"raw": text, "parsed": parsed}), encoding="utf-8")
            time.sleep(4.2)  # free tier is about 15 requests a minute
        gemini_blunder = None if parsed is None else parsed.get("blunder")
        reason = None if parsed is None else parsed.get("reason")
        if parsed is not None and "parsed" in parsed:
            inner = parsed.get("parsed") or {}
            gemini_blunder = inner.get("blunder")
            reason = inner.get("reason")
        rows.append({
            "game_id": row["game_id"],
            "ply": int(row["ply"]),
            "fen_before": row["fen_before"],
            "move_played": row["move_played"],
            "is_blunder": bool(row["is_blunder"]),
            "eval_drop": float(row["eval_drop"]),
            "gemini_blunder": gemini_blunder,
            "reason": reason,
        })
        if (i + 1) % 20 == 0:
            print("audit", i + 1, "/", len(sample))

    metrics = audit_metrics(rows)
    print("audit metrics", metrics)
    misses = [r for r in rows if r["gemini_blunder"] is not None and r["gemini_blunder"] != r["is_blunder"]]
    out = {"metrics": metrics, "misses": misses[:10], "n_sample": len(rows)}
    (RESULTS / "gemini_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(RESULTS / "gemini_audit.csv", index=False)
    print("wrote", RESULTS / "gemini_audit.json")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "audit":
        main_audit()
    else:
        main_train()
