"""Train LightGBM and compare it with the baselines.

Tuning uses the last two training years. The comparison is reported on 2024, which
training never sees. The 2025+ test split is deliberately not touched here.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from tennis_wp.build_master import PROCESSED
from tennis_wp.download import ROOT
from tennis_wp.features import FEATURES, MONOTONE

MODEL_PATH = ROOT / "models" / "lgbm.txt"
REPORTS = ROOT / "reports"

TUNE_START = pd.Timestamp("2022-01-01")
MAX_ROUNDS = 1500

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    # Points of one match share one label, so a leaf needs many matches to mean anything.
    "min_data_in_leaf": 5000,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "monotone_constraints": [MONOTONE.get(f, 0) for f in FEATURES],
    "monotone_constraints_method": "advanced",
    "num_threads": 6,
    "seed": 7,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}

BASELINES = {
    "Elo only": "elo_prob",
    "Score only": "score_only",
    "Elo + Markov": "markov_pre",
    "Live Markov": "markov_live",
}


def load_rows(splits: list[str]) -> pd.DataFrame:
    """Features with label, date and a weight that makes every match count equally."""
    matches = pd.read_parquet(PROCESSED / "matches.parquet")
    matches = matches[matches["split"].isin(splits)]
    keep = [("match_id", "in", matches["match_id"].tolist())]
    rows = pd.read_parquet(PROCESSED / "features.parquet", filters=keep)
    info = matches[["match_id", "date", "split", "p1_won"]]
    rows = rows.merge(info, on="match_id", validate="many_to_one")
    length = rows.groupby("match_id")["point_no"].transform("size")
    rows["weight"] = length.mean() / length
    rows["progress"] = rows.groupby("match_id").cumcount() / length
    return rows


def as_dataset(rows: pd.DataFrame, reference: lgb.Dataset | None = None) -> lgb.Dataset:
    return lgb.Dataset(rows[FEATURES], rows["p1_won"], weight=rows["weight"], reference=reference)


def fit(rows: pd.DataFrame, params: dict = PARAMS) -> tuple[lgb.Booster, int]:
    """Choose the number of trees on the last two years, then refit on everything."""
    fitting = as_dataset(rows[rows["date"] < TUNE_START])
    tuning = as_dataset(rows[rows["date"] >= TUNE_START], reference=fitting)
    trial = lgb.train(
        params, fitting, MAX_ROUNDS, [tuning], callbacks=[lgb.early_stopping(75, verbose=False)]
    )
    rounds = trial.best_iteration
    return lgb.train(params, as_dataset(rows), rounds), rounds


def losses(prob, won) -> np.ndarray:
    prob = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    return -np.where(won == 1, np.log(prob), np.log(1 - prob))


def scores(prob, rows: pd.DataFrame) -> dict:
    won, weight = rows["p1_won"].to_numpy(), rows["weight"].to_numpy()
    prob = np.asarray(prob, dtype=float)
    return {
        "log_loss": float(np.average(losses(prob, won), weights=weight)),
        "brier": float(np.average((prob - won) ** 2, weights=weight)),
        "accuracy": float(np.average((prob > 0.5) == won, weights=weight)),
    }


def accuracy_by_stage(predictions: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Accuracy at the point where a given share of the match has been played."""
    table = {}
    for share in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9):
        now = rows[rows["progress"] >= share].drop_duplicates("match_id").index
        table[f"{share:.0%}"] = {
            name: float(((prob[now] > 0.5) == rows.loc[now, "p1_won"]).mean())
            for name, prob in predictions.items()
        }
    return pd.DataFrame(table)


def reliability(prob: pd.Series, rows: pd.DataFrame) -> pd.DataFrame:
    """Predicted against actual win rate in ten probability bands."""
    band = pd.cut(prob, np.linspace(0, 1, 11), include_lowest=True)
    w = rows["weight"]
    sums = (
        pd.DataFrame({"w": w, "p": prob * w, "y": rows["p1_won"] * w})
        .groupby(band, observed=True)
        .sum()
    )
    return pd.DataFrame({"predicted": sums["p"] / sums["w"], "actual": sums["y"] / sums["w"]})


def improvement(prob, baseline, rows: pd.DataFrame, repeats: int = 2000) -> list[float]:
    """95% range for the log loss gained over a baseline, resampling whole matches."""
    won = rows["p1_won"].to_numpy()
    gain = pd.Series(losses(baseline, won) - losses(prob, won))
    per_match = gain.groupby(rows["match_id"].to_numpy()).mean().to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(per_match), (repeats, len(per_match)))
    return np.percentile(per_match[draws].mean(axis=1), [2.5, 97.5]).tolist()


def main() -> None:
    model, rounds = fit(load_rows(["train"]))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)

    rows = load_rows(["calib"])
    predictions = {name: rows[column].astype(float) for name, column in BASELINES.items()}
    predictions["LightGBM"] = pd.Series(model.predict(rows[FEATURES]), index=rows.index)

    overall = pd.DataFrame({name: scores(p, rows) for name, p in predictions.items()}).T
    stages = accuracy_by_stage(predictions, rows)
    bands = reliability(predictions["LightGBM"], rows)
    gains = {
        name: improvement(predictions["LightGBM"], predictions[name], rows) for name in BASELINES
    }
    gain_share = pd.Series(model.feature_importance("gain"), FEATURES)
    gain_share = (gain_share / gain_share.sum()).sort_values(ascending=False)

    REPORTS.mkdir(exist_ok=True)
    report = {
        "evaluated_on": "2024 matches",
        "matches": int(rows["match_id"].nunique()),
        "trees": rounds,
        "overall": overall.to_dict("index"),
        "accuracy_by_share_of_match_played": stages.to_dict("index"),
        "log_loss_gain_over_baseline_95pct": gains,
        "reliability": bands.reset_index(drop=True).to_dict("records"),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{report['matches']} matches from 2024, {rounds} trees\n")
    print(overall.round(4).to_string(), "\n")
    print("Accuracy by share of match played\n" + stages.round(3).to_string(), "\n")
    print("LightGBM log loss gain, 95% range")
    for name, (low, high) in gains.items():
        print(f"  over {name:<13} {low:+.4f} to {high:+.4f}")
    print("\nReliability\n" + bands.round(3).to_string(), "\n")
    print("Share of gain\n" + gain_share.head(10).round(3).to_string())


if __name__ == "__main__":
    main()
