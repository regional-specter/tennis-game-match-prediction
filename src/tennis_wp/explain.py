"""Calibrated probabilities, the reasons behind them, and what-if targets.

Run this module to fit the calibration on the 2024 matches:
    uv run python -m tennis_wp.explain
"""

import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from tennis_wp.download import ROOT
from tennis_wp.features import FEATURES, RATES, combine_serve, live_markov
from tennis_wp.markov import match_win
from tennis_wp.train import MODEL_PATH, load_rows, reliability, scores

CALIBRATION_PATH = ROOT / "models" / "calibration.json"

# The steps that build up a prediction, in the order they are applied.
DRIVERS = ["score", "strength", "p1_serve", "p2_serve", "model"]

FEATURE_LABELS = {
    "markov_live": "Score + serve model",
    "markov_pre": "Score + pre-match strength",
    "elo_diff": "Elo difference",
    "sets_diff": "Sets ahead",
    "games_diff": "Games ahead in set",
    "points_diff": "Points ahead in game",
    "p1_serving": "Player 1 serving",
    "sets_played": "Sets played",
    "games_in_set": "Games played in set",
    "best_of": "Best of 3 or 5",
    "point_no": "Point number",
    "is_tiebreak": "In a tiebreak",
    "p1_first_in": "P1 first serves in",
    "p2_first_in": "P2 first serves in",
    "p1_first_won": "P1 first-serve points won",
    "p2_first_won": "P2 first-serve points won",
    "p1_second_won": "P1 second-serve points won",
    "p2_second_won": "P2 second-serve points won",
    "p1_break_chances": "P1 break points earned",
    "p2_break_chances": "P2 break points earned",
    "p1_breaks": "P1 breaks of serve",
    "p2_breaks": "P2 breaks of serve",
}

STAT_LABELS = {
    "first_in": "first serves in",
    "first_won": "first-serve points won",
    "second_won": "second-serve points won",
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_sigmoid(margin, won, weight) -> tuple[float, float]:
    """Find a, b so that sigmoid(a * margin + b) best fits the outcomes (Platt scaling).

    A straight line in log-odds keeps every SHAP value in proportion: they are simply
    multiplied by a.
    """
    margin, won, weight = (np.asarray(x, dtype=float) for x in (margin, won, weight))
    a, b = 1.0, 0.0
    for _ in range(100):  # Newton's method: two parameters, converges in a few steps
        p = sigmoid(a * margin + b)
        error, curve = weight * (p - won), weight * p * (1 - p)
        gradient = np.array([error @ margin, error.sum()])
        hessian = np.array([[curve @ margin**2, curve @ margin], [curve @ margin, curve.sum()]])
        step = np.linalg.solve(hessian, gradient)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)


@dataclass
class Predictor:
    booster: lgb.Booster
    a: float = 1.0
    b: float = 0.0

    @classmethod
    def load(cls) -> "Predictor":
        booster = lgb.Booster(model_file=str(MODEL_PATH))
        if not CALIBRATION_PATH.exists():
            raise FileNotFoundError("Run: uv run python -m tennis_wp.explain")
        calibration = json.loads(CALIBRATION_PATH.read_text())
        return cls(booster, calibration["a"], calibration["b"])

    def margin(self, rows: pd.DataFrame) -> np.ndarray:
        """Uncalibrated log-odds from the trees."""
        return self.booster.predict(rows[FEATURES], raw_score=True)

    def prob(self, rows: pd.DataFrame) -> np.ndarray:
        """Calibrated chance that player 1 wins."""
        return sigmoid(self.a * self.margin(rows) + self.b)

    def shap(self, rows: pd.DataFrame) -> pd.DataFrame:
        """SHAP values in calibrated log-odds, one column per feature."""
        contributions = self.booster.predict(rows[FEATURES], pred_contrib=True)
        return pd.DataFrame(self.a * contributions[:, :-1], columns=FEATURES, index=rows.index)


def drivers(rows: pd.DataFrame, state: pd.DataFrame, prob, p2_prematch_serve) -> pd.DataFrame:
    """Split (prob - 50%) into steps that add up exactly.

    Starting from a coin flip, each step adds one more piece of information:
    the score (equal players), pre-match strength, player 1's serving so far, player 2's
    serving so far, and finally whatever else the trees learned (break points, momentum
    in the score...). Each value is a change in player 1's probability.
    """
    p1_live = combine_serve(*(rows[f"p1_{r}"] for r in RATES))
    p1_only = match_win(state, p1_live, p2_prematch_serve)
    steps = np.column_stack(
        [
            np.full(len(rows), 0.5),
            rows["score_only"],
            rows["markov_pre"],
            p1_only,
            rows["markov_live"],
            prob,
        ]
    )
    return pd.DataFrame(np.diff(steps, axis=1), columns=DRIVERS, index=rows.index)


def what_if(
    predictor: Predictor, rows: pd.DataFrame, state: pd.DataFrame, side: int, stat: str, target
) -> np.ndarray:
    """Player 1's chance if one player's serve stat were `target` from here on.

    The score is held fixed. Everything that depends on the stat is recomputed:
    the stat itself and the live Markov chance built from it.
    """
    changed = rows.copy()
    changed[f"p{side}_{stat}"] = np.asarray(target, dtype="float32")
    changed["markov_live"] = live_markov(state, changed).astype("float32")
    return predictor.prob(changed)


def main() -> None:
    model = lgb.Booster(model_file=str(MODEL_PATH))
    rows = load_rows(["calib"])
    margin = model.predict(rows[FEATURES], raw_score=True)
    a, b = fit_sigmoid(margin, rows["p1_won"], rows["weight"])
    CALIBRATION_PATH.write_text(json.dumps({"a": a, "b": b, "fitted_on": "2024"}, indent=2))

    before, after = sigmoid(margin), sigmoid(a * margin + b)
    print(f"calibration: a = {a:.3f}, b = {b:+.3f}")
    print("Fitted and scored on the same 2024 matches, so this only shows the direction.")
    print(pd.DataFrame({"before": scores(before, rows), "after": scores(after, rows)}).round(4))
    table = reliability(pd.Series(before, index=rows.index), rows)
    table["after"] = reliability(pd.Series(after, index=rows.index), rows)["predicted"]
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
