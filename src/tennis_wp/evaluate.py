"""Score the finished model once on the held-out 2025+ matches.

Run this only when the model is final. Changing the model after looking at these
numbers turns the test set into another tuning set.
    uv run python -m tennis_wp.evaluate
"""

import json

import pandas as pd

from tennis_wp.explain import Predictor
from tennis_wp.train import BASELINES, REPORTS, accuracy_by_stage, load_rows, reliability, scores


def main() -> None:
    rows = load_rows(["test"])
    predictions = {name: rows[column].astype(float) for name, column in BASELINES.items()}
    predictions["LightGBM (calibrated)"] = pd.Series(Predictor.load().prob(rows), index=rows.index)

    overall = pd.DataFrame({name: scores(p, rows) for name, p in predictions.items()}).T
    stages = accuracy_by_stage(predictions, rows)
    bands = reliability(predictions["LightGBM (calibrated)"], rows)
    report = {
        "evaluated_on": "test split, 2025-01-01 onwards",
        "matches": int(rows["match_id"].nunique()),
        "overall": overall.to_dict("index"),
        "accuracy_by_share_of_match_played": stages.to_dict("index"),
        "reliability": bands.reset_index(drop=True).to_dict("records"),
    }
    (REPORTS / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['matches']} test matches\n")
    print(overall.round(4).to_string(), "\n")
    print(stages.round(3).to_string(), "\n")
    print(bands.round(3).to_string())


if __name__ == "__main__":
    main()
