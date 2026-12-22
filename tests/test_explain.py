import json

import numpy as np
import pandas as pd
import pytest

from tennis_wp.explain import CALIBRATION_PATH, fit_sigmoid, sigmoid
from tennis_wp.replay import INDEX_PATH, REPLAYS


def test_fit_sigmoid_recovers_known_values():
    rng = np.random.default_rng(0)
    margin = rng.normal(0, 2, 200_000)
    won = rng.random(margin.size) < sigmoid(0.8 * margin - 0.3)
    a, b = fit_sigmoid(margin, won, np.ones(margin.size))
    assert a == pytest.approx(0.8, abs=0.02)
    assert b == pytest.approx(-0.3, abs=0.02)


needs_replays = pytest.mark.skipif(
    not INDEX_PATH.exists() or not CALIBRATION_PATH.exists(),
    reason="run tennis_wp.explain and tennis_wp.replay first",
)


@pytest.fixture(scope="module")
def replays():
    index = json.loads(INDEX_PATH.read_text())
    return [json.loads((REPLAYS / f"{m['id']}.json").read_text()) for m in index[:40]]


@needs_replays
def test_drivers_add_up_to_the_prediction(replays):
    for replay in replays:
        for point in replay["points"]:
            total = 0.5 + sum(point["drivers"].values())
            assert total == pytest.approx(point["prob"], abs=0.001)


@needs_replays
def test_a_good_day_never_hurts(replays):
    gains = [w["gain"] for r in replays for p in r["points"] for w in p["what_if"]]
    assert gains and min(gains) >= 0
    targets = [
        (w["expected"], w["target"]) for r in replays for p in r["points"] for w in p["what_if"]
    ]
    assert all(target > expected for expected, target in targets)


@needs_replays
def test_replays_cover_every_point_and_match_the_result(replays):
    matches = pd.read_parquet(REPLAYS.parent / "matches.parquet").set_index("match_id")
    points = pd.read_parquet(REPLAYS.parent / "points.parquet", columns=["match_id"])
    for replay in replays:
        m = replay["match"]
        assert len(replay["points"]) == (points["match_id"] == m["id"]).sum()
        assert (m["winner"] == 1) == (matches.loc[m["id"], "p1_won"] == 1)
        assert [p["n"] for p in replay["points"]] == list(range(1, len(replay["points"]) + 1))


@needs_replays
def test_review_is_consistent(replays):
    for replay in replays:
        review, chances = replay["review"], [p["prob"] for p in replay["points"]]
        loser = review["loser"]
        assert loser != replay["match"]["winner"]
        own = chances if loser == 1 else [1 - c for c in chances]
        assert review["best_moment"]["chance"] == pytest.approx(max(own), abs=1e-4)
        assert all(g["swing"] <= 0 and g["end"] <= g["peak"] for g in review["turning_points"])
        for stat in review["stats"]:
            assert stat["needed"] is None or stat["needed"] >= stat["actual"] - 1e-9
            assert stat["good_day"] >= stat["actual"]
            if stat["stat"] != "first serves in":  # more first serves can hurt, see review.py
                assert stat["good_day_chance"] >= review["chance_given_stats"] - 1e-9


@needs_replays
def test_roland_garros_final_review():
    replay = json.loads(
        (REPLAYS / "20250608-M-Roland_Garros-F-Jannik_Sinner-Carlos_Alcaraz.json").read_text()
    )
    review = replay["review"]
    assert replay["match"]["players"][review["loser"] - 1] == "Jannik Sinner"
    # Three championship points at 5-3 in the fourth set, on Alcaraz's serve
    assert review["best_moment"]["chance"] > 0.98
    assert review["best_moment"]["context"].startswith("Sets 2-1, games 5-3")
