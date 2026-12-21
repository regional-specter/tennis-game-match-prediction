"""Change the future and check that no earlier feature moves."""

import numpy as np
import pandas as pd
import pytest

from tennis_wp import features as ft
from tennis_wp.build_master import INTERIM, PROCESSED
from tennis_wp.elo import add_elo

pytestmark = pytest.mark.skipif(
    not (PROCESSED / "features.parquet").exists(), reason="run tennis_wp.features first"
)


@pytest.fixture(scope="module")
def data():
    matches = pd.read_parquet(PROCESSED / "matches.parquet")
    points = pd.read_parquet(PROCESSED / "points.parquet")
    elo = pd.read_parquet(INTERIM / "atp_elo.parquet")
    return matches, points, elo


@pytest.fixture(scope="module")
def prepared():
    return pd.read_parquet(PROCESSED / "prematch.parquet")


@pytest.mark.parametrize("cut", [1, 40, 90])
def test_current_and_future_points_do_not_reach_features(data, prepared, cut):
    matches, points, _ = data
    some = matches["match_id"].sample(25, random_state=1)
    points = points[points["match_id"].isin(some)].reset_index(drop=True)
    changed = points.copy()
    future = changed["point_no"] >= cut
    changed.loc[future, "p1_won_point"] = 1 - changed.loc[future, "p1_won_point"]
    for column in ["first_serve_in", "is_ace", "is_double_fault"]:
        changed.loc[future, column] = ~changed.loc[future, column]

    visible = points["point_no"] <= cut
    before = ft.build_features(points, prepared)[visible]
    after = ft.build_features(changed, prepared)[visible]
    pd.testing.assert_frame_equal(before, after)

    # And the test can fail: later rows must notice the change.
    assert not ft.build_features(changed, prepared).equals(ft.build_features(points, prepared))


def test_features_do_not_need_later_points(data, prepared):
    matches, points, _ = data
    points = points[points["match_id"].isin(matches["match_id"].tail(25))]
    full = ft.build_features(points, prepared)
    cut = ft.build_features(points[points["point_no"] <= 50], prepared)
    first = full[full["point_no"] <= 50].reset_index(drop=True)
    pd.testing.assert_frame_equal(first, cut)


def test_match_result_does_not_reach_prematch_values(data):
    matches, points, elo = data
    averages, history = ft.surface_averages(points, matches), ft.player_history(points, matches)
    usual = ft.prepare_matches(matches, elo, averages, history)
    flipped = matches.assign(p1_won=1 - matches["p1_won"], score="unknown")
    pd.testing.assert_frame_equal(
        usual.drop(columns=["p1_won", "score"]),
        ft.prepare_matches(flipped, elo, averages, history).drop(columns=["p1_won", "score"]),
    )


def test_player_history_only_uses_earlier_dates(data):
    matches, points, _ = data
    day = pd.Timestamp("2020-01-20")
    earlier = matches[matches["date"] <= day]["match_id"]
    all_history = ft.player_history(points, matches)
    only_past = ft.player_history(
        points[points["match_id"].isin(earlier)], matches[matches["match_id"].isin(earlier)]
    )
    pd.testing.assert_frame_equal(all_history.loc[only_past.index], only_past)


def test_surface_averages_ignore_later_splits(data):
    matches, points, _ = data
    train = matches[matches["split"] == "train"]
    only_train = ft.surface_averages(points[points["match_id"].isin(train["match_id"])], train)
    pd.testing.assert_frame_equal(ft.surface_averages(points, matches), only_train)


def test_elo_is_recorded_before_the_match():
    rated = add_elo(pd.DataFrame({"winner_id": [1, 1], "loser_id": [2, 2]}))
    assert rated["winner_elo"].tolist() == [1500, 1516]
    assert rated["loser_elo"].tolist() == [1500, 1484]


def test_live_chance_starts_at_elo(prepared):
    features = pd.read_parquet(PROCESSED / "features.parquet")
    first = features.drop_duplicates("match_id")
    np.testing.assert_allclose(first["markov_live"], first["elo_prob"], atol=0.001)
