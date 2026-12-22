"""Checks on the built dataset. Skipped until build_master has been run."""

import pandas as pd
import pytest

from tennis_wp.build_master import PROCESSED, parse_score, rebuild_set_scores

pytestmark = pytest.mark.skipif(
    not (PROCESSED / "points.parquet").exists(), reason="run tennis_wp.build_master first"
)


@pytest.fixture(scope="module")
def matches():
    return pd.read_parquet(PROCESSED / "matches.parquet")


@pytest.fixture(scope="module")
def points():
    return pd.read_parquet(PROCESSED / "points.parquet")


def test_keys_are_unique_and_tables_line_up(matches, points):
    assert matches["match_id"].is_unique
    assert not matches.duplicated(["tourney_id", "match_num"]).any()
    assert not points.duplicated(["match_id", "point_no"]).any()
    assert set(matches["match_id"]) == set(points["match_id"])


def test_points_are_consecutive(points):
    step = points.groupby("match_id")["point_no"].diff().dropna()
    assert (step == 1).all()


def test_only_serve_columns_have_nulls(matches, points):
    assert not matches.isna().any().any()
    nullable = ["first_serve_in", "is_ace", "is_double_fault", "rally_shots", "point_end"]
    nullable += ["last_shot", "error_type", "last_hit_by_server"]
    assert not points.drop(columns=nullable).isna().any().any()


def test_points_reproduce_the_official_score(matches, points):
    rebuilt = matches["match_id"].map(rebuild_set_scores(points)).tolist()
    assert rebuilt == [parse_score(s, w) for s, w in zip(matches["score"], matches["p1_won"])]


def test_match_winner_won_the_last_point(matches, points):
    last = points.drop_duplicates("match_id", keep="last").set_index("match_id")["p1_won_point"]
    assert (matches["match_id"].map(last) == matches["p1_won"]).all()


def test_score_is_recorded_before_the_point(points):
    first = points.drop_duplicates("match_id")
    assert (first["game_score"] == "0-0").all()
    assert (first[["p1_sets", "p2_sets", "p1_games", "p2_games"]] == 0).all().all()


def test_splits_do_not_overlap_in_time(matches):
    span = matches.groupby("split")["date"].agg(["min", "max"])
    assert span.loc["train", "max"] < span.loc["calib", "min"]
    assert span.loc["calib", "max"] < span.loc["test", "min"]


def test_size_has_not_drifted(matches, points):
    assert len(matches) == 7_065
    assert len(points) == 1_225_287


def test_best_of_fits_the_score(matches, points):
    assert matches["best_of"].isin([3, 5]).all()
    needed = points["match_id"].map(matches.set_index("match_id")["best_of"]) // 2 + 1
    assert (points[["p1_sets", "p2_sets"]].max(axis=1) < needed).all()
