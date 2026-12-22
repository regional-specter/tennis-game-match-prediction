import pandas as pd
import pytest

from tennis_wp.build_master import assign_split, join_results, parse_score, rebuild_set_scores
from tennis_wp.clean import (
    clean_points,
    clean_results,
    decode_rally,
    decode_serve,
    normalize_name,
)


def raw_point(match_id="m", pt=1, gm1=0, gm2=0, pts="0-0", first="4*", second="", winner=1):
    return {
        "match_id": match_id, "Pt": str(pt), "Set1": "0", "Set2": "0", "Gm1": str(gm1),
        "Gm2": str(gm2), "Pts": pts, "Svr": "1", "1st": first, "2nd": second,
        "PtWinner": str(winner),
    }  # fmt: skip


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("4*", "", (True, True, False)),  # ace
        ("c4*", "", (True, True, False)),  # ace after a let
        ("4f28f3w@", "", (True, False, False)),  # first serve in, rally error
        ("6b28f1*", "", (True, False, False)),  # rally winner is not an ace
        ("4n", "5f3w@", (False, False, False)),  # second serve in
        ("4n", "6*", (False, True, False)),  # second-serve ace
        ("4n", "6d", (False, False, True)),  # double fault
        ("S", "", (None, None, None)),  # uncharted
        ("4*", "5f3w@", (None, None, None)),  # contradictory
    ],
)
def test_decode_serve(first, second, expected):
    row = decode_serve(pd.Series([first]), pd.Series([second])).iloc[0]
    assert tuple(None if pd.isna(v) else bool(v) for v in row) == expected


def test_clean_points_sorts_and_drops_exact_duplicates():
    raw = pd.DataFrame([raw_point(pt=2, pts="15-0"), raw_point(pt=1), raw_point(pt=1)])
    assert clean_points(raw)["point_no"].tolist() == [1, 2]


def test_clean_points_drops_matches_with_conflicting_points():
    raw = pd.DataFrame([raw_point("bad", winner=1), raw_point("bad", winner=2), raw_point("good")])
    assert clean_points(raw)["match_id"].unique().tolist() == ["good"]


def test_whole_tiebreak_is_flagged_including_its_first_point():
    raw = pd.DataFrame(
        [
            raw_point(pt=1, gm1=5, gm2=6, pts="40-0"),
            raw_point(pt=2, gm1=6, gm2=6, pts="0-0"),
            raw_point(pt=3, gm1=6, gm2=6, pts="0-1"),
        ]
    )
    assert clean_points(raw)["is_tiebreak"].tolist() == [False, True, True]


def test_normalize_name_ignores_accents_hyphens_and_spaces():
    assert normalize_name("Félix Auger-Aliassime") == normalize_name("Felix Auger Aliassime")


def test_parse_score_is_from_player_one_side():
    assert parse_score("6-4 3-6 7-6(5)", p1_won=1) == ((6, 4), (3, 6), (7, 6))
    assert parse_score("6-4 3-6 7-6(5)", p1_won=0) == ((4, 6), (6, 3), (6, 7))


def test_rebuild_adds_the_final_game():
    points = clean_points(pd.DataFrame([raw_point(gm1=5, gm2=4, pts="40-0", winner=1)]))
    assert rebuild_set_scores(points)["m"] == ((6, 4),)


def test_split_boundaries():
    dates = pd.Series(pd.to_datetime(["2023-12-31", "2024-01-01", "2024-12-31", "2025-01-01"]))
    assert assign_split(dates).tolist() == ["train", "calib", "calib", "test"]


def test_join_uses_round_and_orients_the_label():
    base = {
        "tourney_id": "t", "tourney_name": "T", "tourney_level": "A", "tourney_date": 20240101,
        "surface": "Hard", "best_of": 3, "score": "6-4 6-4",
    }  # fmt: skip
    a, b = {"id": 1, "name": "Ann A"}, {"id": 2, "name": "Bob B"}

    def result(num, rnd, win, lose):
        sides = {"winner_id": win["id"], "winner_name": win["name"]}
        sides |= {"loser_id": lose["id"], "loser_name": lose["name"]}
        return base | sides | {"match_num": num, "round": rnd}

    results = clean_results(pd.DataFrame([result(1, "RR", a, b), result(2, "F", b, a)]))
    charted = pd.DataFrame(
        {
            "match_id": ["m"], "date": [pd.Timestamp("2024-01-07")], "round": ["F"],
            "charted_surface": ["Hard"], "p1_name": ["Ann A"], "p2_name": ["Bob B"],
        }
    )  # fmt: skip
    row = join_results(charted, results).iloc[0]
    assert (row["p1_won"], row["p1_atp_id"], row["p2_atp_id"]) == (0, 1, 2)


@pytest.mark.parametrize(
    ("first", "second", "server_won", "expected"),
    [
        ("4*", "", True, (1, "ace", None, None)),
        ("6#", "", True, (1, "service_winner", None, None)),
        ("4n", "6d", False, (None, "double_fault", None, None)),
        ("4f28f3w@", "", False, (3, "unforced_error", "forehand", "wide")),
        ("4b27b3*", "", True, (3, "winner", "backhand", None)),
        ("6f27f1*", "", False, (None, None, None, None)),  # winner by the loser: dropped
        ("4n", "5f2f1r2n#", True, (4, "forced_error", "forehand slice", "into the net")),
        ("S", "", True, (None, None, None, None)),
    ],
)
def test_decode_rally(first, second, server_won, expected):
    row = decode_rally(pd.Series([first]), pd.Series([second]), pd.Series([server_won])).iloc[0]
    got = tuple(None if pd.isna(row[c]) else row[c] for c in row.index[:4])
    assert got == expected
