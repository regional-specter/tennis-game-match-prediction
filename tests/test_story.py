import json

import pandas as pd
import pytest

from tennis_wp.replay import INDEX_PATH, REPLAYS
from tennis_wp.story import chance_words, stakes, why

needs_replays = pytest.mark.skipif(not INDEX_PATH.exists(), reason="run tennis_wp.replay first")
NAMES = ("Jannik Sinner", "Carlos Alcaraz")


def state(**changes):
    row = {
        "p1_sets": 0, "p2_sets": 0, "p1_games": 0, "p2_games": 0, "game_score": "0-0",
        "server": 1, "is_tiebreak": False,
    } | changes  # fmt: skip
    return pd.DataFrame([row])


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, (0, None)),
        ({"game_score": "30-40"}, (2, "break point")),
        ({"game_score": "40-AD"}, (2, "break point")),
        ({"game_score": "40-15"}, (0, None)),  # plain game point: not shown
        ({"p1_games": 5, "p2_games": 3, "game_score": "40-0"}, (1, "set point")),
        (
            {"p1_games": 6, "p2_games": 6, "game_score": "6-5", "is_tiebreak": True},
            (1, "set point"),
        ),
        (
            {"p1_sets": 2, "p1_games": 5, "p2_games": 3, "game_score": "40-0"},
            (1, "championship point"),
        ),
        ({"p1_games": 5, "p2_games": 5, "game_score": "40-0"}, (0, None)),  # 6-5 is not a set
    ],
)
def test_stakes(changes, expected):
    got = stakes(state(**changes), best_of=5, code="1", final=True).iloc[0]
    assert (got["holder"], got["label"] if isinstance(got["label"], str) else None) == expected


def test_ten_point_final_set_tiebreak():
    deciding = {"p1_sets": 2, "p2_sets": 2, "p1_games": 6, "p2_games": 6, "is_tiebreak": True}
    seven = stakes(state(**deciding, game_score="6-3"), 5, "A", final=False).iloc[0]
    nine = stakes(state(**deciding, game_score="9-3"), 5, "A", final=False).iloc[0]
    assert seven["holder"] == 0
    assert (nine["holder"], nine["label"]) == (1, "match point")


def test_chance_words():
    assert chance_words(0.5, NAMES)[0] == "Too close to call"
    assert chance_words(0.86, NAMES) == ("Sinner big favourite", "about 9 in 10")
    assert chance_words(0.3, NAMES)[0] == "Alcaraz favourite"


def test_why_joins_opposing_reasons_with_but():
    text = why({"score": 0.2, "strength": -0.05, "p1_serve": 0, "p2_serve": 0, "model": 0}, NAMES)
    assert text == "Sinner is ahead on the scoreboard, but Alcaraz came in as the stronger player."
    assert why(dict.fromkeys(["score", "strength"], 0.0), NAMES) == "Nothing separates them yet."


@pytest.fixture(scope="module")
def replays():
    index = json.loads(INDEX_PATH.read_text())
    return [json.loads((REPLAYS / f"{m['id']}.json").read_text()) for m in index]


@needs_replays
def test_every_match_ends_on_the_winners_match_point(replays):
    for replay in replays:
        last = replay["points"][-1]["story"]
        if last["stakes"] == "Deciding point":  # no-ad: both players have match point
            continue
        assert last["stakes_holder"] == replay["match"]["winner"], replay["match"]["id"]
        assert "match point" in last["stakes"].lower() or "championship" in last["stakes"].lower()


@needs_replays
def test_story_sentences_are_complete(replays):
    for replay in replays[:60]:
        for point in replay["points"]:
            story = point["story"]
            for key in ("headline", "result", "why"):
                assert story[key] and "nan" not in story[key].lower()


@needs_replays
def test_coach_report_counts_add_up(replays):
    for replay in replays:
        for change in replay["report"]["changes"]:
            assert change["extra"] > 0
            assert 0 < change["share"] <= 1
