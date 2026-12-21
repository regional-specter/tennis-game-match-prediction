import numpy as np
import pandas as pd
import pytest

from tennis_wp.markov import (
    FORMATS,
    game_win,
    match_win,
    serve_strength_from_prob,
    set_table,
    start_of_match,
)


def state(**changes):
    row = start_of_match([3], ["1"]).iloc[0].to_dict() | changes
    return pd.DataFrame([row])


@pytest.mark.parametrize(
    ("score", "expected"), [((0, 0), 0.813), ((3, 0), 0.989), ((0, 3), 0.199), ((2, 3), 0.486)]
)
def test_game_win_known_values(score, expected):
    assert game_win(0.64, *score) == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("best_of", [3, 5])
@pytest.mark.parametrize("code", ["1", *FORMATS])
def test_even_match_is_a_coin_flip(best_of, code):
    assert match_win(start_of_match([best_of], [code]), 0.64, 0.64)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("code", ["1", *FORMATS])
def test_set_chance_does_not_depend_on_first_server(code):
    for fmt in FORMATS.get(code, FORMATS["0"][:1]):
        table = set_table(np.array([0.70]), np.array([0.58]), fmt, no_ad=code == "N")
        assert table[0, 0, 0, 0] == pytest.approx(table[0, 0, 1, 0])


def test_match_point_beats_facing_match_point():
    score = {"p1_sets": 1, "p1_games": 5, "p2_games": 0}
    ahead = match_win(state(**score, game_score="40-0"), 0.64, 0.64)[0]
    assert ahead > 0.999
    behind = {"p2_sets": 1, "p1_games": 0, "p2_games": 5, "server": 2, "game_score": "40-0"}
    assert match_win(state(**behind), 0.64, 0.64)[0] == pytest.approx(1 - ahead)


@pytest.mark.parametrize(
    "now",
    [
        {},
        {"p1_games": 5, "p2_games": 6, "game_score": "30-40"},
        {"p1_games": 6, "p2_games": 6, "game_score": "0-0", "is_tiebreak": True},
        {"p1_games": 6, "p2_games": 6, "game_score": "9-8", "is_tiebreak": True, "server": 2},
        {"p1_games": 6, "p2_games": 6, "game_score": "14-15", "is_tiebreak": True},
        {"p1_sets": 1, "p2_sets": 1, "p1_games": 14, "p2_games": 13, "final_set_code": "0"},
        {"p1_sets": 1, "p2_sets": 1, "p1_games": 11, "p2_games": 12, "final_set_code": "T"},
    ],
)
def test_matches_simulation(now):
    """Play the match out point by point with separate, simple scoring code."""
    p1, p2 = 0.66, 0.61
    s = state(**now).iloc[0]
    rng = np.random.default_rng(0)
    points = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}

    def play():
        sets, games = [s.p1_sets, s.p2_sets], [s.p1_games, s.p2_games]
        server, tiebreak = s.server - 1, s.is_tiebreak
        own, other = (points.get(x) if not tiebreak else int(x) for x in s.game_score.split("-"))
        pts = [own, other] if server == 0 else [other, own]
        tiebreak_starter = None
        if tiebreak:
            swaps = (sum(pts) + 1) // 2
            tiebreak_starter = server if swaps % 2 == 0 else 1 - server
        while True:
            p = p1 if server == 0 else 1 - p2
            pts[0 if rng.random() < p else 1] += 1
            target = 7 if tiebreak else 4
            if tiebreak and sum(pts) % 2 == 1:
                server = 1 - server
            if max(pts) < target or abs(pts[0] - pts[1]) < 2:
                continue
            games[0 if pts[0] > pts[1] else 1] += 1
            server = 1 - (tiebreak_starter if tiebreak else server)
            pts = [0, 0]
            won = tiebreak or (max(games) >= 6 and abs(games[0] - games[1]) >= 2)
            tiebreak = False
            if won:
                sets[0 if games[0] > games[1] else 1] += 1
                games = [0, 0]
                if max(sets) == 2:
                    return sets[0] == 2
            deciding = sets == [1, 1]
            at = {"0": None, "T": 12}.get(s.final_set_code, 6) if deciding else 6
            if at is not None and games == [at, at]:
                tiebreak, tiebreak_starter = True, server

    simulated = np.mean([play() for _ in range(4000)])
    assert match_win(state(**now), p1, p2)[0] == pytest.approx(simulated, abs=0.03)


def test_better_serving_always_helps():
    chances = match_win(start_of_match([5] * 9, "A"), np.linspace(0.5, 0.8, 9), 0.64)
    assert (np.diff(chances) > 0).all()


def test_serve_strength_reproduces_the_given_probability():
    prob = np.array([0.1, 0.5, 0.83])
    best_of, code = np.array([3, 5, 5]), np.array(["1", "0", "A"])
    p1, p2 = serve_strength_from_prob(prob, 0.64, best_of, code)
    assert match_win(start_of_match(best_of, code), p1, p2) == pytest.approx(prob, abs=1e-3)
