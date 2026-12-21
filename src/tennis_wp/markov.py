"""Win probability from the live score and each player's serve strength.

Assumes every point is independent: the server wins it with a fixed chance. From any
score only two things can happen next, so the chance of winning is the average of the
two futures, weighted by how likely each one is. This is applied in layers:
point -> game (or tiebreak) -> set -> match.

All probabilities are for player 1 and may be numpy arrays, one entry per row.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

GAME_POINTS = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}
CHUNK = 25_000  # rows per batch, to keep memory low


class SetFormat(NamedTuple):
    games: int = 6  # games needed to win a set
    tiebreak_at: int | None = 6  # None: play on until two games clear
    tiebreak_points: int = 7


STANDARD = SetFormat()
ADVANTAGE = SetFormat(tiebreak_at=None)

# final_set_code -> (format of normal sets, format of the deciding set).
# Codes not listed (a handful of matches) are treated as standard.
FORMATS = {
    "0": (STANDARD, ADVANTAGE),
    "A": (STANDARD, SetFormat(tiebreak_points=10)),
    "T": (STANDARD, SetFormat(tiebreak_at=12)),
    "N": (SetFormat(games=4, tiebreak_at=3),) * 2,
    "V": (ADVANTAGE, ADVANTAGE),
    "W": (SetFormat(tiebreak_at=8),) * 2,
}


def game_win(p, a: int = 0, b: int = 0, no_ad: bool = False):
    """Chance the server wins the game with a points to the returner's b."""
    if a >= 3 and b >= 3:
        # Deuce can go on forever, so use the closed-form answer.
        deuce = p if no_ad else p**2 / (p**2 + (1 - p) ** 2)
        if a == b:
            return deuce
        return p + (1 - p) * deuce if a > b else p * deuce
    if a == 4:
        return np.ones_like(p)
    if b == 4:
        return np.zeros_like(p)
    return p * game_win(p, a + 1, b, no_ad) + (1 - p) * game_win(p, a, b + 1, no_ad)


def two_clear(win_serving, win_returning):
    """Chance of getting two clear from level, when each side serves once per pair."""
    win_both = win_serving * win_returning
    lose_both = (1 - win_serving) * (1 - win_returning)
    return win_both / (win_both + lose_both)


def race_table(win_serving, win_returning, target: int, level_at: int, level_value, switch_every):
    """Chance player 1 wins a race to `target`, two clear, from every score.

    Used for sets (counting games) and tiebreaks (counting points). Returns an array
    indexed [p1 score, p2 score, server (0 = player 1), row]. `level_value` is the chance
    from `level_at`-all, by server. `switch_every` says if serve changes after a total.
    """
    size = level_at + 2
    table = np.full((size, size, 2, len(win_serving)), np.nan)
    for i in reversed(range(size)):
        for j in reversed(range(size)):
            if max(i, j) > level_at or (max(i, j) >= target and abs(i - j) >= 2):
                table[i, j] = float(i > j)
            elif i == j == level_at:
                table[i, j, 0], table[i, j, 1] = level_value
            else:
                switch = switch_every(i + j + 1)
                for server, win in enumerate((win_serving, win_returning)):
                    after = 1 - server if switch else server
                    table[i, j, server] = (
                        win * table[i + 1, j, after] + (1 - win) * table[i, j + 1, after]
                    )
    return table


def tiebreak_table(p1, p2, points: int):
    level = two_clear(p1, 1 - p2)
    # One serve for the first player, then two each: serve changes after odd totals.
    return race_table(p1, 1 - p2, points, points - 1, (level, level), lambda n: n % 2 == 1)


def set_table(p1, p2, fmt: SetFormat, no_ad: bool):
    hold1, hold2 = game_win(p1, no_ad=no_ad), game_win(p2, no_ad=no_ad)
    if fmt.tiebreak_at is None:
        level_at, level = fmt.games, (two_clear(hold1, 1 - hold2),) * 2
    else:
        level_at = fmt.tiebreak_at
        start = tiebreak_table(p1, p2, fmt.tiebreak_points)[0, 0]
        level = (start[0], start[1])
    return race_table(hold1, 1 - hold2, fmt.games, level_at, level, lambda n: True)


def fold(i, j, level_at: int):
    """Map long scores to an equivalent short one: 14-13 is the same as 6-5."""
    extra = np.maximum(np.minimum(i, j) - (level_at - 1), 0)
    return i - extra, j - extra


def match_table(normal, final, needed: int) -> dict:
    """Chance player 1 wins the match from every set score."""
    table = {(needed, s): np.ones_like(normal) for s in range(needed)}
    table |= {(s, needed): np.zeros_like(normal) for s in range(needed)}
    for a in reversed(range(needed)):
        for b in reversed(range(needed)):
            q = final if a == b == needed - 1 else normal
            table[a, b] = q * table[a + 1, b] + (1 - q) * table[a, b + 1]
    return table


def split_game_score(game_score: pd.Series, is_tiebreak) -> tuple[np.ndarray, np.ndarray]:
    """'30-15' (server first) to point counts (2, 1). Tiebreak scores stay as they are.

    is_tiebreak matters: "15-14" can be a long tiebreak, where 15 really means 15.
    """
    keys = pd.MultiIndex.from_arrays([game_score, np.asarray(is_tiebreak, dtype=bool)])
    codes, levels = pd.factorize(keys)
    counts = [
        [int(x) if tiebreak else GAME_POINTS[x] for x in score.split("-")]
        for score, tiebreak in levels
    ]
    server, returner = np.array(counts, dtype=int)[codes].T
    return server, returner


def _set_win_now(state: pd.DataFrame, p1, p2, table, fmt: SetFormat, no_ad: bool):
    """Chance player 1 wins the current set, including the current game's score."""
    rows = np.arange(len(state))
    p1_serves = state["server"].to_numpy() == 1
    server = np.where(p1_serves, 0, 1)
    own, other = state["_server_pts"].to_numpy(), state["_returner_pts"].to_numpy()
    tiebreak = state["is_tiebreak"].to_numpy()

    g1, g2 = state["p1_games"].to_numpy(dtype=int), state["p2_games"].to_numpy(dtype=int)
    if fmt.tiebreak_at is None:
        g1, g2 = fold(g1, g2, fmt.games)
    top = table.shape[0] - 1
    g1, g2 = np.minimum(g1, top - 1), np.minimum(g2, top - 1)

    p_server = np.where(p1_serves, p1, p2)
    server_wins = np.empty(len(state))
    codes = own * 10 + other
    for code in np.unique(codes[~tiebreak]):
        pick = (codes == code) & ~tiebreak
        server_wins[pick] = game_win(p_server[pick], code // 10, code % 10, no_ad)
    p1_wins_game = np.where(p1_serves, server_wins, 1 - server_wins)
    result = (
        p1_wins_game * table[g1 + 1, g2, 1 - server, rows]
        + (1 - p1_wins_game) * table[g1, g2 + 1, 1 - server, rows]
    )

    if tiebreak.any():
        t1, t2 = np.where(p1_serves, own, other), np.where(p1_serves, other, own)
        t1, t2 = fold(t1[tiebreak], t2[tiebreak], fmt.tiebreak_points - 1)
        points = tiebreak_table(p1[tiebreak], p2[tiebreak], fmt.tiebreak_points)
        result[tiebreak] = points[t1, t2, server[tiebreak], np.arange(len(t1))]
    return result


def match_win(state: pd.DataFrame, p1_serve, p2_serve) -> np.ndarray:
    """Chance player 1 wins the match, for each row of `state`.

    `state` needs the score columns of points.parquet plus best_of and final_set_code.
    p1_serve and p2_serve are each player's chance of winning a point on serve.
    """
    p1 = np.broadcast_to(np.asarray(p1_serve, dtype=float), len(state))
    p2 = np.broadcast_to(np.asarray(p2_serve, dtype=float), len(state))
    server_pts, returner_pts = split_game_score(state["game_score"], state["is_tiebreak"])
    state = state.reset_index(drop=True).assign(_server_pts=server_pts, _returner_pts=returner_pts)

    out = np.empty(len(state))
    keys = ["best_of", "final_set_code", "p1_sets", "p2_sets"]
    for (best_of, code, a, b), index in state.groupby(keys).indices.items():
        normal_fmt, final_fmt = FORMATS.get(code, (STANDARD, STANDARD))
        needed, no_ad = best_of // 2 + 1, code == "N"
        deciding = a == b == needed - 1
        for start in range(0, len(index), CHUNK):
            pick = index[start : start + CHUNK]
            q1, q2 = p1[pick], p2[pick]
            normal = set_table(q1, q2, normal_fmt, no_ad)
            final = normal if final_fmt == normal_fmt else set_table(q1, q2, final_fmt, no_ad)
            # The chance of winning a set does not depend on who serves first in it.
            sets = match_table(normal[0, 0, 0], final[0, 0, 0], needed)
            table, fmt = (final, final_fmt) if deciding else (normal, normal_fmt)
            q = _set_win_now(state.iloc[pick], q1, q2, table, fmt, no_ad)
            out[pick] = q * sets[a + 1, b] + (1 - q) * sets[a, b + 1]
    return out


def start_of_match(best_of, final_set_code) -> pd.DataFrame:
    """The 0-0 state, one row per match."""
    state = pd.DataFrame({"best_of": best_of, "final_set_code": final_set_code})
    zero = dict.fromkeys(["p1_sets", "p2_sets", "p1_games", "p2_games"], 0)
    return state.assign(**zero, game_score="0-0", server=1, is_tiebreak=False)


def serve_strength_from_prob(prob, average_serve, best_of, final_set_code):
    """Serve strengths for which the model gives player 1 exactly `prob` at 0-0.

    Both players start from the surface's average serve; the better one is moved up and
    the other down by the same amount.
    """
    given = pd.DataFrame(
        {
            "prob": np.asarray(prob, dtype=float),
            "average": np.asarray(average_serve, dtype=float),
            "best_of": np.asarray(best_of),
            "final_set_code": np.asarray(final_set_code),
        }
    )
    gaps = np.linspace(-0.3, 0.3, 601)
    shift = np.empty(len(given))
    keys = ["average", "best_of", "final_set_code"]
    for (average, sets, code), index in given.groupby(keys).indices.items():
        start = start_of_match([sets] * len(gaps), code)
        up, down = (np.clip(average + s * gaps, 0.01, 0.99) for s in (1, -1))
        shift[index] = np.interp(given["prob"].to_numpy()[index], match_win(start, up, down), gaps)
    average = given["average"].to_numpy()
    return average + shift, average - shift
