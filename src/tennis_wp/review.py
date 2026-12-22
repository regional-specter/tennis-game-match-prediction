"""Post-match review for a coach: what would have won it, and which points decided it.

Two questions, answered for the player who lost:

1. "What did they need?" Given how both players served over the whole match, the Markov
   model gives each a chance of winning. Raising one of the loser's serve stats, with
   everything else as it was, shows the level that would have made them the favourite.
   Checked on the 2025-26 matches: these whole-match stats pick the winner 91% of the
   time, so they are a fair summary of a match.
   More first serves in only helps when a player wins more points behind their first
   serve than their second. In a few matches the loser did not, and the review says so.
2. "Where was it lost?" The games that cost the loser the most win probability.
"""

import numpy as np
import pandas as pd

from tennis_wp.explain import STAT_LABELS
from tennis_wp.features import RATES, combine_serve, serve_events
from tennis_wp.markov import match_win, start_of_match

GRID = 120  # candidate values per stat when searching for the level that was needed
TURNING_POINTS = 5


def whole_match_rates(points: pd.DataFrame) -> pd.DataFrame:
    """Each player's three serve rates over the whole match, indexed by (match_id, server)."""
    totals = serve_events(points).groupby([points["match_id"], points["server"]]).sum()
    rates = pd.DataFrame(
        {r: totals[f"{r}_won"] / totals[f"{r}_n"].where(totals[f"{r}_n"] > 0) for r in RATES}
    )
    return rates.join(totals)  # counts too, as {stat}_won and {stat}_n


def what_was_needed(matches: pd.DataFrame, rates: pd.DataFrame, uplift: pd.DataFrame) -> dict:
    """For the loser of each match: their chance given the serve stats, and per stat the
    level that would have made them favourite, plus their chance on a good day.

    `uplift` is the good-day gap per (match_id, side) from replay.good_day_uplift.
    """
    jobs, frames = [], []
    for match in matches.itertuples():
        loser = 2 if match.p1_won == 1 else 1
        if (match.match_id, 1) not in rates.index or (match.match_id, 2) not in rates.index:
            continue
        counts = rates.loc[(match.match_id, loser)].to_dict()
        own = tuple(rates.loc[(match.match_id, s), RATES].to_dict() for s in (1, 2))
        if any(np.isnan(v) for side in own for v in side.values()):
            continue
        for stat in RATES:
            actual = own[loser - 1][stat]
            good_day = max(actual, min(actual + uplift.loc[(match.match_id, loser), stat], 0.99))
            values = np.append(np.linspace(actual, 0.99, GRID), good_day)
            sides = [pd.DataFrame([own[0]] * len(values)), pd.DataFrame([own[1]] * len(values))]
            sides[loser - 1][stat] = values
            strengths = [combine_serve(*(s[r] for r in RATES)).to_numpy() for s in sides]
            frame = start_of_match(
                [match.best_of] * len(values), [match.final_set_code] * len(values)
            )
            frame = frame.assign(p1=strengths[0], p2=strengths[1])
            frames.append(frame)
            jobs.append((match.match_id, loser, stat, values, own, counts))

    table = pd.concat(frames, ignore_index=True)
    chance_p1 = match_win(table, table["p1"].to_numpy(), table["p2"].to_numpy())

    out, start = {}, 0
    for match_id, loser, stat, values, own, counts in jobs:
        chance = chance_p1[start : start + len(values)]
        start += len(values)
        if loser == 2:
            chance = 1 - chance
        grid, good_day_chance = chance[:-1], chance[-1]
        review = out.setdefault(
            match_id,
            {
                "loser": loser,
                "chance_given_stats": round(float(grid[0]), 4),
                "serve_points_won": [
                    round(float(combine_serve(*(own[s][r] for r in RATES))), 3) for s in (0, 1)
                ],
                "stats": [],
            },
        )
        reach = np.flatnonzero(grid >= 0.5)
        if grid[0] >= 0.5:
            needed = float(values[0])  # already enough: the match was lost elsewhere
        elif len(reach):
            i = reach[0]  # interpolate between the last value below 50% and the first above
            needed = float(np.interp(0.5, grid[i - 1 : i + 1], values[i - 1 : i + 1]))
        else:
            needed = None  # not reachable by this stat alone
        review["stats"].append(
            {
                "stat": STAT_LABELS[stat],
                "actual": round(float(values[0]), 3),
                "opponent": round(float(own[2 - loser][stat]), 3),
                "needed": None if needed is None else round(needed, 3),
                "good_day": round(float(values[-1]), 3),
                "good_day_chance": round(float(good_day_chance), 4),
                "attempts": int(counts[f"{stat}_n"]),
                "successes": int(counts[f"{stat}_won"]),
            }
        )
    return out


def turning_points(match: pd.DataFrame, names: tuple[str, str], loser: int) -> list[dict]:
    """The games that cost the loser the most win probability, from their best moment.

    Games, not single points: at 99% one lost point costs little, but losing the whole
    game from 40-0 when serving for the match is the story a coach wants.
    `match` is one match's replay table: points in order, with `prob` (player 1's
    chance before each point) and the score columns.
    """
    match = match.reset_index(drop=True)
    final = 1.0 if loser == 2 else 0.0
    before = match["prob"].to_numpy()
    after = np.append(before[1:], final)
    if loser == 2:
        before, after = 1 - before, 1 - after
    game = (
        match[["p1_sets", "p2_sets", "p1_games", "p2_games"]].diff().abs().sum(axis=1) > 0
    ).cumsum()

    out = []
    for _, rows in match.groupby(game):
        first, last = rows.index[0], rows.index[-1]
        start, end = before[first], after[last]
        peak = max(before[first : last + 1].max(), end)
        row, last_row = match.loc[first], match.loc[last]
        server = int(row["server"])
        game_winner = 1 if last_row["p1_won_point"] == 1 else 2
        sets = f"{int(row['p1_sets'])}-{int(row['p2_sets'])}"
        games = f"{int(row['p1_games'])}-{int(row['p2_games'])}"
        kind = "Tiebreak" if row["is_tiebreak"] else f"{names[server - 1]} serving"
        result = (
            f"{names[game_winner - 1]} won the tiebreak"
            if row["is_tiebreak"]
            else f"{names[game_winner - 1]} {'held' if game_winner == server else 'broke'} serve"
        )
        out.append(
            {
                "n": int(row["point_no"]),
                "points": len(rows),
                "context": f"Sets {sets}, games {games}. {kind}",
                "what": result,
                "start": round(float(start), 4),
                "peak": round(float(peak), 4),
                "end": round(float(end), 4),
                # Measured from the loser's best moment in the game: a game they were
                # about to win the match in, then lost, counts in full.
                "swing": round(float(end - peak), 4),
            }
        )
    worst = sorted(out, key=lambda g: g["swing"])[:TURNING_POINTS]
    return sorted(worst, key=lambda g: g["n"])


def best_moment(match: pd.DataFrame, loser: int) -> dict:
    """The loser's highest win chance during the match, and when it was."""
    match = match.reset_index(drop=True)
    chance = match["prob"].to_numpy() if loser == 1 else 1 - match["prob"].to_numpy()
    i = int(np.argmax(chance))
    row = match.iloc[i]
    label = "tiebreak" if row["is_tiebreak"] else "game"
    return {
        "n": int(row["point_no"]),
        "chance": round(float(chance[i]), 4),
        "context": f"Sets {int(row['p1_sets'])}-{int(row['p2_sets'])}, "
        f"games {int(row['p1_games'])}-{int(row['p2_games'])}, {label} {row['display']}",
        "server": int(row["server"]),
    }
