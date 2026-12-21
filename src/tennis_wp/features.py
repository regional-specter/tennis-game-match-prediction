"""One row of features per point, using only what was known before that point.

Three kinds of information go in:
- before the match: Elo, and each player's serve stats in earlier charted matches
- the live score
- serve and break-point stats so far in this match, pulled toward the pre-match
  expectation while there is little evidence
"""

import numpy as np
import pandas as pd

from tennis_wp.build_master import INTERIM, PROCESSED
from tennis_wp.elo import expected
from tennis_wp.markov import match_win, serve_strength_from_prob, split_game_score

RATES = ["first_in", "first_won", "second_won"]

# How many serve points of expectation to mix in. Larger = slower to react.
HISTORY_WEIGHT = 200
MATCH_WEIGHT = 100

FEATURES = [
    "markov_live", "markov_pre", "elo_diff",
    "sets_diff", "games_diff", "points_diff", "p1_serving", "sets_played", "games_in_set",
    "best_of", "point_no", "is_tiebreak",
    "p1_first_in", "p2_first_in", "p1_first_won", "p2_first_won",
    "p1_second_won", "p2_second_won",
    "p1_break_chances", "p2_break_chances", "p1_breaks", "p2_breaks",
]  # fmt: skip

# +1: raising it may never lower player 1's chance. -1: may never raise it.
MONOTONE = {
    "markov_live": 1, "markov_pre": 1, "elo_diff": 1, "sets_diff": 1, "games_diff": 1,
    "p1_first_in": 1, "p2_first_in": -1, "p1_first_won": 1, "p2_first_won": -1,
    "p1_second_won": 1, "p2_second_won": -1,
}  # fmt: skip


def shrink(won, played, prior, weight):
    """A success rate that starts at `prior` and moves with evidence."""
    return (won + weight * prior) / (played + weight)


def combine_serve(first_in, first_won, second_won):
    """Chance of winning a serve point, from its three parts."""
    return first_in * first_won + (1 - first_in) * second_won


def serve_events(points: pd.DataFrame) -> pd.DataFrame:
    """Per point and server: numerators and denominators of the three serve rates."""
    known = points["first_serve_in"].notna()
    first_in = points["first_serve_in"].fillna(False).astype(bool)
    second = known & ~first_in
    server_won = (points["server"] == 1) == (points["p1_won_point"] == 1)
    return pd.DataFrame(
        {
            "first_in_won": first_in,
            "first_in_n": known,
            "first_won_won": first_in & server_won,
            "first_won_n": first_in,
            "second_won_won": second & server_won,
            "second_won_n": second,
        }
    ).astype("int32")


def surface_averages(points: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Average serve rates by surface, from training matches only."""
    train = matches[matches["split"] == "train"].set_index("match_id")["surface"]
    surface = points["match_id"].map(train)
    totals = serve_events(points).groupby(surface).sum()
    return pd.DataFrame({r: totals[f"{r}_won"] / totals[f"{r}_n"] for r in RATES})


def player_history(points: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Each player's serve totals from matches on strictly earlier dates."""
    events = serve_events(points)
    columns = list(events.columns)
    totals = events.groupby([points["match_id"], points["server"]]).sum().reset_index()
    info = matches[["match_id", "date", "p1_atp_id", "p2_atp_id"]]
    totals = totals.merge(info, on="match_id")
    totals["player"] = totals["p1_atp_id"].where(totals["server"] == 1, totals["p2_atp_id"])

    by_day = totals.groupby(["player", "date"])[columns].sum().sort_index()
    earlier = by_day.groupby(level="player").cumsum() - by_day
    history = totals[["match_id", "server", "player", "date"]].join(earlier, on=["player", "date"])
    return history.set_index(["match_id", "server"])[columns]


def prepare_matches(
    matches: pd.DataFrame, elo: pd.DataFrame, averages: pd.DataFrame, history: pd.DataFrame
) -> pd.DataFrame:
    """Everything known before the first point, one row per match."""
    keys = ["tourney_id", "match_num"]
    ratings = elo[[*keys, "winner_id", "winner_elo_blend", "loser_elo_blend"]]
    out = matches.merge(ratings, on=keys, how="left", validate="one_to_one")
    if out["winner_elo_blend"].isna().any():
        raise ValueError("Some matches have no Elo. Rerun: python -m tennis_wp.elo")

    # Orient by who player 1 is. The label is never used here.
    p1_is_winner = out["winner_id"] == out["p1_atp_id"]
    p1_elo = out["winner_elo_blend"].where(p1_is_winner, out["loser_elo_blend"])
    p2_elo = out["loser_elo_blend"].where(p1_is_winner, out["winner_elo_blend"])
    out["elo_diff"] = p1_elo - p2_elo
    out["elo_prob"] = expected(p1_elo, p2_elo)

    # Carpet, clay... every surface seen in training has its own averages.
    average = averages.reindex(out["surface"]).set_axis(out.index)
    out["average_serve"] = combine_serve(*(average[r] for r in RATES))
    out["p1_serve"], out["p2_serve"] = serve_strength_from_prob(
        out["elo_prob"], out["average_serve"], out["best_of"], out["final_set_code"]
    )

    for side in (1, 2):
        past = history.reindex(pd.MultiIndex.from_product([out["match_id"], [side]])).fillna(0)
        for r in RATES:
            out[f"p{side}_{r}_prior"] = shrink(
                past[f"{r}_won"].to_numpy(), past[f"{r}_n"].to_numpy(), average[r], HISTORY_WEIGHT
            )
        # Shift both "won" rates so the prior agrees with Elo about this opponent.
        prior = combine_serve(*(out[f"p{side}_{r}_prior"] for r in RATES))
        gap = out[f"p{side}_serve"] - prior
        out[f"p{side}_first_won_prior"] += gap
        out[f"p{side}_second_won_prior"] += gap
    return out


def running_total(values: pd.Series, match_id: pd.Series) -> pd.Series:
    """Total so far in the match, NOT counting the current point."""
    return values.groupby(match_id).cumsum() - values


def add_live_stats(points: pd.DataFrame) -> pd.DataFrame:
    """Serve and break-point counts before each point."""
    match_id = points["match_id"]
    out = {}
    events = serve_events(points)
    own, other = split_game_score(points["game_score"], points["is_tiebreak"])
    break_point = ~points["is_tiebreak"] & (other >= 3) & (other > own)
    for side in (1, 2):
        serving = points["server"] == side
        for column in events:
            out[f"p{side}_{column}"] = running_total(events[column] * serving, match_id)
        won = points["p1_won_point"] == (1 if side == 1 else 0)
        chance = break_point & ~serving
        out[f"p{side}_break_chances"] = running_total(chance.astype("int32"), match_id)
        out[f"p{side}_breaks"] = running_total((chance & won).astype("int32"), match_id)
    return pd.DataFrame(out)


def live_rates(counts: pd.DataFrame, prematch: pd.DataFrame) -> pd.DataFrame:
    """Serve rates so far, starting from the pre-match expectation."""
    out = {}
    for side in (1, 2):
        for r in RATES:
            name = f"p{side}_{r}"
            prior = prematch[f"{name}_prior"]
            out[name] = shrink(counts[f"{name}_won"], counts[f"{name}_n"], prior, MATCH_WEIGHT)
    return pd.DataFrame(out).clip(0.01, 0.99)


def live_markov(state: pd.DataFrame, rates: pd.DataFrame) -> np.ndarray:
    """Markov chance using the live serve rates. Counterfactuals will call this too."""
    strengths = [combine_serve(*(rates[f"p{s}_{r}"] for r in RATES)) for s in (1, 2)]
    return match_win(state, *strengths)


def build_features(points: pd.DataFrame, prepared: pd.DataFrame) -> pd.DataFrame:
    """Features for every point. `points` must be in playing order within a match."""
    points = points.reset_index(drop=True)
    wanted = ["best_of", "final_set_code", "elo_diff", "elo_prob", "average_serve"]
    wanted += ["p1_serve", "p2_serve", *(c for c in prepared if c.endswith("_prior"))]
    row = prepared.set_index("match_id").index.get_indexer(points["match_id"])
    prematch = prepared[wanted].iloc[row].reset_index(drop=True)

    state = points.join(prematch[["best_of", "final_set_code"]])
    counts = add_live_stats(points)
    rates = live_rates(counts, prematch)
    own, other = split_game_score(points["game_score"], points["is_tiebreak"])
    p1_serving = points["server"] == 1

    out = points[["match_id", "point_no"]].copy()
    out["markov_live"] = live_markov(state, rates)
    out["markov_pre"] = match_win(state, prematch["p1_serve"], prematch["p2_serve"])
    out["score_only"] = match_win(state, prematch["average_serve"], prematch["average_serve"])
    out["elo_prob"] = prematch["elo_prob"]
    out["elo_diff"] = prematch["elo_diff"]
    out["sets_diff"] = points["p1_sets"] - points["p2_sets"]
    out["games_diff"] = points["p1_games"] - points["p2_games"]
    out["points_diff"] = np.where(p1_serving, own - other, other - own)
    out["p1_serving"] = p1_serving
    out["sets_played"] = points["p1_sets"] + points["p2_sets"]
    out["games_in_set"] = points["p1_games"].astype(int) + points["p2_games"]
    out["best_of"] = state["best_of"]
    out["is_tiebreak"] = points["is_tiebreak"]
    for side in (1, 2):
        for r in RATES:
            out[f"p{side}_{r}"] = rates[f"p{side}_{r}"]
        for c in ("break_chances", "breaks"):
            out[f"p{side}_{c}"] = counts[f"p{side}_{c}"]

    numbers = out.columns.drop(["match_id", "point_no"])
    out[numbers] = out[numbers].astype("float32")
    return out


def main() -> None:
    matches = pd.read_parquet(PROCESSED / "matches.parquet")
    points = pd.read_parquet(PROCESSED / "points.parquet")
    elo = pd.read_parquet(INTERIM / "atp_elo.parquet")

    averages = surface_averages(points, matches)
    prepared = prepare_matches(matches, elo, averages, player_history(points, matches))
    features = build_features(points, prepared)

    prepared.to_parquet(PROCESSED / "prematch.parquet", index=False)
    features.to_parquet(PROCESSED / "features.parquet", index=False)
    print(averages.round(3).to_string())
    print(f"feature rows {len(features):,}  missing values {int(features.isna().sum().sum())}")


if __name__ == "__main__":
    main()
