"""Join points to official results and write the master dataset."""

import re

import pandas as pd

from tennis_wp.clean import (
    clean_charted_matches,
    clean_points,
    clean_results,
    normalize_name,
    pair_key,
)
from tennis_wp.download import RAW, ROOT

INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

# ATP dates are tournament start dates, so a match falls a little after them.
DAYS_BEFORE, DAYS_AFTER = 3, 21

CALIB_START, TEST_START = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")

MATCH_COLUMNS = [
    "match_id", "date", "tournament", "round", "surface", "best_of", "final_set_code",
    "p1_name", "p2_name", "p1_atp_id", "p2_atp_id", "score", "p1_won", "split",
    "tourney_id", "match_num",
]  # fmt: skip


def join_results(charted: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Attach the official result to each charted match. Unmatched ones are dropped."""
    left = charted.assign(
        p1_key=charted["p1_name"].map(normalize_name),
        p2_key=charted["p2_name"].map(normalize_name),
    )
    left["key"] = pair_key(left["p1_key"], left["p2_key"])

    right = results.rename(columns={"round": "atp_round"})
    right["winner_key"] = right["winner_name"].map(normalize_name)
    right["key"] = pair_key(right["winner_key"], right["loser_name"].map(normalize_name))

    both = left.merge(right, on="key")
    days = (both["date"] - both["tourney_date"]).dt.days
    both = both[days.between(-DAYS_BEFORE, DAYS_AFTER)].copy()

    # The same players can meet twice in a window: prefer the same round, then closest date.
    both["other_round"] = both["round"] != both["atp_round"]
    both["days_apart"] = days.abs()
    both = both.sort_values(["match_id", "other_round", "days_apart"], kind="stable")
    both = both.drop_duplicates("match_id")

    p1_won = both["winner_key"] == both["p1_key"]
    both["p1_won"] = p1_won.astype("int8")
    both["p1_atp_id"] = both["winner_id"].where(p1_won, both["loser_id"])
    both["p2_atp_id"] = both["loser_id"].where(p1_won, both["winner_id"])
    both["surface"] = both["surface"].fillna(both["charted_surface"])
    return both.reset_index(drop=True)


def rebuild_set_scores(points: pd.DataFrame) -> pd.Series:
    """Set scores implied by the points, as tuples of (p1 games, p2 games) per match."""
    last = points.drop_duplicates(["match_id", "p1_sets", "p2_sets"], keep="last")
    # Games are recorded before the point, so add the game this last point won.
    p1 = last["p1_games"].astype(int) + last["p1_won_point"]
    p2 = last["p2_games"].astype(int) + (1 - last["p1_won_point"])
    sets = pd.Series(list(zip(p1, p2)), index=last.index)
    return sets.groupby(last["match_id"]).agg(tuple)


def parse_score(score: str, p1_won: int) -> tuple:
    """'6-4 3-6 7-6(5)' (winner first) to (p1 games, p2 games) tuples."""
    without_tiebreaks = re.sub(r"\(.*?\)|\[.*?\]", "", score)
    sets = [(int(w), int(l)) for w, l in re.findall(r"(\d+)-(\d+)", without_tiebreaks)]
    return tuple(sets if p1_won else [(l, w) for w, l in sets])


def best_of_from_score(score: str) -> int:
    """Sets the winner needed, taken from a finished score. The ATP column has errors."""
    sets_won = sum(w > l for w, l in parse_score(score, p1_won=1))
    return 2 * sets_won - 1


def keep_verified(matches: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Keep finished matches whose points reproduce the official score exactly."""
    rebuilt = matches["match_id"].map(rebuild_set_scores(points))
    official = [parse_score(s, w) for s, w in zip(matches["score"], matches["p1_won"])]
    same = pd.Series([r == o for r, o in zip(rebuilt, official)], index=matches.index)
    finished = ~(matches["is_unfinished"] | matches["is_walkover"])
    return matches[same & finished]


def assign_split(date: pd.Series) -> pd.Series:
    split = pd.Series("train", index=date.index)
    split[date >= CALIB_START] = "calib"
    split[date >= TEST_START] = "test"
    return split


def read_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    text = {"dtype": str, "keep_default_na": False}
    point_files = sorted((RAW / "mcp").glob("charting-m-points-*.csv"))
    points = pd.concat([pd.read_csv(f, **text) for f in point_files], ignore_index=True)
    charted = pd.read_csv(RAW / "mcp" / "charting-m-matches.csv", **text)
    result_files = sorted((RAW / "atp").glob("atp_matches_*.csv"))
    results = pd.concat([pd.read_csv(f, low_memory=False) for f in result_files])
    return points, charted, results.reset_index(drop=True)


def main() -> None:
    raw_points, raw_charted, raw_results = read_raw()
    points = clean_points(raw_points)
    charted = clean_charted_matches(raw_charted)
    results = clean_results(raw_results)

    joined = join_results(charted, results)
    matches = keep_verified(joined, points)
    best_of = matches["score"].map(best_of_from_score)
    print(f"best_of corrected {(best_of != matches['best_of']).sum():>9,}")
    matches = matches.assign(best_of=best_of.astype("int8"))
    # One match was charted twice under different dates: keep the first copy.
    matches = matches.sort_values("match_id").drop_duplicates(["tourney_id", "match_num"])
    matches = matches.assign(split=assign_split(matches["date"]))
    matches = matches.sort_values(["date", "match_id"])[MATCH_COLUMNS]
    points = points[points["match_id"].isin(matches["match_id"])]

    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    results.to_parquet(INTERIM / "atp_results.parquet", index=False)
    matches.to_parquet(PROCESSED / "matches.parquet", index=False)
    points.to_parquet(PROCESSED / "points.parquet", index=False)

    print(f"charted matches   {len(charted):>9,}")
    print(f"joined to ATP     {len(joined):>9,}")
    print(f"verified matches  {len(matches):>9,}")
    print(f"points            {len(points):>9,}")
    print(f"player 1 wins     {matches['p1_won'].mean():>9.1%}")
    print(matches["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
