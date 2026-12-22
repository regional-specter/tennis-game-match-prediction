"""Precompute point-by-point replays for the demo: probability, reasons, what-ifs.

Replays are made for the test matches (2025 onwards), which the model never saw.
    uv run python -m tennis_wp.replay
"""

import json

import numpy as np
import pandas as pd

from tennis_wp.build_master import PROCESSED
from tennis_wp.explain import DRIVERS, FEATURE_LABELS, STAT_LABELS, Predictor, drivers, what_if
from tennis_wp.features import RATES, add_live_stats, serve_events
from tennis_wp.review import best_moment, turning_points, what_was_needed, whole_match_rates
from tennis_wp.story import big_point_record, coach_report, moments, point_story, stakes

REPLAYS = PROCESSED / "replays"
INDEX_PATH = REPLAYS / "index.json"

FEATURED = [
    "20250608-M-Roland_Garros-F-Jannik_Sinner-Carlos_Alcaraz",
    "20250713-M-Wimbledon-F-Carlos_Alcaraz-Jannik_Sinner",
    "20250907-M-US_Open-F-Jannik_Sinner-Carlos_Alcaraz",
    "20260201-M-Australian_Open-F-Novak_Djokovic-Carlos_Alcaraz",
    "20260130-M-Australian_Open-SF-Alexander_Zverev-Carlos_Alcaraz",
]

MIN_SERVE_POINTS = 20  # for a match to count in a player's serve history
MIN_HISTORY = 5  # earlier matches needed to use the player's own range
GOOD_DAY, USUAL_DAY = 0.75, 0.5  # quantiles of a player's own match-by-match stats
MIN_SHOWN_SO_FAR = 8  # below this, "so far" figures are too noisy to show
SHAP_SHOWN = 5
WHAT_IFS_SHOWN = 4


def match_rates(points: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Each player's serve rates in each match, with enough serve points to mean anything."""
    totals = serve_events(points).groupby([points["match_id"], points["server"]]).sum()
    rates = pd.DataFrame(
        {r: totals[f"{r}_won"] / totals[f"{r}_n"].where(totals[f"{r}_n"] >= MIN_SERVE_POINTS)
         for r in RATES}
    ).reset_index()  # fmt: skip
    info = matches[["match_id", "date", "surface", "split", "p1_atp_id", "p2_atp_id"]]
    rates = rates.merge(info, on="match_id")
    rates["player"] = rates["p1_atp_id"].where(rates["server"] == 1, rates["p2_atp_id"])
    return rates.drop(columns=["p1_atp_id", "p2_atp_id"])


def good_day_uplift(rates: pd.DataFrame, demo: pd.DataFrame) -> pd.DataFrame:
    """How much better than usual each player is on a good day, per stat.

    The gap between their 75th percentile and median in earlier matches. Adding it to
    the model's current estimate gives a target that respects the opponent and surface
    (already in the estimate) and the player's own consistency. Players with too little
    history get the tour's gap on that surface, from training matches only.
    """

    def gap(values):
        return values.quantile(GOOD_DAY) - values.quantile(USUAL_DAY)

    tour = rates[rates["split"] == "train"].groupby("surface")[RATES].agg(gap)
    by_player = dict(tuple(rates.groupby("player")))
    out = []
    for match in demo.itertuples():
        for side in (1, 2):
            past = by_player.get(getattr(match, f"p{side}_atp_id"), rates.iloc[:0])
            past = past[past["date"] < match.date]
            row = {"match_id": match.match_id, "side": side}
            for r in RATES:
                values = past[r].dropna()
                own = len(values) >= MIN_HISTORY
                row[r] = gap(values) if own else tour.loc[match.surface, r]
                row[f"{r}_source"] = "own" if own else "tour"
            out.append(row)
    return pd.DataFrame(out).set_index(["match_id", "side"])


def display_score(points: pd.DataFrame) -> pd.Series:
    """Game score with player 1 first, e.g. '15-40'."""
    sides = points["game_score"].str.split("-", expand=True)
    p1_first = points["server"] == 1
    return (sides[0].where(p1_first, sides[1]) + "-" + sides[1].where(p1_first, sides[0])).rename(
        "display"
    )


def build(match_ids: list[str] | None = None) -> pd.DataFrame:
    matches = pd.read_parquet(PROCESSED / "matches.parquet")
    demo = matches[matches["split"] == "test"]
    if match_ids is not None:
        demo = demo[demo["match_id"].isin(match_ids)]
    ids = demo["match_id"].tolist()

    all_points = pd.read_parquet(PROCESSED / "points.parquet")
    points = all_points[all_points["match_id"].isin(ids)].reset_index(drop=True)
    features = pd.read_parquet(PROCESSED / "features.parquet", filters=[("match_id", "in", ids)])
    rows = points[["match_id", "point_no"]].merge(
        features, on=["match_id", "point_no"], validate="one_to_one"
    )
    prematch = pd.read_parquet(PROCESSED / "prematch.parquet").set_index("match_id")
    state = points.join(prematch[["best_of", "final_set_code"]], on="match_id")

    predictor = Predictor.load()
    prob = predictor.prob(rows)
    parts = drivers(rows, state, prob, rows["match_id"].map(prematch["p2_serve"]))
    shap = predictor.shap(rows)

    # So-far figures for display, and what-ifs against realistic targets.
    counts = add_live_stats(points)
    uplift = good_day_uplift(match_rates(all_points, matches), demo)
    extra = {}
    for side in (1, 2):
        goal = uplift.xs(side, level="side").reindex(rows["match_id"])
        for r in RATES:
            name = f"p{side}_{r}"
            n = counts[f"{name}_n"]
            extra[f"{name}_now"] = (counts[f"{name}_won"] / n).where(n >= MIN_SHOWN_SO_FAR)
            expected_now = rows[name].to_numpy()
            target = np.clip(expected_now + goal[r].to_numpy(), 0, 0.99)
            extra[f"{name}_expected"] = expected_now
            extra[f"{name}_target"] = target
            extra[f"{name}_source"] = goal[f"{r}_source"].to_numpy()
            new = what_if(predictor, rows, state, side, r, target)
            gain = (new - prob) if side == 1 else (prob - new)
            extra[f"{name}_gain"] = np.where(target > expected_now + 0.005, gain, np.nan)
    extra = pd.DataFrame(extra)

    return pd.concat(
        [
            points,
            display_score(points),
            pd.Series(prob, name="prob"),
            parts.add_prefix("driver_"),
            shap.add_prefix("shap_"),
            extra,
        ],
        axis=1,
    ).merge(matches, on="match_id", suffixes=("", "_match"))


def what_ifs(row, names: tuple[str, str]) -> list[dict]:
    """The useful what-ifs at one point, best first."""
    found = []
    for side in (1, 2):
        for r in RATES:
            name = f"p{side}_{r}"
            gain = row[f"{name}_gain"]
            if np.isnan(gain) or gain < 0.001:
                continue
            now = row[f"{name}_now"]
            found.append(
                {
                    "player": side,
                    "name": names[side - 1],
                    "stat": STAT_LABELS[r],
                    "so_far": None if np.isnan(now) else round(float(now), 3),
                    "expected": round(float(row[f"{name}_expected"]), 3),
                    "target": round(float(row[f"{name}_target"]), 3),
                    "uplift_from": row[f"{name}_source"],
                    "gain": round(float(gain), 4),
                }
            )
    return sorted(found, key=lambda x: -x["gain"])[:WHAT_IFS_SHOWN]


def to_json(match: pd.DataFrame, needed: dict | None = None) -> dict:
    first = match.iloc[0]
    names = (first["p1_name"], first["p2_name"])
    match = match.reset_index(drop=True)
    winner = 1 if first["p1_won"] == 1 else 2
    is_final = first["round"] == "F"
    story = point_story(match, names, is_final, winner)
    frames = []
    for (_, told), row in zip(story.iterrows(), match.itertuples(index=False)):
        row = row._asdict()
        shots = row["rally_shots"]
        shap = sorted(
            ((FEATURE_LABELS[f], row[f"shap_{f}"]) for f in FEATURE_LABELS),
            key=lambda x: -abs(x[1]),
        )[:SHAP_SHOWN]
        frames.append(
            {
                "n": int(row["point_no"]),
                "sets": [int(row["p1_sets"]), int(row["p2_sets"])],
                "games": [int(row["p1_games"]), int(row["p2_games"])],
                "game": row["display"],
                "tiebreak": bool(row["is_tiebreak"]),
                "server": int(row["server"]),
                "won": 1 if row["p1_won_point"] == 1 else 2,
                "prob": round(float(row["prob"]), 4),
                "drivers": {d: round(float(row[f"driver_{d}"]), 4) for d in DRIVERS},
                # SHAP values are in log-odds; shown as approximate probability points.
                "shap": [
                    [label, round(float(v * row["prob"] * (1 - row["prob"])), 4)]
                    for label, v in shap
                ],
                "what_if": what_ifs(row, names),
                # For the 3D court: how the point was played
                "rally": None if pd.isna(shots) else int(shots),
                "end": None if pd.isna(row["point_end"]) else row["point_end"],
                "err": None if pd.isna(row["error_type"]) else row["error_type"],
                "fsi": None if pd.isna(row["first_serve_in"]) else bool(row["first_serve_in"]),
                "story": {k: (None if pd.isna(v) else v) for k, v in told.items()},
            }
        )
    review = review_json(match, names, needed)
    stake = stakes(match, int(first["best_of"]), first["final_set_code"], is_final)
    record = big_point_record(match, stake)
    return {
        "match": {
            "id": first["match_id"],
            "date": first["date"].strftime("%Y-%m-%d"),
            "tournament": first["tournament"],
            "round": first["round"],
            "surface": first["surface"],
            "best_of": int(first["best_of"]),
            "players": list(names),
            "winner": 1 if first["p1_won"] == 1 else 2,
            "score": first["score"],
        },
        "points": frames,
        "review": review,
        "moments": moments(match, story, review, names),
        "report": coach_report(review, record, names, first["score"], winner),
    }


def review_json(match: pd.DataFrame, names: tuple[str, str], needed: dict | None) -> dict:
    loser = 2 if match.iloc[0]["p1_won"] == 1 else 1
    review = (needed or {}).get(match.iloc[0]["match_id"], {"loser": loser, "stats": []})
    return review | {
        "best_moment": best_moment(match, loser),
        "turning_points": turning_points(match, names, loser),
    }


def main() -> None:
    table = build()
    matches = pd.read_parquet(PROCESSED / "matches.parquet")
    demo = matches[matches["match_id"].isin(table["match_id"].unique())]
    all_points = pd.read_parquet(PROCESSED / "points.parquet")
    uplift = good_day_uplift(match_rates(all_points, matches), demo)
    demo_points = all_points[all_points["match_id"].isin(demo["match_id"])]
    needed = what_was_needed(demo, whole_match_rates(demo_points), uplift)

    REPLAYS.mkdir(parents=True, exist_ok=True)
    index = []
    for match_id, match in table.groupby("match_id", sort=False):
        replay = to_json(match, needed)
        (REPLAYS / f"{match_id}.json").write_text(json.dumps(replay, separators=(",", ":")))
        index.append(replay["match"] | {"featured": match_id in FEATURED})
    featured = sorted((m for m in index if m["featured"]), key=lambda m: FEATURED.index(m["id"]))
    rest = sorted((m for m in index if not m["featured"]), key=lambda m: m["date"], reverse=True)
    INDEX_PATH.write_text(json.dumps(featured + rest, indent=1))
    print(f"replays written: {len(index)} matches, {len(table):,} points")


if __name__ == "__main__":
    main()
