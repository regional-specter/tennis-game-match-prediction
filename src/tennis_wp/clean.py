"""Clean the raw tables. Every function takes a DataFrame and returns a new one."""

import re
import unicodedata

import pandas as pd

POINT_COLUMNS = [
    "match_id", "Pt", "Set1", "Set2", "Gm1", "Gm2", "Pts", "Svr", "1st", "2nd", "PtWinner",
]  # fmt: skip

# Whole-point codes: only the winner is known, the serve itself was not charted.
UNCHARTED = {"S", "R", "P", "Q"}

# Serve codes: optional lets ("c"), a direction (4, 5, 6, or 0 if unknown), optional
# serve-and-volley mark ("+"), then a fault type or an ace mark.
FAULT = r"c*[0456]?\+?(?:[nwdxge!]|V)"
ACE = r"c*[0456]\+?\*"

REGULAR_SCORES = {"0", "15", "30", "40", "AD"}

# Shot letters in the charting notation, grouped into what a fan would call them.
SHOTS = {
    "f": "forehand", "b": "backhand", "r": "forehand slice", "s": "backhand slice",
    "v": "forehand volley", "z": "backhand volley", "o": "smash", "p": "backhand smash",
    "u": "forehand drop shot", "y": "backhand drop shot", "l": "forehand lob",
    "m": "backhand lob", "h": "forehand half-volley", "i": "backhand half-volley",
    "j": "forehand swinging volley", "k": "backhand swinging volley", "t": "trick shot",
    "q": "shot",
}  # fmt: skip
SHOT_LETTERS = "".join(SHOTS)
ERRORS = {"n": "into the net", "w": "wide", "d": "long", "x": "wide and long", "!": "shanked"}


def normalize_name(name: str) -> str:
    """Reduce a name to plain lowercase letters so both sources can be compared."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", text.lower())


def pair_key(name_a: pd.Series, name_b: pd.Series) -> pd.Series:
    """Order-independent key for two (already normalized) players."""
    return name_a.where(name_a < name_b, name_b) + "|" + name_b.where(name_a < name_b, name_a)


def decode_serve(first: pd.Series, second: pd.Series) -> pd.DataFrame:
    """Turn the two serve codes into first_serve_in, is_ace and is_double_fault.

    Anything uncharted or contradictory becomes null instead of a guess.
    """
    first, second = first.str.strip(), second.str.strip()
    has_second = second != ""
    first_fault = first.str.fullmatch(FAULT)
    charted = ~first.isin(UNCHARTED) & (first != "")

    first_in = pd.Series(pd.NA, index=first.index, dtype="boolean")
    first_in[charted & first_fault & has_second] = False
    first_in[charted & ~first_fault & ~has_second] = True

    known = first_in.notna() & ~(has_second & second.isin(UNCHARTED))
    ace = first.where(~has_second, second).str.fullmatch(ACE).astype("boolean")
    double_fault = (has_second & second.str.fullmatch(FAULT)).astype("boolean")
    return pd.DataFrame(
        {
            "first_serve_in": first_in,
            "is_ace": ace.where(known, pd.NA),
            "is_double_fault": double_fault.where(known, pd.NA),
        }
    )


def decode_rally(first: pd.Series, second: pd.Series, server_won: pd.Series) -> pd.DataFrame:
    """How each point was played: rally length, how it ended, and the last shot.

    The serve is shot 1, the return shot 2, and so on, so the last shot was hit by the
    server when the count is odd. Checked on the raw data: the player who hit a winner
    won the point, and the player who made an error lost it, in 99.99% of points.
    """
    second = second.str.strip()
    code = second.where(second != "", first.str.strip())
    charted = ~code.isin(UNCHARTED) & (code != "")
    body = code.str.replace(r"^c*", "", regex=True)
    rally_shots = body.str[1:].str.count(f"[{SHOT_LETTERS}]") + 1
    ending = code.str[-1]
    fault = code.str.fullmatch(FAULT)
    double_fault = fault & (second != "")

    end = pd.Series(pd.NA, index=code.index, dtype="string")
    end[charted & (rally_shots == 1) & (ending == "*")] = "ace"
    end[charted & (rally_shots == 1) & (ending == "#")] = "service_winner"
    end[charted & (rally_shots > 1) & (ending == "*")] = "winner"
    end[charted & (rally_shots > 1) & (ending == "#")] = "forced_error"
    end[charted & (rally_shots > 1) & (ending == "@")] = "unforced_error"
    end[double_fault.fillna(False)] = "double_fault"

    letters = body.str.findall(f"[{SHOT_LETTERS}]")
    last_shot = letters.map(lambda x: SHOTS[x[-1]] if len(x) else pd.NA).astype("string")
    error = code.str.extract(r"([nwdx!])[#@]?$")[0].map(ERRORS).astype("string")
    by_server = rally_shots % 2 == 1
    known = end.notna() & ~end.isin(["double_fault"])
    out = pd.DataFrame(
        {
            "rally_shots": rally_shots.where(charted & ~double_fault.fillna(False)).astype("Int16"),
            "point_end": end,
            "last_shot": last_shot.where(end.isin(["winner", "forced_error", "unforced_error"])),
            "error_type": error.where(end.isin(["forced_error", "unforced_error"])),
            # The player who hit the last shot: winners win points, errors lose them.
            "last_hit_by_server": by_server.where(known).astype("boolean"),
        }
    )
    hitter_won = out["point_end"].isin(["ace", "service_winner", "winner"])
    consistent = (out["last_hit_by_server"] == (server_won == hitter_won)) | ~known
    return out.where(consistent.fillna(True), pd.NA).astype(out.dtypes.to_dict())


def flag_tiebreaks(points: pd.DataFrame) -> pd.Series:
    """A game is a tiebreak if any of its scores is not a regular game score.

    Checking the whole game matters: a tiebreak also starts at "0-0", and it does not
    always start at 6-6 (Wimbledon 2019 used 12-12, some events use 3-3).
    """
    sides = points["game_score"].str.split("-", expand=True)
    irregular = ~(sides[0].isin(REGULAR_SCORES) & sides[1].isin(REGULAR_SCORES))
    game = ["match_id", "p1_sets", "p2_sets", "p1_games", "p2_games"]
    return irregular.groupby([points[c] for c in game]).transform("any")


def clean_points(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw charted points (all text) to one typed, ordered row per point."""
    df = raw[POINT_COLUMNS].drop_duplicates()

    # Two different versions of the same point: no way to know which is right.
    conflicted = df.loc[df.duplicated(["match_id", "Pt"], keep=False), "match_id"].unique()
    df = df[~df["match_id"].isin(conflicted)].copy()

    number_columns = ["Pt", "Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"]
    df[number_columns] = df[number_columns].apply(pd.to_numeric, errors="coerce")
    broken = df.loc[df[number_columns].isna().any(axis=1), "match_id"].unique()
    df = df[~df["match_id"].isin(broken)]
    df = df.sort_values(["match_id", "Pt"], ignore_index=True)

    out = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "point_no": df["Pt"].astype("int16"),
            "p1_sets": df["Set1"].astype("int8"),
            "p2_sets": df["Set2"].astype("int8"),
            "p1_games": df["Gm1"].astype("int8"),
            "p2_games": df["Gm2"].astype("int8"),
            "game_score": df["Pts"].str.strip(),
            "server": df["Svr"].astype("int8"),
        }
    )
    out["is_tiebreak"] = flag_tiebreaks(out)
    out = out.join(decode_serve(df["1st"], df["2nd"]))
    out["p1_won_point"] = (df["PtWinner"] == 1).astype("int8")
    server_won = (df["Svr"] == df["PtWinner"]).reset_index(drop=True)
    out = out.join(decode_rally(df["1st"], df["2nd"], server_won))
    return out


def clean_charted_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Match Charting Project metadata, one row per match."""
    df = raw.drop_duplicates("match_id")
    out = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "date": pd.to_datetime(df["Date"], format="%Y%m%d", errors="coerce"),
            "tournament": df["Tournament"].str.strip(),
            "round": df["Round"].str.strip(),
            "charted_surface": df["Surface"].str.strip(),
            "final_set_code": df["Final TB?"].str.strip(),
            "p1_name": df["Player 1"].str.strip(),
            "p2_name": df["Player 2"].str.strip(),
        }
    )
    return out.dropna(subset=["date"]).reset_index(drop=True)


def clean_results(raw: pd.DataFrame) -> pd.DataFrame:
    """Official ATP results, one row per match. Also the input for Elo."""
    score = raw["score"].fillna("").astype(str).str.strip()
    out = pd.DataFrame(
        {
            "tourney_id": raw["tourney_id"],
            "tourney_name": raw["tourney_name"],
            "tourney_level": raw["tourney_level"].astype(str),
            "tourney_date": pd.to_datetime(raw["tourney_date"].astype(str), format="%Y%m%d"),
            "match_num": raw["match_num"],
            "round": raw["round"],
            "surface": raw["surface"],
            "best_of": raw["best_of"].astype("Int8"),
            "winner_id": raw["winner_id"],
            "winner_name": raw["winner_name"],
            "loser_id": raw["loser_id"],
            "loser_name": raw["loser_name"],
            "score": score,
            # Nobody played a walkover, so it must not move Elo.
            "is_walkover": score.str.contains("W/O", case=False),
            "is_unfinished": (score == "")
            | score.str.contains(r"RET|DEF|ABD|ABN|unfinished", case=False),
        }
    )
    return out.sort_values(["tourney_date", "tourney_id", "match_num"], ignore_index=True)
