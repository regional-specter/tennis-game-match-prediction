"""Plain-language layer: the match told like a commentator, for fans and coaches.

Everything here is built from fixed sentence templates and the numbers already in the
replay, so every sentence can be checked against the data. Nothing is generated freely.
"""

import re

import numpy as np
import pandas as pd

from tennis_wp.markov import FORMATS, STANDARD, split_game_score

ORDINAL = ["first", "second", "third", "fourth", "fifth"]
NUMBER = ["Zero", "One", "Two", "Three"]
LONG_RALLY = 9  # shots; mention the rally length from here on
DRIVER_KEYS = ["score", "strength", "p1_serve", "p2_serve", "model"]
REASON_MIN = 0.03  # a driver must move the chance by 3 points to be mentioned


def short(name: str) -> str:
    return name.split(" ")[-1]


def set_format(best_of: int, code: str, p1_sets: int, p2_sets: int):
    normal, final = FORMATS.get(code, (STANDARD, STANDARD))
    deciding = p1_sets == p2_sets == best_of // 2
    return final if deciding else normal


def stakes(points: pd.DataFrame, best_of: int, code: str, final: bool) -> pd.DataFrame:
    """Before each point: who could win the game, set or match by winning it.

    Returns columns `holder` (0 = nobody, else 1 or 2) and `label`, such as
    "break point" or "championship point". Only one player can hold one at a time,
    except at a no-ad deciding point, which is shown as a deciding point.
    """
    own, other = split_game_score(points["game_score"], points["is_tiebreak"])
    needed = best_of // 2 + 1
    no_ad = code == "N"
    holders, labels = [], []
    for row, a, b in zip(points.itertuples(), own, other):
        fmt = set_format(best_of, code, row.p1_sets, row.p2_sets)
        server = row.server
        found = None
        for player, mine, theirs in ((server, a, b), (3 - server, b, a)):
            if row.is_tiebreak:
                wins_game = mine >= fmt.tiebreak_points - 1 and mine > theirs
            else:
                wins_game = (mine >= 3 and mine > theirs) or (no_ad and mine == theirs == 3)
            if not wins_game:
                continue
            games = (row.p1_games, row.p2_games) if player == 1 else (row.p2_games, row.p1_games)
            sets = row.p1_sets if player == 1 else row.p2_sets
            wins_set = row.is_tiebreak or (
                games[0] + 1 >= fmt.games and games[0] + 1 - games[1] >= 2
            )
            if wins_set and sets + 1 == needed:
                label = "championship point" if final else "match point"
            elif wins_set:
                label = "set point"
            elif player != server:
                label = "break point"
            else:
                label = None
            if no_ad and a == b == 3 and not row.is_tiebreak:
                found = (0, "deciding point")
                break
            if label:
                found = (player, label)
                break
        holders.append(found[0] if found else 0)
        labels.append(found[1] if found else None)
    return pd.DataFrame({"holder": holders, "label": labels}, index=points.index)


def chance_words(prob: float, names: tuple[str, str]) -> tuple[str, str]:
    """('Sinner big favourite', 'about 8 in 10') for player 1's chance `prob`."""
    leader = 0 if prob >= 0.5 else 1
    p = max(prob, 1 - prob)
    in_ten = f"about {round(p * 10)} in 10"
    name = short(names[leader])
    if p < 0.55:
        return "Too close to call", "both about 5 in 10"
    if p < 0.65:
        return f"{name} slightly ahead", in_ten
    if p < 0.8:
        return f"{name} favourite", in_ten
    if p < 0.95:
        return f"{name} big favourite", in_ten
    return f"{name} almost there", "more than 9 in 10"


def why(drivers: dict, names: tuple[str, str]) -> str:
    """One sentence on what is driving the chances, from the two largest drivers."""
    p1, p2 = short(names[0]), short(names[1])
    reasons = []  # (text, player it helps)
    for key, value in sorted(drivers.items(), key=lambda kv: -abs(kv[1])):
        if abs(value) < REASON_MIN or len(reasons) == 2:
            break
        helped = p1 if value > 0 else p2
        text = {
            "score": f"{helped} is ahead on the scoreboard",
            "strength": f"{helped} came in as the stronger player",
            "p1_serve": f"{p1}'s serve is {'working well' if value > 0 else 'struggling'}",
            "p2_serve": f"{p2}'s serve is {'struggling' if value > 0 else 'working well'}",
            "model": f"breaks and momentum favour {helped}",
        }[key]
        reasons.append((text, helped))
    if not reasons:
        return "Nothing separates them yet."
    sentence = reasons[0][0]
    if len(reasons) == 2:
        joiner = " and " if reasons[0][1] == reasons[1][1] else ", but "
        sentence += joiner + reasons[1][0]
    return sentence[0].upper() + sentence[1:] + "."


def describe(row, names: tuple[str, str]) -> str:
    """What happened on one point."""
    server = names[row.server - 1]
    won = names[0] if row.p1_won_point == 1 else names[1]
    lost = names[1] if row.p1_won_point == 1 else names[0]
    shots = row.rally_shots
    rally = f" after a {int(shots)}-shot rally" if pd.notna(shots) and shots >= LONG_RALLY else ""
    end = row.point_end if pd.notna(row.point_end) else None
    shot = row.last_shot if pd.notna(row.last_shot) else "shot"
    error = f" {row.error_type}" if pd.notna(row.error_type) else ""
    if end == "ace":
        return f"Ace from {short(server)}."
    if end == "service_winner":
        return f"{short(server)} serves too well to return."
    if end == "double_fault":
        return f"Double fault from {short(server)}."
    if end == "winner":
        return f"{short(won)} hits a {shot} winner{rally}."
    if end == "unforced_error":
        return f"{short(lost)} misses a {shot}{error}{rally}."
    if end == "forced_error":
        return f"{short(won)} forces the error{rally}."
    return f"{short(won)} wins the point{rally}."


def stakes_outcome(holder: int, label, p1_won: bool, names) -> str | None:
    if not isinstance(label, str) or holder == 0:
        return None
    converted = (holder == 1) == p1_won
    who, other = short(names[holder - 1]), short(names[2 - holder])
    if converted:
        return {
            "break point": f"{who} breaks!",
            "set point": f"{who} takes the set!",
        }.get(label, f"{who} wins it!")
    return f"{other} saves {label}."


def after_point(points: pd.DataFrame, names, final_winner: int) -> list[str | None]:
    """What changed on the scoreboard after each point: holds, breaks, sets, the match."""
    nxt = points.shift(-1)
    out = []
    for i, row in enumerate(points.itertuples()):
        last = i == len(points) - 1
        winner = 1 if row.p1_won_point == 1 else 2
        if last:
            out.append(f"{names[final_winner - 1]} wins the match!")
            continue
        n = nxt.iloc[i]
        game_over = (n.p1_games, n.p2_games, n.p1_sets, n.p2_sets) != (
            row.p1_games, row.p2_games, row.p1_sets, row.p2_sets,
        )  # fmt: skip
        if not game_over:
            out.append(None)
            continue
        w, other = short(names[winner - 1]), short(names[2 - winner])
        if n.p1_sets + n.p2_sets > row.p1_sets + row.p2_sets:
            games = (row.p1_games + (winner == 1), row.p2_games + (winner == 2))
            g = f"{games[winner - 1]}-{games[2 - winner]}"
            set_no = ORDINAL[int(row.p1_sets + row.p2_sets)]
            sets = (int(n.p1_sets), int(n.p2_sets))
            lead = sets[winner - 1] - sets[2 - winner]
            state = "to lead" if lead > 0 else "to level at" if lead == 0 else "but trails"
            mine, theirs = sets[winner - 1], sets[2 - winner]
            out.append(
                f"{w} takes the {set_no} set {g} {state} {mine}-{theirs} in sets."
                if lead != 0
                else f"{w} takes the {set_no} set {g}. One set all."
                if mine == 1
                else f"{w} takes the {set_no} set {g}. {NUMBER[mine]} sets all."
            )
            continue
        mine = int(n.p1_games if winner == 1 else n.p2_games)
        theirs = int(n.p2_games if winner == 1 else n.p1_games)
        state = (
            f"to lead {mine}-{theirs}"
            if mine > theirs
            else f"to level at {mine}-{theirs}"
            if mine == theirs
            else f"for {mine}-{theirs}"
        )
        verb = "holds" if winner == row.server else f"breaks {other}"
        out.append(f"{w} {verb} {state}.")
    return out


def point_story(match: pd.DataFrame, names, final: bool, winner: int) -> pd.DataFrame:
    """Per point: chance in words, stakes before it, and what happened after it."""
    first = match.iloc[0]
    stake = stakes(match, int(first["best_of"]), first["final_set_code"], final)
    events = after_point(match, names, winner)
    rows = []
    for row, holder, label, event in zip(
        match.itertuples(), stake["holder"], stake["label"], events
    ):
        label = label if isinstance(label, str) else None
        headline, odds = chance_words(row.prob, names)
        outcome = stakes_outcome(holder, label, row.p1_won_point == 1, names)
        rows.append(
            {
                "headline": headline,
                "odds": odds,
                "stakes": None
                if not label
                else "Deciding point"
                if holder == 0
                else f"{label[0].upper()}{label[1:]} for {short(names[holder - 1])}",
                "stakes_holder": int(holder),
                "is_big": label in ("championship point", "match point", "set point"),
                "result": " ".join(x for x in (describe(row, names), outcome) if x),
                "why": why({d: getattr(row, f"driver_{d}") for d in DRIVER_KEYS}, names),
                "event": event,
            }
        )
    return pd.DataFrame(rows, index=match.index)


def big_point_record(match: pd.DataFrame, stake: pd.DataFrame) -> dict:
    """Break points (and bigger) won and faced, per player."""
    out = {}
    for player in (1, 2):
        held = stake["holder"] == player
        won = (match["p1_won_point"] == 1) == (player == 1)
        out[player] = {"chances": int(held.sum()), "won": int((held & won).sum())}
    return out


def moments(match: pd.DataFrame, story: pd.DataFrame, review: dict, names) -> list[dict]:
    """Where story mode pauses: big points before they are played, and the turning games
    and set ends after they happen."""
    out = []
    turning_ends = set()
    numbers = match["point_no"].to_numpy()
    for game in review.get("turning_points", []):
        start = int(np.flatnonzero(numbers == game["n"])[0])
        end = start + game["points"] - 1
        turning_ends.add(int(numbers[end]))
    for i, (row, s) in enumerate(zip(match.itertuples(), story.itertuples())):
        prob = row.prob
        event = s.event if isinstance(s.event, str) else None
        if s.is_big:
            chance = prob if s.stakes_holder == 1 else 1 - prob
            out.append(
                {
                    "n": int(row.point_no), "when": "before", "title": s.stakes,
                    "text": f"{short(names[s.stakes_holder - 1])} is one point away. "
                    f"{short(names[s.stakes_holder - 1])}'s chance right now: {chance:.0%}.",
                }
            )  # fmt: skip
        if int(row.point_no) in turning_ends and event:
            nxt = match["prob"].iloc[i + 1] if i + 1 < len(match) else float(row.p1_won_point)
            loser = review["loser"]
            before = prob if loser == 1 else 1 - prob
            after = nxt if loser == 1 else 1 - nxt
            out.append(
                {
                    "n": int(row.point_no), "when": "after", "title": "Turning point",
                    "text": f"{event} {short(names[loser - 1])}'s chance: "
                    f"{before:.0%} → {after:.0%}.",
                }
            )  # fmt: skip
        elif event and " set " in event and " takes " in event:
            out.append(
                {"n": int(row.point_no), "when": "after", "title": "Set over", "text": event}
            )
    return out


def coach_report(review: dict, record: dict, names, score: str, winner: int) -> dict:
    """The match in three sentences, and the three changes that would have mattered most."""
    loser = review["loser"]
    W, L = short(names[winner - 1]), short(names[loser - 1])
    story = [f"{names[winner - 1]} beat {names[loser - 1]} {score}."]
    turns = sorted(review.get("turning_points", []), key=lambda g: g["swing"])
    if turns:
        t = turns[0]
        found = re.match(r"Sets (\d+)-(\d+), games (\d+)-(\d+)\. (.*)", t["context"])
        set_no = ORDINAL[int(found[1]) + int(found[2])]
        where = (
            f"in the {set_no}-set tiebreak"
            if found[5] == "Tiebreak"
            else f"at {found[3]}-{found[4]} in the {set_no} set"
        )
        what = t["what"].replace(names[0], short(names[0])).replace(names[1], short(names[1]))
        story.append(
            f"It turned {where}: {what}, and {L}'s chance fell from {t['peak']:.0%} to {t['end']:.0%}."
        )
    chance = review.get("chance_given_stats")
    if chance is not None and chance >= 0.5:
        story.append(
            f"{L} served well enough to win, so this one was lost on the big points, not the serve."
        )
    elif chance is not None:
        sp = review["serve_points_won"]
        story.append(
            f"On serve, {W} won {sp[winner - 1]:.0%} of points and {L} {sp[loser - 1]:.0%}: "
            "that gap decided it."
        )
    big = record[loser]
    if big["chances"]:
        story.append(
            f"{L} won {big['won']} of {big['chances']} break, set and match points; "
            f"{W} won {record[winner]['won']} of {record[winner]['chances']}."
        )

    changes = []
    for s in review.get("stats", []):
        if s.get("attempts") is None:
            continue
        hurts = s["good_day_chance"] < review["chance_given_stats"] - 0.0005
        if chance is not None and chance >= 0.5 or hurts or s["needed"] is None:
            continue
        extra = int(np.ceil((s["needed"] - s["actual"]) * s["attempts"] - 1e-9))
        if extra <= 0:
            continue
        verb = "Land" if s["stat"] == "first serves in" else "Win"
        what = "first serves" if s["stat"] == "first serves in" else s["stat"].replace(" won", "")
        changes.append(
            {
                "text": f"{verb} {extra} more of {L}'s {s['attempts']} {what}",
                "detail": f"{L} managed {s['successes']}; {s['successes'] + extra} would have "
                f"made {L} the favourite.",
                "extra": extra,
                "share": extra / s["attempts"],
            }
        )
    changes.sort(key=lambda c: c["share"])
    return {"story": story, "changes": changes[:3]}
