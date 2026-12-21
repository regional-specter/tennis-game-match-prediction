from collections import defaultdict

import numpy as np
import pandas as pd

from tennis_wp.build_master import INTERIM

START = 1500.0

def expected(elo_a, elo_b):
     return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))

def k_factor(matches_played: int) -> float:
     # how far one match may move a rating
     return 32

def add_elo(results: pd.DataFrame) -> pd.DataFrame:
     ratings = defaultdict(lambda: START)
     played = defaultdict(int)
     before_w, before_l = [], []

     for w, l in zip(results["winner_id"], results["loser_id"]):
          elo_w, elo_l = ratings[w], ratings[l]

          # Save the ratings before the update, so the result can't leak into them
          before_w.append(elo_w)
          before_l.append(elo_l)

          # The less expected the win, the more both ratings move
          surprise = 1 - expected(elo_w, elo_l)
          ratings[w] = elo_w + k_factor(played[w]) * surprise
          ratings[l] = elo_l - k_factor(played[l]) * surprise

          played[w] += 1
          played[l] += 1

     return results.assign(winner_elo=before_w, loser_elo=before_l)

def add_surface_elo(rated: pd.DataFrame) -> pd.DataFrame:
     """Blend the overall rating with a rating from the same surface only."""
     parts = [add_elo(group) for _, group in rated.groupby("surface")]
     surface = pd.concat(parts)

     for side in ["winner_elo", "loser_elo"]:
          # A few matches have no surface listed: fall back to the overall rating
          surface_elo = surface[side].reindex(rated.index).fillna(rated[side])
          rated[f"{side}_blend"] = (rated[side] + surface_elo) / 2   # TODO: the average of rated[side] and surface_elo

     return rated

def evaluate(rated: pd.DataFrame, first_year: int, last_year: int) -> None:
     df = rated[rated["tourney_date"].dt.year.between(first_year, last_year)]
     p = expected(df["winner_elo_blend"], df["loser_elo_blend"])
     accuracy = (p > 0.5).mean() + 0.5 * (p == 0.5).mean()
     print(f"matches {len(df):,}  |  accuracy {accuracy:.1%}  |  log loss {-np.log(p).mean():.4f}")


def main() -> None:
     results = pd.read_parquet(INTERIM / "atp_results.parquet")
     results = results[~results["is_walkover"]]
     rated = add_elo(results)
     rated = add_surface_elo(rated)
     evaluate(rated, 2015, 2023)
     rated.to_parquet(INTERIM / "atp_elo.parquet", index=False)

if __name__ == "__main__":
     main()