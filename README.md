# Tennis match prediction

A model that estimates who will win a tennis match after every point, and explains itself:

- **Win probability:** calibrated, so matches given 70% are won about 70% of the time.
- **Drivers:** the features behind each prediction (SHAP values).
- **Counterfactuals:** "if first-serve % rose from 58 to 65, win probability would rise by about X points."

**Demo:** replay a historical match and watch the probability and the "what would have changed it" panel update point by point.

**Scope of the first version:** men's singles, historical matches, runs locally.

## Status

- [x] **1. Data:** download, clean, build the master dataset
- [ ] **2. Baselines:** Elo and a Markov model *(current)*
- [ ] **3. Model:** features and LightGBM
- [ ] **4. Explanations:** calibration, SHAP, counterfactuals
- [ ] **5. API:** FastAPI replay endpoint
- [ ] **6. Demo page**

## What accuracy to expect

Accuracy depends on how much of the match has been played. A simple rule, "pick whoever is ahead", gives the numbers to beat. Measured on 3,422 charted matches from 2020 on, before the full cleaning below:

| Share of points played | Leader goes on to win |
| --- | --- |
| 10% | 61% |
| 25% | 69% |
| 50% | 78% |
| 75% | 85% |
| 90% | 92% |

Before the match, published models reach [about 66%](https://www.preprints.org/frontend/manuscript/7f1e53b1b62b3b5f570703a7a1fa90a4/download_pub) and bookmakers [about 69%](https://arxiv.org/pdf/2510.20454). A pre-match result of 80% or more almost certainly means a data leak.

Judge the model on **log loss, Brier score and a calibration plot** first, accuracy second.

## Project structure

```text
data/
  raw/mcp/          Match Charting Project files, never edited
  raw/atp/          ATP results files, never edited
  interim/          cleaned tables, before joining
  processed/        master dataset used by every later step
notebooks/          exploration only; nothing imports from here
src/tennis_wp/      all real code
tests/              pytest tests
models/             trained models
reports/            metrics and plots
web/                demo page
```

Planned modules in `src/tennis_wp/`, one job each:

| File | Milestone | Job |
| --- | --- | --- |
| `download.py` | 1 | Fetch raw files from pinned versions |
| `clean.py` | 1 | Clean points and results separately |
| `build_master.py` | 1 | Join, verify, write the master dataset |
| `elo.py` | 2 | Pre-match ratings, overall and by surface |
| `markov.py` | 2 | Score and serve strength to win probability |
| `features.py` | 3 | Point-by-point features |
| `train.py` | 3 | Train, calibrate, evaluate |
| `explain.py` | 4 | SHAP and counterfactuals |
| `api.py` | 5 | Serve precomputed replays |

`data/` and `models/` are ignored by git. Anyone can rebuild them from the scripts.

## Data sources

**1. Match Charting Project (points).** Volunteer-charted, shot-by-shot data.

- Source: <https://github.com/JeffSackmann/tennis_MatchChartingProject>
- Version checked: commit `4d704ceefc1348940b5daaab15d8c424ee21d984`
- Files: `charting-m-matches.csv`, `charting-m-points-to-2009.csv`, `charting-m-points-2010s.csv`, `charting-m-points-2020s.csv`, `data_dictionary.txt`

**2. ATP results (official scores and winners, and Elo history).** Sackmann's original `tennis_atp` repo returned 404 when checked in December 2026, so we use an archive copy.

- Source: <https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive>
- Version checked: revision `8ac86f7c62889b5d5c4cfec4c6403edcb8c5d993`
- Files: `atp/atp_matches_YYYY.csv`, 1968 to 2026. The last tournament starts on 25 May 2026.

### License

Both sources are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):

- **Credit** Jeff Sackmann / Tennis Abstract and the Match Charting Project contributors, including on the demo page.
- **Non-commercial use only.**
- **Share alike:** if you publish an adapted dataset, use the same license.

## Master dataset

Two tables in `data/processed/`, linked by `match_id`. Player names, surface and results live once in `matches`, not on every point.

### `matches.parquet`: one row per match

| Column | Meaning |
| --- | --- |
| `match_id` | Match Charting Project ID, unique |
| `date` | Match date |
| `tournament`, `round`, `surface`, `best_of` | Context |
| `final_set_code` | Raw final-set tiebreak code from the charting project: mostly `1` (tiebreak) or `0` (none), plus rarer special formats |
| `p1_name`, `p2_name` | Player 1 is whoever **served first** |
| `p1_atp_id`, `p2_atp_id` | IDs from the ATP files, used for Elo |
| `score` | Official score, winner's side first |
| `p1_won` | **Label:** 1 if player 1 won the match |
| `split` | `train`, `calib` or `test` |

### `points.parquet`: one row per point

| Column | Meaning |
| --- | --- |
| `match_id`, `point_no` | Unique together, in playing order |
| `p1_sets`, `p2_sets`, `p1_games`, `p2_games` | Score **before** the point |
| `game_score` | Such as `30-15`, **server's score first** |
| `server` | 1 or 2 |
| `is_tiebreak` | True during a tiebreak |
| `first_serve_in` | Null when the serve was not charted |
| `is_ace`, `is_double_fault` | Taken from the serve codes; null when not charted |
| `p1_won_point` | Outcome of **this** point |

`p1_won_point`, `first_serve_in`, `is_ace` and `is_double_fault` describe the current point, so a prediction made before that point must not use them. Features may only use their values from *earlier* points. No running averages belong in this dataset; those come in milestone 3.

### `atp_results.parquet`: input for Elo

In `data/interim/`. Every ATP result since 1968 in tournament order, not only the charted matches. Skip rows where `is_walkover` is true: nobody played, so ratings should not move.

### Splits

By match date, never by random rows. Points from one match are nearly copies of each other, so a random split lets the model memorise the answer.

| Split | Dates | Verified matches |
| --- | --- | --- |
| `train` | to end of 2023 | 5,631 |
| `calib` | 2024 | 660 |
| `test` | 2025 onwards | 775 |

### Known problems in the raw data

All found by profiling the real files:

1. **Rows are out of order** in 1,470 matches. Sort by `match_id` and `Pt`.
2. **Duplicate points** in 11 matches. Drop exact duplicate rows first. Eight matches still have two different versions of the same point; drop those matches.
3. **Some charts are incomplete.** Never take the winner from the last charted point; take it from the ATP results.
4. **Some metadata rows are broken:** one repeated `match_id`, one bad date, shifted columns, and 33 blank `Best of` values. 33 matches have no points.
5. **`Best of` and `Surface` can be wrong.** Prefer the ATP values.
6. **Uncharted points:** a first-serve code of `S`, `R`, `P` or `Q` on its own means only the point's winner is known (about 14,700 points). This is not a missed serve.
7. **Names differ between sources** in accents, hyphens and spaces. Compare a simplified form, not the raw text.
8. **ATP dates are tournament start dates,** not match dates. Join on the pair of players plus a date window of 3 days before to 21 days after, then prefer the same round.
9. **A few events use short sets** (Next Gen Finals, first to 4 games). They are kept, but a standard Markov model gets their scores wrong.

### Expected results

With these rules, `build_master.py` gives:

- **7,066 matches** whose set scores, rebuilt from the points, exactly equal the official score.
- **1,225,414 points.**
- Player 1 wins **52.6%** of matches.
- In every match, the last point was won by the match winner.

Serve counts were also compared with the Match Charting Project's own totals: serve points, first serves in, aces and double faults each agree for more than 99% of the player-match rows compared.

`tests/test_dataset.py` checks the sizes, so a change in the cleaning rules shows up as a failing test.

## Modelling approach

1. **Elo:** each player's strength before the match, overall and by surface.
2. **Markov model:** turns the score and each player's chance of winning a serve point into a match probability. It is the baseline, and also a feature.
3. **LightGBM:** learns from the score, Elo gap, Markov output and running match stats. It is constrained so better serving never lowers your probability.
4. **Sigmoid calibration:** fitted on `calib` only. It keeps SHAP's log-odds explanations consistent.
5. **Counterfactuals:** change one raw stat, recompute everything derived from it, predict again. Targets stay inside the player's own historical range.

Counterfactuals describe what the **model** estimates with the score held fixed. They do not prove that a change would cause a win.

## Working rules

- Work on `main`, one commit per finished step: build, review, explain it back, commit.
- Raw files are never edited by hand. Every fix lives in code.
- Every rule that protects the model from seeing the future gets a test.
- Only look at `test` results when the model is final.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # install dependencies
uv run python -m tennis_wp.download      # fetch raw data (171 MB, skips existing files)
uv run python -m tennis_wp.build_master  # build the master dataset
uv run pytest                            # run the tests
```

Load the result:

```python
import pandas as pd

matches = pd.read_parquet("data/processed/matches.parquet")
points = pd.read_parquet("data/processed/points.parquet")
```
