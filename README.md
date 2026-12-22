# Tennis match prediction

A model that estimates who will win a tennis match after every point, and explains itself:

- **Win probability:** calibrated, so matches given 70% are won about 70% of the time.
- **Drivers:** what is pushing the probability each way, plus the model's SHAP values.
- **Counterfactuals:** "if Sinner won 58% of second-serve points from here instead of the expected 50%, his win chance would rise by about 9 points."

**Demo:** replay a historical match and watch the probability and the "what would have changed it" panel update point by point.

**Scope of the first version:** men's singles, historical matches, runs locally.

## Status

- [x] **1. Data:** download, clean, build the master dataset
- [x] **2. Baselines:** Elo and a Markov model
- [x] **3. Model:** features and LightGBM
- [x] **4. Explanations:** calibration, SHAP, counterfactuals
- [x] **5. API:** FastAPI replay endpoint
- [x] **6. Demo page**

## Run the demo

```bash
uv run uvicorn tennis_wp.api:app
```

Open <http://127.0.0.1:8000>. There are two views:

**Match story** (`/`), for anyone who knows tennis:
- **The main screen is a low-poly 3D court on a floating island.** The players play out each point with its real rally length and ending: aces, winners, errors into the net or long, double faults.
- **The court changes with the surface** (clay, grass or hard), and the scoreboard in the scene shows the live score.
- **Drag to turn the court and scroll to zoom.**
- **The sidebar tells the story in plain words:**
  - the score, and the stakes ("Championship point for Sinner")
  - who is ahead, as a tug-of-war bar and "about 9 in 10"
  - why, in one sentence
  - what just happened
  - a momentum strip
- **Playback pauses at big moments** with a short card.
- **A coach report appears at the end:** the match in four sentences, what would have changed it as point counts (e.g. "Win 7 more of Alcaraz's 57 second-serve points"), and the key games to rewatch.

**Analyst view** (`/analyst.html`): the full dashboard with probabilities, drivers, SHAP values, what-ifs and every point as a table.

Links can open a match at a point, e.g. `?match=<id>&point=264`. Add `&autoplay=1` to start playing straight away.

The demo needs the steps under [Setup](#setup) to have been run once.

## Results

**Final test:** 775 matches from 2025-26, scored once after the model was finished (`reports/test_metrics.json`). Every match counts equally.

| Model | Log loss | Brier | Accuracy over all points |
| --- | --- | --- | --- |
| Elo only | 0.579 | 0.197 | 70.1% |
| Score only (equal players) | 0.473 | 0.154 | 78.1% |
| Elo + Markov | 0.414 | 0.134 | 80.5% |
| Live Markov (adds in-match serve stats) | 0.400 | 0.128 | 81.4% |
| **LightGBM, calibrated** | **0.396** | **0.127** | **81.4%** |

| Share of match played | 0% | 10% | 25% | 50% | 75% | 90% |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM accuracy | 69% | 72% | 74% | 81% | 87% | 92% |

- **LightGBM's probabilities are the best**, but only slightly better than the live Markov model's, and their accuracy is equal. Most of the predictive power comes from the Markov and Elo work.
- **Calibration holds on new data:** in every 10-point band, predicted and actual win rates are within about 3 points.
- **The 2024 validation results were almost the same** (LightGBM 0.388 log loss, 81.6%; `reports/metrics.json`), so the model generalises rather than fitting one year.
- **These are well-known players** in matches someone chose to chart, so expect lower accuracy on the full tour.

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

Modules in `src/tennis_wp/`, one job each:

| File | Milestone | Job |
| --- | --- | --- |
| `download.py` | 1 | Fetch raw files from pinned versions |
| `clean.py` | 1 | Clean points and results separately |
| `build_master.py` | 1 | Join, verify, write the master dataset |
| `elo.py` | 2 | Pre-match ratings, overall and by surface |
| `markov.py` | 2 | Score and serve strength to win probability |
| `features.py` | 3 | Point-by-point features |
| `train.py` | 3 | Train and compare with baselines |
| `explain.py` | 4 | Calibration, drivers, SHAP, counterfactuals |
| `replay.py` | 4 | Precompute every point of the test matches for the demo |
| `review.py` | 4 | Post-match review: what was needed, turning games |
| `story.py` | 6 | Plain-language layer: captions, stakes, big moments, coach report |
| `evaluate.py` | 4 | One-time score on the test split |
| `api.py` | 5 | Serve replays and the demo page |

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
| `tourney_id`, `match_num` | Key of the official result, used to look up Elo |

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
| `train` | to end of 2023 | 5,630 |
| `calib` | 2024 | 660 |
| `test` | 2025 onwards | 775 |

### Known problems in the raw data

All found by profiling the real files:

1. **Rows are out of order** in 1,470 matches. Sort by `match_id` and `Pt`.
2. **Duplicate points** in 11 matches. Drop exact duplicate rows first. Eight matches still have two different versions of the same point; drop those matches.
3. **Some charts are incomplete.** Never take the winner from the last charted point; take it from the ATP results.
4. **Some metadata rows are broken:** one repeated `match_id`, one bad date, shifted columns, and 33 blank `Best of` values. 33 matches have no points.
5. **`Best of` and `Surface` can be wrong.** Take the surface from the ATP file, and `best_of` from the finished score: the ATP value is also wrong for 12 matches.
6. **Uncharted points:** a first-serve code of `S`, `R`, `P` or `Q` on its own means only the point's winner is known (about 14,700 points). This is not a missed serve.
7. **Names differ between sources** in accents, hyphens and spaces. Compare a simplified form, not the raw text.
8. **ATP dates are tournament start dates,** not match dates. Join on the pair of players plus a date window of 3 days before to 21 days after, then prefer the same round.
9. **A few events use short sets** (Next Gen Finals, first to 4 games). They are kept, but a standard Markov model gets their scores wrong, so ours has a separate format for them.
10. **One match was charted twice** under different dates. Keep one copy.
11. **Tiebreak scores can look like normal ones.** `15-14` in a long tiebreak means 15 points, not one. Always check `is_tiebreak`.

### Expected results

With these rules, `build_master.py` gives:

- **7,065 matches** whose set scores, rebuilt from the points, exactly equal the official score.
- **1,225,287 points.**
- Player 1 wins **52.6%** of matches.
- In every match, the last point was won by the match winner.

Serve counts were also compared with the Match Charting Project's own totals: serve points, first serves in, aces and double faults each agree for more than 99% of the player-match rows compared.

`tests/test_dataset.py` checks the sizes, so a change in the cleaning rules shows up as a failing test.

## Modelling approach

1. **Elo** (`elo.py`): each player's strength before the match. The average of an overall rating and one for the surface, both with `K = 32`.
2. **Markov model** (`markov.py`): turns the score and each player's chance of winning a serve point into a match probability. It knows the different final-set rules. Serve strengths are chosen so that it agrees with Elo at 0-0.
3. **Features** (`features.py`): the live score, Elo, break points, and first-serve %, first-serve points won and second-serve points won for each player. Each serve stat starts at the pre-match expectation and moves as points are played. The *live Markov* feature uses these live stats.
4. **LightGBM** (`train.py`): learns from those features. It is constrained so better serving never lowers your probability. The number of trees is chosen on 2022-2023, then the model is refitted on all training years.
5. **Sigmoid calibration** (`explain.py`): fitted on the 2024 `calib` matches only. The model was already well calibrated, so it changes little (`a = 1.03`). Being a straight line in log-odds, it keeps SHAP values in proportion.

### How the match story is written

`story.py` turns the numbers into sentences using fixed templates, so every sentence can be traced to the data and nothing is made up.
- **Stakes** (break, set, match and championship points) follow each event's scoring rules: 10-point final-set tiebreaks, no-ad games and short sets. Checked on every replay: the last point of each match is the winner's match point.
- **Point descriptions** come from the charting notation, decoded in `clean.py`: rally length, how the point ended, the last shot and where an error went. The player who hit a winner won the point, and the player who made an error lost it, in 99.99% of points. The few that disagree are left blank.
- **Chances in words:** under 55% is "too close to call", then "slightly ahead", "favourite", "big favourite" and "almost there", plus "about N in 10".

The 3D scene (`web/court.js`) uses [three.js](https://threejs.org) 0.170.0, saved in `web/vendor/` (MIT licence; files checked against the published package hashes), so the demo needs no internet connection or build step.

### How the explanations work

**What's driving it.** Starting from 50%, five steps each add one piece of information:
1. the score, assuming equal players
2. pre-match strength (Elo)
3. player 1's serving so far
4. player 2's serving so far
5. everything else LightGBM learned, such as breaks of serve

Steps 1-4 come from running the Markov model with more and more information. Step 5 is the gap between the live Markov model and the final calibrated probability. The steps always add up exactly to the prediction. The order matters a little: each step is measured given the ones before it.

**Model inputs (SHAP).** LightGBM's own TreeSHAP values for its 22 inputs, compared with the model's average point. They are shown under the drivers but explain the trees, not the tennis, so the drivers come first: the live Markov input alone carries about 80% of the model's gain.

**What would change it.** For each player and each serve stat, the stat is raised to a "good day" target from this point on. The model then recalculates everything that depends on it: the stat itself, and the live Markov chance built from it.
- **Target:** what the model expects now, which already accounts for this opponent and surface, plus the gap between the player's median and 75th-percentile matches in earlier charted matches. A player with fewer than 5 such matches gets the tour's gap for that surface, from training matches.
- **An earlier version** used players' raw best-match numbers as targets. That asked Sinner to win 82% of first-serve points against Alcaraz on clay, which is unrealistic, and claimed +40 points.

These counterfactuals describe what the **model** estimates with the score held fixed. They show association, not proven cause.

**Match review** (`review.py`), for a coach after the match. It shows once the replay ends, or when "Show result" is ticked:
- **What the loser needed.** The Markov model turns both players' whole-match serve stats into a win chance. Raising one of the loser's stats at a time, with everything else as it was, gives the level that would have made them favourite, and their chance on a good day. This is fair because on the 2025-26 matches, whole-match serve stats pick the winner 91% of the time. When the loser's stats already made them favourite, the review says the match was lost on the big points instead.
- **Their best moment:** the highest win chance they reached, e.g. Sinner's 99% on championship point in the 2025 Roland Garros final.
- **The games that cost them most,** measured from their best moment in each game to its end. Whole games rather than single points: at 99%, one lost point costs little, but a lost service game while serving for the match is the story.

### How leaks are prevented

`tests/test_no_leaks.py` changes every point from some moment on and checks that no feature up to that moment moves. It also checks that match results never reach pre-match values, and that player history only uses earlier dates.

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
uv run python -m tennis_wp.elo           # pre-match ratings
uv run python -m tennis_wp.features      # one row of features per point
uv run python -m tennis_wp.train         # train, compare with baselines, save the model
uv run python -m tennis_wp.explain       # fit the calibration
uv run python -m tennis_wp.replay        # precompute the demo replays (about 20 s, 118 MB)
uv run python -m tennis_wp.evaluate      # the one-time test score (already done)
uv run pytest                            # run the tests
```

Load the result:

```python
import pandas as pd

matches = pd.read_parquet("data/processed/matches.parquet")
points = pd.read_parquet("data/processed/points.parquet")
```
