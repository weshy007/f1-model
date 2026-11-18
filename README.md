# f1-mvp: Formula 1 podium predictor

`f1-mvp` predicts the top three finishers of a Formula 1 Grand Prix. It makes the prediction after the last session
before the race and learns from the whole weekend:

- **Practice 1, 2 and 3**: each driver's best lap and long-run pace
- **Qualifying**: position and gap to pole
- **Sprint weekends**: Sprint Qualifying pace and the Sprint result
- **Form**: weighted results of the driver and the team in earlier races

All data comes from [FastF1](https://github.com/theOehrly/Fast-F1). The model is trained only on races that happened
before the one it predicts, so a backtest shows how it would have done at the time.

## Setup

You need Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

### F1 account (needed for practice data)

FastF1 reads lap timing (practice and qualifying laps) from F1's live-timing archive, which needs a free F1 account.
Results, grids, qualifying and the Sprint load without one.

```bash
export F1_USERNAME="you@example.com"
export F1_PASSWORD="..."
```

Without these variables the practice features are empty for every weekend not already in the local cache, and the
model learns from qualifying, the grid, the Sprint and form only. Set them and run `f1-mvp fetch` again: weekends
saved without lap timing are downloaded again.

## Usage

```bash
uv run f1-mvp fetch                          # download 2022 to this season (cached; re-run after each weekend)
uv run f1-mvp fetch --years 2025 2026        # only some seasons
uv run f1-mvp list                           # stored weekends: Sprint or not, race run, lap timing present

uv run f1-mvp predict                        # podium of the latest stored weekend
uv run f1-mvp predict --year 2026 --round 21 # a given weekend (race run or still to come)
uv run f1-mvp predict --update               # download this season's latest sessions first

uv run f1-mvp backtest                       # how good is it? predict every past race from earlier races only
uv run f1-mvp backtest -v --save results.csv # list every race and save the scores
```

FastF1 allows 500 requests per hour, so the first full `fetch` stops partway: the weekends downloaded so far are
kept, and running the same command an hour later continues where it stopped.

`predict` and `backtest` take `--model logreg` (logistic regression, the default) or `--model gbm` (gradient
boosting). Both commands also accept `--min-train N`, the number of earlier races needed before predicting
(default 10).

Example output:

```text
$ uv run f1-mvp predict --year 2024 --round 15
2024 round 15 Dutch Grand Prix (conventional weekend)
Model: logreg, trained on 58 earlier races

Predicted podium:
  P1  NOR  McLaren                podium 82.5%   win 49.4%   (qualified P1)
  P2  VER  Red Bull               podium 69.8%   win 20.4%   (qualified P2)
  P3  PIA  McLaren                podium 69.2%   win 17.8%   (qualified P3)

Next most likely:
      RUS  Mercedes               podium 36.0%
      LEC  Ferrari                podium 25.2%
      PER  Red Bull               podium 23.6%

Starting-grid podium (baseline): NOR-VER-PIA
Actual podium:                   NOR-VER-LEC
```

### Predicting an upcoming race

Run `uv run f1-mvp predict --update` after qualifying (and on Sprint weekends after the Sprint). The weekend is
saved with an empty race result, predicted from all earlier races, and downloaded again once the race has run.

## How it works

```text
FastF1 sessions ──► data.py ──► data/weekends/<year>_<round>.csv ──► features.py ──► model.py ──► P1 / P2 / P3
```

| Module | What it does |
|---|---|
| `src/f1_mvp/data.py` | Loads each weekend's sessions with FastF1 and flattens them to one row per driver: best-lap and long-run gap (%) in each practice session and Sprint Qualifying, qualifying position and gap to pole, Sprint grid and result, race grid and result |
| `src/f1_mvp/features.py` | Turns the rows into features. Positions become within-weekend percentiles (0 = best, 1 = worst). Form is an exponentially weighted average of earlier races only (half-life 4 races), for the driver and the team |
| `src/f1_mvp/model.py` | Two classifiers on the same features: P(podium) picks the three drivers, P(win) puts them in order. Includes the walk-forward backtest |
| `src/f1_mvp/cli.py` | The `f1-mvp` command |

Features:

| Group | Features |
|---|---|
| Practice | best-lap rank in FP1, FP2, FP3 and Sprint Qualifying; mean rank; long-run rank; team's mean rank |
| Qualifying and grid | qualifying position, gap to pole, starting position, places lost to grid penalties |
| Sprint | Sprint weekend flag, Sprint finishing position (a retirement counts as last), places gained in the Sprint |
| Form | driver and team average finishing position, driver and team podium rate, driver qualifying form |

Sessions that did not happen (FP2 and FP3 on Sprint weekends, a Sprint on a normal weekend) are left missing; both
models handle missing values.

## Accuracy

Walk-forward backtest: every race is predicted only from the races before it. The benchmark is the simplest
possible guess, the first three cars on the starting grid. The figures below cover 49 races (2022 round 11 to
2024 round 15; the first 10 races are used only for training). Lap timing was available for 2022 only, so for
2023 and 2024 the model saw qualifying, the grid, the Sprint and form, but no practice pace.

```text
                              logreg   gbm   starting grid
podium drivers right (of 3)     1.92  1.80            2.00
exact positions right (of 3)    1.12  1.08            0.98
winner right                    0.65  0.65            0.53
whole podium in order           0.06  0.04            0.08

mean Brier score of P(podium): logreg 0.069, gbm 0.078
```

What this shows:

- **The winner is where the model adds most**: 65% right against 53% for "pole sitter wins". It also gets more
  exact positions right than the grid.
- **Picking the three podium drivers is about as good as the grid, slightly worse.** Qualifying already holds most of
  what is known before the race; the model mostly reorders those drivers.
- **Logistic regression is the default** because it matches or beats gradient boosting on every measure and its
  probabilities are better calibrated (lower Brier score).
- With practice lap timing for every season (set the F1 account variables and fetch again) the model has more to
  learn from; run `uv run f1-mvp backtest` afterwards to see whether it helps.

## Tests

```bash
uv run pytest
```

The tests run without network access. They use synthetic sessions and a synthetic season with a planted signal, and
they check for leakage: a weekend's features must not change when its own race result changes, and the backtest
must never train on the race it predicts.

## Limits

- Practice pace is taken as is: fuel load, tyre compound and engine modes are not modelled, and wet or red-flagged
  sessions distort it.
- Retirements are not predicted beyond what form shows. They are the main source of error.
- Before the race the official grid (after penalties) is not yet published, so the qualifying order is used; the
  `grid_penalty` feature is learned from past races only.
- In the first races after a big rule change (2022, 2026), earlier form says less than usual.
