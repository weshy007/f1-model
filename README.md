# f1-mvp: Formula 1 podium predictor

`f1-mvp` predicts the top three finishers of a Formula 1 Grand Prix. It makes the prediction after the last session
before the race (qualifying, or the Sprint on Sprint weekends) and can learn from the whole weekend:

- **Practice 1, 2 and 3**: each driver's best lap and long-run pace
- **Qualifying**: position and gap to pole
- **Sprint weekends**: Sprint Qualifying pace and the Sprint result
- **Form**: weighted results of the driver and the team in earlier races

All data comes from [FastF1](https://github.com/theOehrly/Fast-F1). Which of these inputs the model uses is decided
on a held-out season, and it is tested once on a later season it never saw; see [Accuracy](#accuracy) for the
result. In short: it matches, but does not beat, the qualifying order at picking the podium, and adds a calibrated
podium and win chance for every driver.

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

They can also go in a `.env` file in the project folder (ignored by git); variables set in the shell take precedence.
Without them the practice features are empty for every weekend not already in the local cache. Set them and run `f1-mvp fetch` again: weekends
saved without lap timing are downloaded again.

## Usage

```bash
uv run f1-mvp fetch                          # download 2022 to this season (cached; re-run after each weekend)
uv run f1-mvp fetch --years 2025 2026        # only some seasons
uv run f1-mvp list                           # stored weekends: Sprint or not, race run, lap timing present

uv run f1-mvp dataset                        # write the typed training set and its card to data/processed/
uv run f1-mvp train                          # select, evaluate and save the model to models/

uv run f1-mvp predict                        # podium of the latest stored weekend
uv run f1-mvp predict --year 2026 --round 21 # a given weekend (race run or still to come)
uv run f1-mvp predict --update               # download this season's latest sessions first

uv run f1-mvp track --update                 # record predictions before races, score them after
uv run f1-mvp backtest                       # walk-forward check: predict every past race from earlier races only
```

FastF1 allows 500 requests per hour, so the first full `fetch` stops partway (about 19 weekends with lap timing per
hour): the weekends downloaded so far are kept, and running the same command an hour later continues where it
stopped.

`dataset` and `train` take `--train-until`, `--validation` and `--test` to move the split seasons (defaults
2024 / 2025 / 2026). `predict` uses the model saved by `train` for races after the last one it was trained on; for a
race it has already seen, it refits the same configuration on the earlier races only (`--fresh` ignores the saved
model).

Example output (a past race, so the saved configuration is refitted on the 111 races before it):

```text
$ uv run f1-mvp predict --year 2026 --round 20
2026 round 20 São Paulo Grand Prix (conventional weekend)
Model: gbm depth=3 leaf=20 -practice fitted on the 111 races before this one

Predicted podium:
  P1  NOR  McLaren                podium 88.2%   win 62.2%   (qualified P1)
  P2  RUS  Mercedes               podium 75.4%   win 12.9%   (qualified P2)
  P3  ANT  Mercedes               podium 54.8%   win  8.5%   (qualified P3)

Next most likely:
      LEC  Ferrari                podium 40.1%
      HAD  Red Bull Racing        podium 19.7%
      HAM  Ferrari                podium 15.3%

Starting-grid podium (baseline): NOR-ANT-LAW
Actual podium:                   NOR-VER-HAD
```

### Predicting an upcoming race

Run `uv run f1-mvp predict --update` after qualifying (and on Sprint weekends after the Sprint). The weekend is
saved with an empty race result and predicted with the saved model; it is downloaded again once the race has run.
Retrain (`f1-mvp train`) from time to time so the model learns from the latest races.

### Scoring races as they are run

The test season above has been looked at, so it is no longer a clean test. Races that have not been run are:
`f1-mvp track --update` downloads the latest sessions and, for every weekend whose qualifying is done but whose
race is not, records the saved model's prediction in `models/ledger.csv` with a timestamp and the model file's
hash. Once the race has run, the recorded probabilities (never recomputed ones) are scored against the result and
the qualifying and grid baselines. A race that has already run is never recorded.

The window between qualifying and the race is about a day, so run it on a schedule, for example every two hours
with cron (`crontab -e`):

```text
17 */2 * * * cd /path/to/f1_mvp && ~/.local/bin/uv run f1-mvp track --update > models/track.log 2>&1
```

Do not retrain while the ledger is running: its point is to score one frozen model.

## How it works

```text
FastF1 ──► data.py ──► data/weekends/*.csv ──► schema.py ──► features.py ──► dataset.py ──► training.py ──► P1/P2/P3
                                              (types, checks)                (splits)       (select, test, save)
```

| Module | What it does |
|---|---|
| `src/f1_mvp/data.py` | Loads each weekend's sessions with FastF1 and flattens them to one row per driver: best-lap and long-run gap (%) in each practice session and Sprint Qualifying, qualifying position and gap to pole, Sprint result, race grid and result |
| `src/f1_mvp/schema.py` | The data contract: column types (nullable `Int8` positions, `float32` gaps) and checks run on every load (one row per driver, unique qualifying and finishing positions, no result for a race not yet run, ...). Maps team names across renames (AlphaTauri → RB → Racing Bulls) to one constructor |
| `src/f1_mvp/features.py` | Turns the rows into features. Positions become within-weekend percentiles (0 = best, 1 = worst). Form is an exponentially weighted average of earlier races only (half-life 4 races) |
| `src/f1_mvp/dataset.py` | The training set: features, targets and a split label per row, saved as Parquet with a dataset card (sizes, class balance, missing values, content hash) |
| `src/f1_mvp/training.py` | Model selection, feature-group selection, the single test evaluation and the saved model |
| `src/f1_mvp/tracking.py` | The prediction ledger: records predictions before races, scores them after |
| `src/f1_mvp/evaluation.py` | Per-race scores, baselines, bootstrap intervals and calibration |
| `src/f1_mvp/model.py` | The model: P(podium) picks the three drivers, P(win) puts them in order. Also the walk-forward backtest |
| `src/f1_mvp/cli.py` | The `f1-mvp` command |

Feature groups:

| Group | Features |
|---|---|
| Practice | best-lap rank in FP1, FP2, FP3 and Sprint Qualifying; mean rank; long-run rank; team's mean rank |
| Qualifying | qualifying position, gap to pole |
| Sprint | Sprint weekend flag, Sprint finishing position (a retirement counts as last), places gained in the Sprint |
| Form | driver and team average finishing position, driver and team podium rate, driver qualifying form |

Decisions worth knowing:

- **The starting grid is not a feature.** The official grid (after penalties) is published shortly before the race,
  after the moment the model predicts, so training on it would teach the model something it cannot know at
  prediction time. The grid is kept only as a baseline.
- **The qualifying gap is measured in the segment that decided the order.** When conditions change between Q1, Q2
  and Q3 (rain, track evolution), each driver's last timed lap is carried to Q3 conditions using the drivers who ran
  in both segments. Using the best lap of the session put the pole sitter behind slower drivers on 16 weekends.
- **Sessions that did not happen** (FP2 and FP3 on Sprint weekends, a Sprint on a normal weekend) are left missing;
  the models handle missing values.

### Training set and splits

`f1-mvp dataset` writes one row per driver per weekend (2,279 rows, 112 races) with fixed season splits. A race is
never split across sets, and every validation and test race comes after every training race:

| Split | Seasons | Races | Rows | Podium rate | Used for |
|---|---|---|---|---|---|
| train | 2022–2024 | 68 | 1,359 | 15.0% | fitting |
| validation | 2025 | 24 | 480 | 15.0% | choosing the model, its settings and its feature groups |
| test | 2026 | 20 | 440 | 13.6% | the final report |
| inference | not run yet | – | – | – | predicting |

2026 brought new cars and power units, so the test season is also a test of how the model copes when the field
reshuffles.

### Training protocol (`f1-mvp train`)

1. **Model selection.** 13 candidates (logistic regression and gradient boosting at several settings, each with and
   without per-race normalisation, plus a qualifying-only baseline) are fitted on train and scored on validation.
   The lowest validation log-loss of P(podium) plus P(win) wins: log-loss rewards honest probabilities and is far
   less noisy than hit counts on 24 races.
2. **Feature-group selection.** Groups are removed one at a time while that lowers the validation log-loss by more
   than 0.01.
3. **Test.** The chosen model is refitted on train + validation and scored on the 2026 races, with 95% bootstrap
   intervals over races and paired comparisons with the baselines.
4. **Final model.** Refitted on every finished race and saved to `models/podium_model.joblib`, with the full report
   in `models/report.json`.

## Accuracy

Chosen on validation: gradient boosting (depth 3) on qualifying, Sprint and form. **Practice pace was dropped**:
with it, the 2025 validation log-loss was worse (1.242 against 1.194). The data contains practice for every weekend;
it simply adds nothing that qualifying does not already show.

On the 2026 test season (20 races), against two baselines that take the first three in qualifying or on the grid:

```text
                              model   qualifying order   starting grid
podium drivers right (of 3)    1.70               1.75            1.80
exact positions right (of 3)   0.80               1.00            1.00
winner right                   60%                70%             70%
podium log-loss                0.223  (95% interval 0.191 to 0.256)
```

What this shows:

- **The model does not beat qualifying order.** The differences are within noise (model minus qualifying order:
  podium drivers −0.05, 95% interval −0.35 to +0.20; winner −10 points, −30 to +10). On 20 races a real difference of
  a few points cannot be detected either way.
- **Qualifying holds almost everything that is known before the race.** Without the qualifying features the
  validation log-loss rises by half (1.19 to 1.81); every other group changes it by about 0.02.
- **What it adds is probabilities.** A podium and win chance for every driver, which a qualifying order cannot
  give. On test, drivers given 50–70% finished on the podium 58% of the time and those given 70–100% 70% of the
  time; in the 5–30% range the outsiders did better than predicted.
- **Model choice on these data is not settled.** The chosen model and the protocol were revised once after the test
  season had been looked at (feature-group selection was added and the qualifying gap fixed), so these test figures
  are slightly optimistic. Validation and test disagree in places: the qualifying-only baseline picks the winner in
  67% of validation races against 50% for the chosen model.

## Tests

```bash
uv run pytest
```

The tests run without network access. They use synthetic sessions and a synthetic season with a planted signal, and
they check for leakage: a weekend's features must not change when its own race result changes, and the backtest
must never train on the race it predicts.

## Limits

- Practice pace is taken as is: fuel load, tyre compound and engine modes are not modelled, and wet or red-flagged
  sessions distort it. This is the likely reason practice adds nothing over qualifying.
- Retirements, first-lap incidents and strategy are not predicted. They are the main source of error.
- 2025 Miami has no qualifying lap times in the timing data; its qualifying gap is missing.
- In the first races after a big rule change (2022, 2026), earlier form says less than usual.
- 20 test races are too few to tell apart methods that differ by a few percentage points.
