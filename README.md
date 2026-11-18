# F1 MVP: does practice pace beat form for predicting qualifying?

**The theory.** In F1 Fantasy your lineup locks at the start of Qualifying (Sprint weekends: at the start of
the Sprint), so the grid is unknown when you pick. What you *do* know is recent form and Friday/Saturday
practice. If practice pace predicts the qualifying order clearly better than form alone, it is worth building a
pace-based model (and it is also how car upgrades show up before the lock). If not, it is not.

This MVP answers that one question with about 400 lines. It does not build a fantasy predictor yet.

| File | What it does |
|---|---|
| `fetch_openf1.py` | Downloads sessions, practice laps, qualifying/race/sprint results, grids and drivers from [OpenF1](https://openf1.org) (free, no key, 2023 onwards) and writes `weekends.csv` |
| `fetch_fastf1.py` | The same `weekends.csv` from [FastF1](https://github.com/theOehrly/Fast-F1) (MIT licence): no live-session lockout, and data from 2018 so 2022 can be included |
| `theory_test.py` | Qualifying order: does practice pace beat form? Leakage-free predictors, walk-forward, per-session table, verdict |
| `race_test.py` | **The real target:** predicts RACE and SPRINT finishing order at three moments (before practice, at the lineup lock, after qualifying) and measures what each extra piece of information is worth |
| `predict_race.py` | **Replay a past race:** predicts it using only what was known before the event, then compares driver by driver with the real result |
| `selftest.py` | Runs everything against a fake OpenF1 server with a planted signal and a no-signal control. No internet needed |

## Which data source?

| | OpenF1 (`fetch_openf1.py`) | FastF1 (`fetch_fastf1.py`) |
|---|---|---|
| Install | nothing extra | `pip install fastf1` |
| History | 2023 onwards | 2018 onwards (2022 reset year included) |
| During a race weekend | **locked (HTTP 401) while a session is live**; use `--wait 90` or retry later | not affected |
| Speed | rate limit 30 requests/min | downloads per session, cached; slower on first run |

Both write the same file, so `theory_test.py` and `race_test.py` do not care which one you used. **Use one source for
all years** (team names differ slightly between the two, which affects carry-over form): to compare, write to a
separate file, e.g. `python fetch_fastf1.py --out weekends_fastf1.csv`, then `python theory_test.py --data weekends_fastf1.csv`.

## Run it

```bash
pip install pandas numpy scipy requests

python selftest.py          # 5 seconds, no internet: proves the pipeline works
python fetch_openf1.py      # first run ~20 minutes (OpenF1 allows 30 requests/min); results are cached
# or: pip install fastf1 && python fetch_fastf1.py
python theory_test.py       # qualifying-order test (re-run any time; it reads weekends.csv)
python race_test.py         # race and Sprint prediction by information moment
```

Useful options: `python fetch_openf1.py --years 2025 2026` for a quicker first look (~8 minutes).
Run `fetch_openf1.py` again after each race weekend; only new weekends are downloaded. If you fetched with an earlier
version, run it once more: it adds the race grid and Sprint results (a few minutes, everything else is cached).

## Replay a past race and see how good the prediction was

```bash
python predict_race.py                       # the most recent race in weekends.csv
python predict_race.py --list                # every weekend you can replay
python predict_race.py --year 2026 --round 12
python predict_race.py --sprint              # the most recent Sprint instead
python predict_race.py --save                # also writes prediction_<year>_r<round>.csv
```

It prints, for every driver, the actual finish next to the predicted finish at three moments (`pre` = before practice,
`lock` = after practice before qualifying, `post` = after qualifying), plus an error column (`--stage` picks which one).
Then a scorecard against the plain starting grid (the benchmark): rank correlation, average places off, share within
±2 places, podium and top-10 hits, and whether the winner was right. Finally, how this race compares with every other
weekend ("better than 63% of weekends") and the biggest misses. Retirements are listed but not scored.

Only earlier weekends are used for training and only information available at each moment is used, so it is an honest
"what would I have predicted". Re-run `fetch_openf1.py` / `fetch_fastf1.py` once so `weekends.csv` has the event names.

## What you will see (theory_test.py)

Three tables (all weekends / latest season / first 3 rounds of each season), each with, per predictor:

- **quali order**: rank correlation between the predicted and real qualifying order (1.0 = perfect)
- **places off**: average distance between predicted and real grid slot
- **top-10 hit**: share of the real top 10 that the predictor also put in its top 10
- **pole hit**: how often it picked the pole sitter
- **vs race**: the same predicted order against the race finishing order

After the three tables, a fourth shows **which practice session carries the signal** (FP1, FP2, FP3, Sprint
Qualifying), each compared with form on the weekends that have it.

Predictors: `form_carry` (form carried over from last season), `form_season` (form restarted each season, which is
what a rules reset like 2026 forces), `practice_pace`, a 50/50 `blend`, and `ridge(form+pace)` learned walk-forward.

Then the verdict, from the paired weekend-by-weekend difference between the ridge model and the better form baseline:

| Verdict | Meaning | Next step |
|---|---|---|
| SUPPORTED | gain of at least 0.05 and its 95% interval is above zero | build the pace model (long-run pace, fuel/tyre adjustment), then the fantasy-points simulation |
| WEAK | helps, but less than 0.05 | consider only if cheap; look at the 2026 and early-round rows first |
| INCONCLUSIVE | within noise | fetch more seasons before deciding |
| NOT SUPPORTED | worse than form | stop; practice best-laps are too crude, which would point at long-run pace instead |

Read the "latest season" and "first 3 rounds" tables too: the 2026 car reset is exactly where `form_carry` should
look worst and practice should help most.

## Limits (read before trusting the verdict)

- **Crude pace measure.** A driver's best practice lap ignores fuel load, tyre compound and engine modes, and wet
  or red-flagged sessions distort it. A "no" here does not rule out better pace features; a "yes" is a real signal.
- **Data starts in 2023 with OpenF1.** Use `fetch_fastf1.py` to include 2022 (the last big rules reset) and earlier.
- **Sprint weekends** use Practice 1 + Sprint Qualifying as the pre-lock information; the Sprint race itself is not used.
- **It predicts qualifying, not fantasy points.** Race pace, retirements and the F1 Fantasy scoring come later.
- **No news or upgrade announcements.** Upgrades only show up through practice pace here.
- OpenF1 is free for personal, non-commercial use (CC BY-NC-SA). The Live Pulse API was not used: it is a paid
  RapidAPI service aimed at live data.

## race_test.py: how to read it

Predictors, by when you could run them:

| Name | Information | Moment |
|---|---|---|
| `A: form only` | recent race and qualifying form of driver and team | before practice |
| `B: form+practice` | A + practice best-lap pace | after practice, before qualifying (the lineup lock) |
| `C: grid only` | the starting grid, nothing else | after qualifying: **the benchmark to beat** |
| `C: grid+form+practice` | everything | after qualifying |

Columns: **order** is rank correlation with the real finishing order (retirements excluded); **winner / podium / top-10**
are hit rates for the predicted winner, top 3 and top 10. The "worth of each piece" lines are paired by weekend with a
95% interval and flagged `real`, `within noise` or `worse`.

The Sprint table scores the race-trained models on Sprint weekends, with the Sprint grid (the Sprint Qualifying order)
in place of the race grid. There are only about 17 Sprint weekends in 2023-2026, so read it loosely.

Not covered yet: retirement probabilities, win/podium probabilities, and the F1 Fantasy scoring.

## If OpenF1 says "denied access (401)"

OpenF1 blocks its API while a live F1 session is running, so it fails during race weekends (Friday to Sunday). Nothing is
wrong with your files and your cache is safe. Retry after the session, run `python fetch_openf1.py --wait 90`
(it retries every minute for up to 90 minutes), set `OPENF1_TOKEN` if you have an access token, or use `fetch_fastf1.py`.
