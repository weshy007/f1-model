from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from f1_mvp import data
from tests.conftest import make_laps, make_results, session, synthetic_world, write_world


def test_best_lap_gaps_ignores_pit_and_deleted_laps():
    laps = make_laps(
        [("AAA", 1, 90.0), ("AAA", 1, 89.0), ("BBB", 1, 91.0), ("BBB", 1, 80.0), ("CCC", 1, 79.0)],
        Deleted=[False, False, False, True, False],
        PitInTime=[pd.NaT, pd.NaT, pd.NaT, pd.NaT, pd.Timedelta(seconds=1)],
    )
    gaps = data.best_lap_gaps(laps)
    assert gaps["AAA"] == pytest.approx(0.0)
    assert gaps["BBB"] == pytest.approx((91 / 89 - 1) * 100)
    assert "CCC" not in gaps  # its only lap was an in-lap


def test_best_lap_gaps_empty():
    assert data.best_lap_gaps(None).empty
    assert data.best_lap_gaps(make_laps([])).empty


def test_long_run_gaps_needs_enough_laps_and_drops_outliers():
    a = [("AAA", 2, t) for t in (95.0, 95.2, 95.4, 95.6, 95.8, 120.0)]  # 120 s cool-down lap dropped
    b = [("BBB", 1, t) for t in (96.0, 96.0, 96.0, 96.0, 96.0)]
    c = [("CCC", 1, t) for t in (90.0, 90.0)]  # too short to be a long run
    gaps = data.long_run_gaps(make_laps(a + b + c))
    assert set(gaps.index) == {"AAA", "BBB"}
    assert gaps["AAA"] == pytest.approx(0.0)
    assert gaps["BBB"] == pytest.approx((96 / 95.4 - 1) * 100)


def test_quali_gaps_follow_the_deciding_segment_when_conditions_change():
    # Q3 is wet (~10% slower): the pole sitter's Q3 lap is slower than everyone's dry Q2 lap
    res = make_results(
        ["POL", "SEC", "OUT"], ["T1", "T2", "T3"],
        Q1=pd.to_timedelta([91.0, 91.2, 91.3], unit="s"),
        Q2=pd.to_timedelta([90.0, 90.1, 90.4], unit="s"),
        Q3=pd.to_timedelta([99.0, 99.5, np.nan], unit="s"),
    )  # fmt: skip
    gaps = data.quali_gaps(res)
    assert gaps["POL"] == pytest.approx(0.0)  # pole, though 90.0 was the fastest lap of the day
    assert gaps["SEC"] == pytest.approx((99.5 / 99.0 - 1) * 100)
    # OUT's Q2 lap carried to Q3 conditions with the median Q2 -> Q3 ratio of POL and SEC
    ratio = np.median([99.0 / 90.0, 99.5 / 90.1])
    assert gaps["OUT"] == pytest.approx((90.4 * ratio / 99.0 - 1) * 100)
    assert gaps.rank().tolist() == [1, 2, 3]


def test_quali_gaps_ignore_empty_segments():
    res = make_results(
        ["AAA", "BBB"], ["T1", "T2"],
        Q1=pd.to_timedelta([91.0, 91.5], unit="s"), Q2=pd.to_timedelta([np.nan, np.nan], unit="s"),
    )  # fmt: skip
    gaps = data.quali_gaps(res)
    assert gaps["BBB"] == pytest.approx((91.5 / 91.0 - 1) * 100)


def test_parse_results_handles_retirements_and_pit_lane_start():
    res = make_results(["AAA", "BBB", "CCC"], ["T1", "T2", "T3"], ClassifiedPosition=["1", "R", "2"], GridPosition=[2, 1, 0])
    parsed = data.parse_results(res)
    assert parsed.loc["AAA", "pos"] == 1 and parsed.loc["AAA", "classified"]
    assert np.isnan(parsed.loc["BBB", "pos"]) and not parsed.loc["BBB", "classified"]
    assert parsed.loc["CCC", "grid"] == 3  # pit lane: behind the last grid slot


def test_parse_qualifying_places_drivers_without_time_last():
    res = make_results(["AAA", "BBB", "CCC"], ["T1", "T2", "T3"], Position=[2, np.nan, 1])
    parsed = data.parse_qualifying(res)
    assert parsed.loc["CCC", "pos"] == 1
    assert parsed.loc["BBB", "pos"] == 3


def _weekend_sessions(race_done: bool = True, sprint: bool = False) -> dict:
    drivers, teams = ["AAA", "BBB", "CCC"], ["T1", "T1", "T2"]
    laps = make_laps([(d, 1, 90.0 + i) for i, d in enumerate(drivers) for _ in range(6)])
    sessions = {
        "Practice 1": session(laps=laps),
        "Qualifying": session(make_results(drivers, teams, Position=[1, 2, 3])),
        "Race": session(
            make_results(drivers, teams, ClassifiedPosition=["2", "1", "R"], GridPosition=[1, 2, 3])
            if race_done
            else make_results(drivers, teams, ClassifiedPosition=[np.nan] * 3, GridPosition=[np.nan] * 3)
        ),
    }
    if sprint:
        sessions["Sprint Qualifying"] = session(laps=laps)
        sessions["Sprint"] = session(make_results(drivers, teams, ClassifiedPosition=["1", "2", "3"], GridPosition=[1, 2, 3]))
    return sessions


def test_build_weekend_rows():
    frame = data.build_weekend(2024, 5, "Test GP", "2024-05-05", _weekend_sessions())
    assert list(frame.columns) == data.COLUMNS
    assert len(frame) == 3
    row = frame.set_index("driver")
    assert row.loc["BBB", "race_pos"] == 1
    assert not row.loc["CCC", "race_classified"]
    assert row.loc["AAA", "fp1_best"] == pytest.approx(0.0)
    assert row["fp2_best"].isna().all()
    assert not frame["is_sprint"].any()
    assert frame["race_done"].all()


def test_build_weekend_sprint_and_pending_race():
    frame = data.build_weekend(2024, 5, "Test GP", "2024-05-05", _weekend_sessions(race_done=False, sprint=True))
    assert frame["is_sprint"].all()
    assert not frame["race_done"].any()
    assert frame["race_pos"].isna().all()
    assert frame["sq_best"].notna().all()
    assert frame.set_index("driver").loc["AAA", "sprint_pos"] == 1


def test_fetch_weekend_skips_sessions_that_have_not_finished():
    sessions = _weekend_sessions()
    calls = []

    def loader(year, rnd, name, laps):
        calls.append((name, laps))
        return sessions.get(name)

    now = pd.Timestamp("2024-05-04 20:00")
    times = {
        "Practice 1": pd.Timestamp("2024-05-03 12:00"),
        "Qualifying": pd.Timestamp("2024-05-04 15:00"),
        "Race": pd.Timestamp("2024-05-05 14:00"),  # tomorrow
    }
    frame = data.fetch_weekend(2024, 5, "Test GP", "2024-05-05", times, now, loader)
    assert ("Practice 1", True) in calls and ("Qualifying", False) in calls
    assert "Race" not in [c[0] for c in calls]
    assert not frame["race_done"].any()


def test_update_writes_and_skips_complete_weekends(tmp_path, monkeypatch):
    monkeypatch.delenv("F1_USERNAME", raising=False)
    sessions = _weekend_sessions()
    times = {
        "Practice 1": pd.Timestamp("2024-05-03 12:00"),
        "Qualifying": pd.Timestamp("2024-05-04 15:00"),
        "Race": pd.Timestamp("2024-05-05 14:00"),
    }
    future = {k: v + pd.Timedelta(days=60) for k, v in times.items()}
    schedule = lambda year: pd.DataFrame(  # noqa: E731
        [{"round": 1, "event": "A", "event_date": "2024-05-05", "sessions": times},
         {"round": 2, "event": "B", "event_date": "2024-07-05", "sessions": future}]
    )  # fmt: skip
    calls = []

    def loader(year, rnd, name, laps):
        calls.append(name)
        return sessions.get(name)

    now = pd.Timestamp("2024-05-10")
    written = data.update(tmp_path, [2024], now=now, progress=lambda m: None, schedule=schedule, loader=loader)
    assert written == [data.weekend_path(tmp_path, 2024, 1)]  # round 2 has not started
    calls.clear()
    assert data.update(tmp_path, [2024], now=now, progress=lambda m: None, schedule=schedule, loader=loader) == []
    assert calls == []  # complete weekend is not downloaded again
    assert len(data.update(tmp_path, [2024], now=now, refresh=True, progress=lambda m: None, schedule=schedule, loader=loader)) == 1


def test_load_weekends_roundtrip(tmp_path):
    world = synthetic_world(n_weekends=3)
    write_world(world, tmp_path)
    loaded = data.load_weekends(tmp_path)
    assert len(loaded) == len(world)
    assert loaded["race_done"].dtype == bool
    assert data.load_weekends(tmp_path / "empty").empty


def _two_weekend_schedule():
    rows = []
    for rnd in (1, 2):
        day = pd.Timestamp(f"2024-05-0{2 * rnd}")
        times = {"Practice 1": day, "Qualifying": day + pd.Timedelta(hours=20), "Race": day + pd.Timedelta(days=1)}
        rows.append({"round": rnd, "event": f"E{rnd}", "event_date": day, "sessions": times})
    return lambda year: pd.DataFrame(rows)


def test_update_stops_cleanly_on_rate_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("F1_USERNAME", raising=False)
    sessions = _weekend_sessions()

    def loader(year, rnd, name, laps):
        if rnd == 2:
            raise data.RateLimited("500 calls/h")
        return sessions.get(name)

    messages = []
    written = data.update(tmp_path, [2024], now=pd.Timestamp("2024-06-01"), progress=messages.append,
                          schedule=_two_weekend_schedule(), loader=loader)  # fmt: skip
    assert written == [data.weekend_path(tmp_path, 2024, 1)]
    assert "request limit" in messages[-1]


def test_update_stops_requesting_practice_without_lap_timing(tmp_path, monkeypatch):
    monkeypatch.delenv("F1_USERNAME", raising=False)
    sessions = _weekend_sessions()
    sessions["Practice 1"] = session(laps=None)  # lap timing unavailable
    calls = []

    def loader(year, rnd, name, laps):
        calls.append((rnd, name))
        return sessions.get(name)

    data.update(tmp_path, [2024], now=pd.Timestamp("2024-06-01"), progress=lambda m: None,
                schedule=_two_weekend_schedule(), loader=loader)  # fmt: skip
    assert (1, "Practice 1") in calls
    assert (2, "Practice 1") not in calls and (2, "Qualifying") in calls


def test_load_env_reads_file_and_maps_email(tmp_path, monkeypatch):
    for key in ("F1_USERNAME", "F1_PASSWORD", "F1_EMAIL"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text('# comment\nF1_PASSWORD="secret"\nexport F1_EMAIL=me@example.com')
    data.load_env(env)
    assert data.has_f1_credentials()
    assert os.environ["F1_USERNAME"] == "me@example.com"
    assert os.environ["F1_PASSWORD"] == "secret"


def test_load_env_does_not_override_existing(tmp_path, monkeypatch):
    monkeypatch.setenv("F1_PASSWORD", "from-shell")
    env = tmp_path / ".env"
    env.write_text("F1_PASSWORD=from-file\n")
    data.load_env(env)
    assert os.environ["F1_PASSWORD"] == "from-shell"
    data.load_env(tmp_path / "missing.env")  # no file: nothing happens
