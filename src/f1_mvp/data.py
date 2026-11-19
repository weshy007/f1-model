"""Download race weekends with FastF1 and flatten them to one row per driver per weekend.

Every session that runs before the Grand Prix is used as input:

* Practice 1/2/3 and Sprint Qualifying (or the 2023 "Sprint Shootout"): each driver's best lap and
  long-run pace, as a % gap to the fastest driver of that session.
* Qualifying: classified position and best-lap gap to pole.
* Sprint (on Sprint weekends): starting slot and finishing position.

The race itself supplies the training target (finishing position) and, once it has been run, the
official grid after penalties. Weekends whose race has not happened yet are still built (with
empty race columns) so they can be predicted.

Results come from the Jolpica (Ergast) API and work without an account. Lap timing comes from
F1's live-timing archive, which needs a (free) F1 account: set ``F1_USERNAME`` and ``F1_PASSWORD``.
Without it the pace columns are empty and the model falls back to results-only features.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_mvp import schema

log = logging.getLogger(__name__)

PRACTICE_SESSIONS = {
    "Practice 1": "fp1",
    "Practice 2": "fp2",
    "Practice 3": "fp3",
    "Sprint Qualifying": "sq",
    "Sprint Shootout": "sq",  # 2023 name for Sprint Qualifying
}
SESSION_KEYS = ("fp1", "fp2", "fp3", "sq")
LONG_RUN_MIN_LAPS = 5  # a stint needs this many clean laps to count as a long run

COLUMNS = [
    "year", "round", "event", "event_date", "is_sprint", "driver", "team",
    *[f"{s}_best" for s in SESSION_KEYS],
    *[f"{s}_long" for s in SESSION_KEYS],
    "quali_pos", "quali_gap",
    "sprint_grid", "sprint_pos", "sprint_classified",
    "grid_pos", "race_pos", "race_classified", "race_done",
]  # fmt: skip

SessionLoader = Callable[[int, int, str, bool], Any]


class RateLimited(RuntimeError):
    """FastF1's request limit (500 calls per hour) was reached; try again later."""


# --------------------------------------------------------------------------- pure transforms


def _clean_laps(laps: pd.DataFrame | None) -> pd.DataFrame:
    """Timed laps that are not in/out laps and were not deleted for track limits."""
    if laps is None or len(laps) == 0:
        return pd.DataFrame(columns=["Driver", "Stint", "seconds"])
    d = pd.DataFrame(laps)
    keep = d["LapTime"].notna()
    for column in ("PitOutTime", "PitInTime"):
        if column in d:
            keep &= d[column].isna()
    if "Deleted" in d:
        keep &= ~d["Deleted"].eq(True)
    d = d[keep].copy()
    d["seconds"] = pd.to_timedelta(d["LapTime"]).dt.total_seconds()
    return d


def best_lap_gaps(laps: pd.DataFrame | None) -> pd.Series:
    """Each driver's best lap as a % gap to the session's fastest lap (0 = fastest)."""
    d = _clean_laps(laps)
    if d.empty:
        return pd.Series(dtype=float)
    best = d.groupby("Driver")["seconds"].min()
    return (best / best.min() - 1) * 100


def long_run_gaps(laps: pd.DataFrame | None, min_laps: int = LONG_RUN_MIN_LAPS) -> pd.Series:
    """Each driver's quickest long-run pace (median lap of a stint) as a % gap to the session's best.

    Laps more than 5% slower than their stint's median (traffic, cool-down laps) are dropped first.
    Drivers without a stint of ``min_laps`` clean laps get no value.
    """
    d = _clean_laps(laps)
    if d.empty or "Stint" not in d:
        return pd.Series(dtype=float)
    d = d.dropna(subset=["Stint"])
    median = d.groupby(["Driver", "Stint"])["seconds"].transform("median")
    d = d[d["seconds"] <= median * 1.05]
    stints = d.groupby(["Driver", "Stint"])["seconds"].agg(["median", "size"])
    stints = stints[stints["size"] >= min_laps]
    if stints.empty:
        return pd.Series(dtype=float)
    pace = stints["median"].groupby(level="Driver").min()
    return (pace / pace.min() - 1) * 100


def quali_gaps(results: pd.DataFrame) -> pd.Series:
    """Qualifying pace as a % gap to pole, indexed by abbreviation, comparable across Q1/Q2/Q3.

    Conditions change between segments (rain, track evolution), so the best lap of the whole session
    can come from an earlier segment than the one that decided the order. Each driver is measured in
    the last segment they set a time in; that time is carried forward to the final segment's
    conditions with the median ratio between consecutive segments, taken over the drivers who set a
    time in both. The gap is then relative to the fastest of these equivalent times.
    """
    cols = [c for c in ("Q1", "Q2", "Q3") if c in results]
    if not cols:
        return pd.Series(dtype=float)
    times = results[cols].apply(lambda c: pd.to_timedelta(c).dt.total_seconds())
    times.index = results["Abbreviation"].to_numpy()
    times = times.loc[:, times.notna().any()]  # segments nobody set a time in
    if times.empty:
        return pd.Series(dtype=float)
    equivalent = pd.Series(np.nan, index=times.index)
    for k, col in enumerate(times.columns):
        factor = 1.0
        for a, b in zip(times.columns[k:-1], times.columns[k + 1 :], strict=False):
            both = times[a].notna() & times[b].notna()
            if both.any():
                factor *= float((times.loc[both, b] / times.loc[both, a]).median())
        last_here = times[col].notna() & times[times.columns[k + 1 :]].isna().all(axis=1)
        equivalent[last_here] = times.loc[last_here, col] * factor
    return (equivalent / equivalent.min() - 1) * 100


def parse_results(results: pd.DataFrame | None) -> pd.DataFrame:
    """Race-style results indexed by abbreviation: finishing position, classified flag, grid slot.

    ``GridPosition`` 0 means a pit-lane start; it is stored as one slot behind the last grid slot.
    """
    if results is None or len(results) == 0:
        return pd.DataFrame(columns=["team", "pos", "classified", "grid"])
    r = pd.DataFrame(results)
    r = r[~r["Abbreviation"].duplicated()].set_index("Abbreviation")
    pos = pd.to_numeric(r.get("ClassifiedPosition"), errors="coerce")  # 'R', 'D', 'W'... -> NaN
    grid = pd.to_numeric(r.get("GridPosition"), errors="coerce")
    if grid.notna().any() and (grid > 0).any():
        grid = grid.where(grid > 0, grid[grid > 0].max() + 1)
    else:
        grid = pd.Series(np.nan, index=r.index)
    return pd.DataFrame({"team": r["TeamName"], "pos": pos, "classified": pos.notna(), "grid": grid})


def parse_qualifying(results: pd.DataFrame | None) -> pd.DataFrame:
    """Qualifying classification indexed by abbreviation: position, team and gap to pole."""
    if results is None or len(results) == 0:
        return pd.DataFrame(columns=["team", "pos", "gap"])
    r = pd.DataFrame(results)
    r = r[~r["Abbreviation"].duplicated()]
    out = pd.DataFrame(
        {"team": r["TeamName"].to_numpy(), "pos": pd.to_numeric(r["Position"], errors="coerce").to_numpy()},
        index=r["Abbreviation"].to_numpy(),
    )
    out["gap"] = quali_gaps(r).reindex(out.index)
    # Drivers without a classified position (no time set) go to the back in their listed order.
    missing = out["pos"].isna()
    if missing.any():
        start = (out["pos"].max() if out["pos"].notna().any() else 0) + 1
        out.loc[missing, "pos"] = np.arange(start, start + missing.sum())
    return out


def resequence(pos: pd.Series, *tiebreaks: pd.Series) -> pd.Series:
    """Renumber positions 1..n keeping their order; ties (a disqualified driver left on the same
    position by the source) are broken by the tiebreak columns, missing values last."""
    order = pd.DataFrame({"pos": pos.astype(float), **{f"t{i}": t.astype(float) for i, t in enumerate(tiebreaks)}})
    order = order.sort_values(list(order.columns), na_position="last", kind="stable")
    return pd.Series(np.arange(1, len(order) + 1), index=order.index).reindex(pos.index).astype(float)


def build_weekend(
    year: int,
    rnd: int,
    event_name: str,
    event_date: Any,
    sessions: dict[str, Any],
    is_sprint: bool | None = None,
) -> pd.DataFrame:
    """Flatten one weekend's loaded sessions into driver rows.

    ``sessions`` maps a FastF1 session name ("Practice 1", "Qualifying", "Sprint", "Race", ...)
    to an object with ``results`` and (for practice sessions) ``laps`` attributes; missing or
    failed sessions are simply absent.
    """
    quali = parse_qualifying(getattr(sessions.get("Qualifying"), "results", None))
    race = parse_results(getattr(sessions.get("Race"), "results", None))
    sprint = parse_results(getattr(sessions.get("Sprint"), "results", None))
    race_done = bool(race["classified"].any())

    drivers = list(dict.fromkeys([*quali.index, *race.index]))
    if not drivers:
        return pd.DataFrame(columns=COLUMNS)

    frame = pd.DataFrame(index=pd.Index(drivers, name="driver"))
    frame["team"] = quali["team"].reindex(drivers).fillna(race["team"].reindex(drivers))
    for key in SESSION_KEYS:
        frame[f"{key}_best"] = np.nan
        frame[f"{key}_long"] = np.nan
    for name, key in PRACTICE_SESSIONS.items():
        laps = getattr(sessions.get(name), "laps", None)
        if laps is not None:  # "Sprint Qualifying" and "Sprint Shootout" share a key: never overwrite with nothing
            frame[f"{key}_best"] = best_lap_gaps(laps).reindex(drivers)
            frame[f"{key}_long"] = long_run_gaps(laps).reindex(drivers)

    frame["quali_pos"] = quali["pos"].reindex(drivers)
    no_quali = frame["quali_pos"].isna()  # raced without a qualifying classification
    if no_quali.any():
        start = (frame["quali_pos"].max() if frame["quali_pos"].notna().any() else 0) + 1
        frame.loc[no_quali, "quali_pos"] = np.arange(start, start + no_quali.sum())
    frame["quali_gap"] = quali["gap"].reindex(drivers)
    # a disqualified driver can share a position with another: the grid (back of it) decides, then lap time
    frame["quali_pos"] = resequence(frame["quali_pos"], race["grid"].reindex(drivers), frame["quali_gap"])
    frame["sprint_grid"] = sprint["grid"].reindex(drivers)
    frame["sprint_pos"] = sprint["pos"].reindex(drivers)
    frame["sprint_classified"] = sprint["classified"].reindex(drivers).astype("boolean").fillna(False).astype(bool)
    frame["grid_pos"] = race["grid"].reindex(drivers)
    frame["race_pos"] = race["pos"].reindex(drivers)
    frame["race_classified"] = race["classified"].reindex(drivers).astype("boolean").fillna(False).astype(bool)
    frame["race_done"] = race_done

    frame = frame.reset_index()
    frame.insert(0, "year", year)
    frame.insert(1, "round", rnd)
    frame.insert(2, "event", event_name)
    frame.insert(3, "event_date", pd.Timestamp(event_date).date().isoformat() if pd.notna(event_date) else "")
    if is_sprint is None:
        is_sprint = "Sprint" in sessions or any(PRACTICE_SESSIONS.get(n) == "sq" for n in sessions)
    frame.insert(4, "is_sprint", bool(is_sprint))
    return frame[COLUMNS]


# --------------------------------------------------------------------------- FastF1 access


def setup_fastf1(cache_dir: Path) -> None:
    """Enable FastF1's on-disk cache and quieten its logging."""
    import fastf1

    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    fastf1.set_log_level("ERROR")


def load_env(path: Path = Path(".env")) -> None:
    """Read ``KEY=VALUE`` lines from a .env file into the environment (existing variables win).

    ``F1_EMAIL`` is accepted as another name for ``F1_USERNAME``, the variable FastF1 reads.
    """
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.removeprefix("export ").split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))
    if os.environ.get("F1_EMAIL") and not os.environ.get("F1_USERNAME"):
        os.environ["F1_USERNAME"] = os.environ["F1_EMAIL"]


def has_f1_credentials() -> bool:
    return bool(os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))


def load_fastf1_session(year: int, rnd: int, name: str, laps: bool):
    """Load one FastF1 session; returns None if it cannot be loaded."""
    import fastf1

    from fastf1.exceptions import RateLimitExceededError

    try:
        session = fastf1.get_session(year, rnd, name)
        session.load(laps=laps, telemetry=False, weather=False, messages=laps)
    except RateLimitExceededError as error:
        raise RateLimited(str(error)) from error
    except Exception as error:  # noqa: BLE001 - network/data problems vary widely
        log.warning("%s round %s %s: %s: %s", year, rnd, name, type(error).__name__, error)
        return None
    if laps:
        try:
            session.laps  # noqa: B018 - raises if lap timing could not be loaded
        except Exception:  # noqa: BLE001
            return _ResultsOnly(session.results)
    return session


class _ResultsOnly:
    """Stand-in for a session whose lap data was unavailable."""

    def __init__(self, results):
        self.results = results
        self.laps = None


def event_schedule(year: int) -> pd.DataFrame:
    """The season's Grand Prix weekends with their session names and UTC start times."""
    import fastf1
    from fastf1.exceptions import RateLimitExceededError

    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except RateLimitExceededError as error:
        raise RateLimited(str(error)) from error
    rows = []
    for _, event in schedule.iterrows():
        sessions = {}
        for i in range(1, 6):
            name = event.get(f"Session{i}")
            if isinstance(name, str) and name:
                sessions[name] = pd.Timestamp(event.get(f"Session{i}DateUtc"))
        rows.append(
            {"round": int(event["RoundNumber"]), "event": str(event["EventName"]),
             "event_date": event["EventDate"], "sessions": sessions}
        )  # fmt: skip
    return pd.DataFrame(rows)


def fetch_weekend(
    year: int,
    rnd: int,
    event_name: str,
    event_date: Any,
    session_times: dict[str, pd.Timestamp],
    now: pd.Timestamp,
    loader: SessionLoader = load_fastf1_session,
    practice: bool = True,
) -> pd.DataFrame:
    """Load every session of a weekend that has already finished and build its driver rows.

    With ``practice=False`` the practice and Sprint Qualifying sessions are not requested at all.
    """
    loaded = {}
    for name, start in session_times.items():
        if name not in PRACTICE_SESSIONS and name not in ("Qualifying", "Sprint", "Race"):
            continue
        if name in PRACTICE_SESSIONS and not practice:
            continue
        if pd.isna(start) or start + pd.Timedelta(hours=3) > now:
            continue  # not finished yet
        session = loader(year, rnd, name, name in PRACTICE_SESSIONS)
        if session is not None:
            loaded[name] = session
    if "Qualifying" not in loaded:
        return pd.DataFrame(columns=COLUMNS)
    is_sprint = "Sprint" in session_times
    return build_weekend(year, rnd, event_name, event_date, loaded, is_sprint=is_sprint)


# --------------------------------------------------------------------------- local store


def weekend_path(data_dir: Path, year: int, rnd: int) -> Path:
    return data_dir / "weekends" / f"{year}_{rnd:02d}.csv"


def _is_complete(path: Path) -> bool:
    """A stored weekend is final once its race result is in (and, with an account, its lap data)."""
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    if frame.empty or not bool(frame["race_done"].any()):
        return False
    has_pace = frame[[f"{s}_best" for s in SESSION_KEYS]].notna().any().any()
    return has_pace or not has_f1_credentials()


def update(
    data_dir: Path,
    years: list[int],
    now: pd.Timestamp | None = None,
    refresh: bool = False,
    progress: Callable[[str], None] = print,
    schedule: Callable[[int], pd.DataFrame] = event_schedule,
    loader: SessionLoader = load_fastf1_session,
) -> list[Path]:
    """Download every weekend of ``years`` that has started, skipping weekends already stored complete.

    Without F1 account credentials, practice sessions stop being requested once one weekend comes
    back without lap timing: each attempt costs requests against FastF1's hourly limit for nothing.
    When that limit is reached the weekends saved so far are kept and the run stops; run it again later.
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    written: list[Path] = []
    state = {"practice": True}
    try:
        for year in years:
            _update_year(data_dir, year, now, refresh, progress, schedule, loader, written, state)
    except RateLimited:
        progress(
            f"\nFastF1's request limit (500 per hour) was reached after {len(written)} weekend(s). "
            "They are saved; run the same command again in an hour to continue."
        )
    return written


def _update_year(data_dir, year, now, refresh, progress, schedule, loader, written, state) -> None:
    """Download one season's weekends into ``data_dir``; appends saved paths to ``written``."""
    for _, event in schedule(year).iterrows():
        times = event["sessions"]
        if "Qualifying" not in times or "Race" not in times:
            continue
        if pd.isna(times["Qualifying"]) or times["Qualifying"] + pd.Timedelta(hours=3) > now:
            continue  # qualifying not run yet: nothing to predict from
        path = weekend_path(data_dir, year, event["round"])
        if not refresh and _is_complete(path):
            continue
        frame = fetch_weekend(
            year, event["round"], event["event"], event["event_date"], times, now, loader, state["practice"]
        )
        if frame.empty:
            progress(f"  ! {year} round {event['round']} {event['event']}: no qualifying results, skipped")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        written.append(path)
        has_pace = bool(frame[[f"{s}_best" for s in SESSION_KEYS]].notna().any().any())
        status = "race done" if frame["race_done"].any() else "race pending"
        progress(f"{year} round {event['round']:>2} {event['event']}: {status}, {'with lap timing' if has_pace else 'results only'}")
        if state["practice"] and not has_pace and not has_f1_credentials():
            state["practice"] = False
            progress("  (no lap timing without an F1 account: practice sessions are skipped for the rest of this run)")


def load_weekends(data_dir: Path) -> pd.DataFrame:
    """All stored weekends as one typed, validated frame, sorted chronologically (see ``schema``)."""
    files = sorted((data_dir / "weekends").glob("*.csv"))
    if not files:
        return schema.coerce(pd.DataFrame(columns=COLUMNS))
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # repair weekends stored before resequencing existed (duplicate qualifying positions)
    frame["quali_pos"] = frame.groupby(["year", "round"], group_keys=False)[["quali_pos", "quali_gap", "grid_pos"]].apply(
        lambda g: resequence(g["quali_pos"], g["grid_pos"], g["quali_gap"])
    )
    frame = schema.validate(schema.coerce(frame))
    return frame.sort_values(["year", "round", "quali_pos"]).reset_index(drop=True)
