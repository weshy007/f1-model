"""Shared fixtures: synthetic laps/sessions and a synthetic season with a planted signal."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from f1_mvp.data import COLUMNS, SESSION_KEYS


def make_laps(rows: list[tuple[str, int, float]], **extra) -> pd.DataFrame:
    """Laps from (driver, stint, seconds) tuples; extra columns are passed as lists."""
    frame = pd.DataFrame(rows, columns=["Driver", "Stint", "seconds"])
    frame["LapTime"] = pd.to_timedelta(frame.pop("seconds"), unit="s")
    frame["PitOutTime"] = pd.NaT
    frame["PitInTime"] = pd.NaT
    frame["Deleted"] = False
    for key, values in extra.items():
        frame[key] = values
    return frame


def make_results(drivers: list[str], teams: list[str], **columns) -> pd.DataFrame:
    frame = pd.DataFrame({"Abbreviation": drivers, "TeamName": teams})
    for key, values in columns.items():
        frame[key] = values
    return frame


def session(results=None, laps=None) -> SimpleNamespace:
    return SimpleNamespace(results=results, laps=laps)


def synthetic_world(n_weekends: int = 30, seed: int = 0, sprint_every: int = 4, pending_last: bool = False) -> pd.DataFrame:
    """Rows shaped like stored weekends. Driver skill drives practice, qualifying and race order."""
    rng = np.random.default_rng(seed)
    drivers = [f"D{i:02d}" for i in range(20)]
    teams = {d: f"Team{i // 2}" for i, d in enumerate(drivers)}
    skill = {d: -i * 0.15 for i, d in enumerate(drivers)}  # D00 is the best
    rows = []
    for w in range(n_weekends):
        year, rnd = 2022 + w // 20, w % 20 + 1
        is_sprint = sprint_every > 0 and w % sprint_every == 0
        pace = {d: skill[d] + rng.normal(0, 0.3) for d in drivers}
        quali = sorted(drivers, key=lambda d: -(pace[d] + rng.normal(0, 0.15)))
        race = sorted(drivers, key=lambda d: -(pace[d] + rng.normal(0, 0.35)))
        sprint = sorted(drivers, key=lambda d: -(pace[d] + rng.normal(0, 0.35)))
        dnf = set(rng.choice(drivers, size=2, replace=False))
        pending = pending_last and w == n_weekends - 1
        finishers = [d for d in race if d not in dnf]
        for d in drivers:
            row = {
                "year": year, "round": rnd, "event": f"GP {w}", "event_date": f"{year}-01-{rnd:02d}",
                "is_sprint": is_sprint, "driver": d, "team": teams[d],
                "quali_pos": quali.index(d) + 1, "quali_gap": quali.index(d) * 0.1,
                "sprint_grid": np.nan, "sprint_pos": np.nan, "sprint_classified": False,
                "grid_pos": np.nan if pending else quali.index(d) + 1,
                "race_pos": np.nan if pending or d in dnf else finishers.index(d) + 1,
                "race_classified": not pending and d not in dnf,
                "race_done": not pending,
            }  # fmt: skip
            for key in SESSION_KEYS:
                has = key != "sq" or is_sprint
                if key == "fp2" and is_sprint:
                    has = False
                gap = max(0.0, -pace[d] + rng.normal(0, 0.2)) if has else np.nan
                row[f"{key}_best"] = gap
                row[f"{key}_long"] = gap + 1.0 if has else np.nan
            if is_sprint:
                row.update(sprint_grid=quali.index(d) + 1, sprint_pos=sprint.index(d) + 1, sprint_classified=True)
            rows.append(row)
    frame = pd.DataFrame(rows)[COLUMNS]
    # make best-lap gaps relative to the session's fastest driver, like real data
    for key in SESSION_KEYS:
        for col in (f"{key}_best", f"{key}_long"):
            frame[col] = frame[col] - frame.groupby(["year", "round"])[col].transform("min")
    return frame


def write_world(world: pd.DataFrame, data_dir: Path) -> None:
    folder = data_dir / "weekends"
    folder.mkdir(parents=True, exist_ok=True)
    for (year, rnd), g in world.groupby(["year", "round"]):
        g.to_csv(folder / f"{year}_{rnd:02d}.csv", index=False)


@pytest.fixture
def world() -> pd.DataFrame:
    return synthetic_world()


@pytest.fixture
def data_dir(tmp_path: Path, world: pd.DataFrame) -> Path:
    write_world(world, tmp_path)
    return tmp_path
