"""Data contract for stored weekends: column types, team lineage and validation rules.

Raw weekends are stored as CSV (one human-readable file per weekend, cheap to append and re-download).
CSV loses types, so every load goes through :func:`coerce` and :func:`validate`:

* positions are nullable small integers (``Int8``): a retirement has no position, not position NaN.0;
* lap-time gaps are ``float32`` (percent, three significant decimals is plenty);
* identifiers are pandas ``string``; the dataset layer turns them into ``category``.
"""

from __future__ import annotations

import re

import pandas as pd

POSITION_COLUMNS = ["quali_pos", "sprint_grid", "sprint_pos", "grid_pos", "race_pos"]
GAP_COLUMNS = [f"{s}_{kind}" for kind in ("best", "long") for s in ("fp1", "fp2", "fp3", "sq")] + ["quali_gap"]
BOOL_COLUMNS = ["is_sprint", "sprint_classified", "race_classified", "race_done"]
STRING_COLUMNS = ["event", "driver", "team"]

RAW_DTYPES: dict[str, str] = {
    "year": "int16",
    "round": "int8",
    **{c: "string" for c in STRING_COLUMNS},
    **{c: "Int8" for c in POSITION_COLUMNS},
    **{c: "float32" for c in GAP_COLUMNS},
    **{c: "bool" for c in BOOL_COLUMNS},
}

# Team names differ between F1 live timing and the Jolpica results ("Red Bull Racing" / "Red Bull")
# and teams are renamed over time. Form must follow the constructor, not the name on the entry list.
TEAM_LINEAGE: dict[str, str] = {
    "red bull": "red_bull", "red bull racing": "red_bull",
    "ferrari": "ferrari", "scuderia ferrari": "ferrari",
    "mercedes": "mercedes",
    "mclaren": "mclaren",
    "aston martin": "aston_martin", "racing point": "aston_martin",
    "alpine": "alpine", "alpine f1 team": "alpine", "renault": "alpine",
    "williams": "williams",
    "haas": "haas", "haas f1 team": "haas",
    "alphatauri": "racing_bulls", "rb": "racing_bulls", "rb f1 team": "racing_bulls",
    "racing bulls": "racing_bulls", "visa cash app rb": "racing_bulls",
    "alfa romeo": "sauber", "sauber": "sauber", "kick sauber": "sauber", "stake f1 team kick sauber": "sauber",
    "audi": "sauber",
    "cadillac": "cadillac", "cadillac f1 team": "cadillac",
}  # fmt: skip


class DataValidationError(ValueError):
    """Stored data breaks the contract; the message lists every problem found."""


def constructor_id(team: str) -> str:
    """Canonical constructor for a team name; unknown names become a lower-case slug."""
    key = str(team).strip().lower()
    return TEAM_LINEAGE.get(key, re.sub(r"[^a-z0-9]+", "_", key).strip("_"))


def coerce(raw: pd.DataFrame) -> pd.DataFrame:
    """Cast stored weekends to the contract's types and add ``constructor`` and ``event_date``."""
    missing = [c for c in RAW_DTYPES if c not in raw.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    df = raw.copy()
    for column in BOOL_COLUMNS:  # CSV may give object dtype with NaN for empty files
        df[column] = df[column].astype("boolean").fillna(False)
    for column in POSITION_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        if (values.dropna() % 1 != 0).any():
            raise DataValidationError(f"{column} has non-integer positions")
        df[column] = values.round().astype("Int8")
    df = df.astype({c: t for c, t in RAW_DTYPES.items() if c not in POSITION_COLUMNS})
    df["event_date"] = pd.to_datetime(df.get("event_date"), errors="coerce")
    df["constructor"] = df["team"].map(constructor_id).astype("string")
    return df


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check the rules every stored weekend must satisfy; raise listing all violations."""
    problems: list[str] = []
    key = ["year", "round", "driver"]
    dup = df.duplicated(key)
    if dup.any():
        problems.append(f"{int(dup.sum())} duplicate driver rows, e.g. {df.loc[dup, key].iloc[0].tolist()}")

    weekend = df.groupby(["year", "round"])
    size = weekend["driver"].transform("size")
    if ((size < 15) | (size > 26)).any():
        bad = df.loc[(size < 15) | (size > 26), ["year", "round"]].drop_duplicates().values.tolist()
        problems.append(f"weekends with an implausible number of drivers: {bad[:5]}")

    q = df["quali_pos"]
    if q.isna().any() or (q < 1).any() or (q.astype("float") > size).any():
        problems.append("quali_pos must be 1..number of drivers for every row")
    if df.duplicated(["year", "round", "quali_pos"]).any():
        problems.append("quali_pos repeats within a weekend")

    classified = df[df["race_classified"]]
    if classified["race_pos"].isna().any():
        problems.append("classified race finishers without a position")
    if classified.duplicated(["year", "round", "race_pos"]).any():
        problems.append("race_pos repeats within a weekend")
    if (df["race_classified"] & ~df["race_done"]).any():
        problems.append("race_classified set on a weekend whose race is not done")

    gaps = df[GAP_COLUMNS]
    if (gaps < 0).any().any():
        problems.append("negative lap-time gaps")
    if problems:
        raise DataValidationError("; ".join(problems))
    return df
