"""The training dataset: typed features and targets with fixed, time-ordered splits.

Splits are by season, so a race is never split across sets and every validation/test race happens
after every training race (no look-ahead through form features):

    train       2022 .. 2024   fit the models
    validation  2025           choose model kind, hyper-parameters and features
    test        2026           touched once, for the final report
    inference   races not run yet (no target), the ones to predict

2026 is a regulation reset (new cars and power units), so the test set is also a shift test: it
measures how well the model holds up when the field reshuffles, which is the hard case.

The dataset is written as Parquet (types survive: categories, nullable ints, float32) together with
``dataset_card.json`` describing its size, splits, class balance, missing values and a content hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from f1_mvp.features import FEATURE_GROUPS, FEATURES, build_features

SPLITS = ["train", "validation", "test", "inference"]
ID_COLUMNS = ["year", "round", "event", "event_date", "driver", "team", "constructor"]
CONTEXT_COLUMNS = ["t", "quali_pos", "grid_pos", "grid_pct", "race_pos", "race_classified", "race_done"]  # baselines, scoring
TARGETS = ["podium", "winner"]


@dataclass(frozen=True)
class SplitConfig:
    train_until: int = 2024
    validation: int = 2025
    test: int = 2026

    def __post_init__(self):
        if not self.train_until < self.validation < self.test:
            raise ValueError("splits must be in time order: train_until < validation < test")


def assign_split(df: pd.DataFrame, config: SplitConfig) -> pd.Series:
    """Split label per row; races without a result are 'inference' whatever their season."""
    split = pd.Series(pd.NA, index=df.index, dtype="object")
    split[df["year"] <= config.train_until] = "train"
    split[df["year"] == config.validation] = "validation"
    split[df["year"] == config.test] = "test"
    split[~df["race_done"].astype(bool)] = "inference"
    return pd.Categorical(split, categories=SPLITS, ordered=True)


def build_dataset(raw: pd.DataFrame, config: SplitConfig = SplitConfig()) -> pd.DataFrame:
    """Typed modelling table: identifiers, context for baselines, features, targets and split."""
    df = build_features(raw)
    columns = ID_COLUMNS + CONTEXT_COLUMNS + FEATURES + TARGETS
    assert len(columns) == len(set(columns)), "a column is listed twice"
    out = df[columns].copy()
    out["split"] = assign_split(out, config)
    out = out[out["split"].notna()]  # seasons outside the configured range are left out
    out = out.astype(
        {
            "year": "int16", "round": "int8", "t": "int16",
            "event": "category", "driver": "category", "team": "category", "constructor": "category",
            "quali_pos": "Int8", "grid_pos": "Int8", "race_pos": "Int8",
            "grid_pct": "float32", "race_classified": "bool", "race_done": "bool",
        }
    )  # fmt: skip
    check_splits(out)
    return out.reset_index(drop=True)


def check_splits(ds: pd.DataFrame) -> None:
    """Guard rails: no race in two splits, splits in time order, targets only where races were run."""
    per_race = ds.groupby("t", observed=True)["split"].nunique()
    if (per_race > 1).any():
        raise AssertionError(f"races split across sets: {per_race[per_race > 1].index.tolist()}")
    last = {s: ds.loc[ds["split"] == s, "t"].max() for s in ("train", "validation", "test")}
    first = {s: ds.loc[ds["split"] == s, "t"].min() for s in ("train", "validation", "test")}
    if pd.notna(last["train"]) and pd.notna(first["validation"]) and last["train"] >= first["validation"]:
        raise AssertionError("validation races must come after all training races")
    if pd.notna(last["validation"]) and pd.notna(first["test"]) and last["validation"] >= first["test"]:
        raise AssertionError("test races must come after all validation races")
    inference = ds["split"] == "inference"
    if ds.loc[inference, TARGETS].to_numpy().any():
        raise AssertionError("races without a result cannot have targets")


def card(ds: pd.DataFrame, config: SplitConfig, path: Path | None = None) -> dict:
    """Machine-readable description of the dataset (the 'dataset card')."""
    splits = {}
    for name in SPLITS:
        part = ds[ds["split"] == name]
        if part.empty:
            continue
        splits[name] = {
            "rows": len(part),
            "races": int(part["t"].nunique()),
            "seasons": sorted(int(y) for y in part["year"].unique()),
            "podium_rate": round(float(part["podium"].mean()), 4),
            "missing_rate": {f: round(float(part[f].isna().mean()), 3) for f in FEATURES},
        }
    info = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "FastF1 (F1 live timing + Jolpica results)",
        "split_config": asdict(config),
        "unit": "one row per driver per race weekend",
        "targets": {"podium": "classified in the top 3 of the Grand Prix", "winner": "won the Grand Prix"},
        "feature_groups": FEATURE_GROUPS,
        "dtypes": {c: str(t) for c, t in ds.dtypes.items()},
        "splits": splits,
    }
    if path is not None:
        info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return info


def save(ds: pd.DataFrame, config: SplitConfig, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "dataset.parquet"
    ds.to_parquet(path, index=False)
    (out_dir / "dataset_card.json").write_text(json.dumps(card(ds, config, path), indent=2))
    return path


def load(path: Path) -> pd.DataFrame:
    ds = pd.read_parquet(path)
    check_splits(ds)
    return ds
