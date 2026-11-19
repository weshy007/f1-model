"""Train, select and evaluate the podium model on the fixed splits, and save the result.

Protocol:

1. **Model selection on validation.** Every candidate (model kind x hyper-parameters x per-race
   normalisation, plus a qualifying-only baseline) is fitted on *train* and scored on *validation*.
   The candidate with the lowest validation **combined log-loss** (podium + winner) wins. The output
   is an ordered P1-P3: the podium probabilities pick the three drivers and the win probabilities
   order them, so both must be good. Log-loss is a proper scoring rule (it rewards honest
   probabilities) and far less noisy than hit counts on ~24 races.
2. **Feature-group selection on validation.** Starting from the chosen candidate, feature groups
   (practice, qualifying, Sprint, form) are removed one at a time (backward elimination) while
   removing one lowers the validation combined log-loss by more than ``MIN_GAIN``. The ablation
   table of the final feature set is reported, so the value of each kept group is visible.
3. **One test evaluation.** The chosen candidate is refitted on train + validation and scored once on
   *test*, with bootstrap intervals over races and paired differences against the baselines.
4. **Final model.** Refitted on every finished race (train + validation + test) for predicting
   upcoming races, and saved with its configuration, the dataset hash and the test report.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from f1_mvp import evaluation
from f1_mvp.features import FEATURE_GROUPS, FEATURES
from f1_mvp.model import PodiumModel


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    params: dict = field(default_factory=dict)
    normalize: bool = False
    features: tuple[str, ...] = tuple(FEATURES)

    def build(self, features: list[str] | None = None) -> PodiumModel:
        return PodiumModel(self.kind, dict(self.params), list(features or self.features), self.normalize)


def default_candidates() -> list[Candidate]:
    out = [Candidate("baseline: qualifying only", "logreg", {"C": 1.0}, True, ("quali_pct",))]
    for c in (0.03, 0.1, 0.3, 1.0):
        for norm in (False, True):
            out.append(Candidate(f"logreg C={c}{' norm' if norm else ''}", "logreg", {"C": c}, norm))
    for depth, leaf in ((2, 40), (3, 20)):
        for norm in (False, True):
            params = {"max_depth": depth, "min_samples_leaf": leaf, "max_iter": 200, "learning_rate": 0.05}
            out.append(Candidate(f"gbm depth={depth} leaf={leaf}{' norm' if norm else ''}", "gbm", params, norm))
    return out


def evaluate(model: PodiumModel, train: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Fit on ``train``, score every race of ``target``: one row per race."""
    model.fit(train)
    return evaluation.score_races(model.predict_races(target))


SELECTION_METRIC = "combined_logloss"


def _summary(per_race: pd.DataFrame) -> dict:
    out = {m: float(per_race[m].mean()) for m in evaluation.METRICS}
    out[SELECTION_METRIC] = out["podium_logloss"] + out["winner_logloss"]
    return out


def select(ds: pd.DataFrame, candidates: list[Candidate]) -> pd.DataFrame:
    train, val = ds[ds["split"] == "train"], ds[ds["split"] == "validation"]
    rows = []
    for cand in candidates:
        per_race = evaluate(cand.build(), train, val)
        rows.append({"candidate": cand.name, **_summary(per_race)})
    table = pd.DataFrame(rows).set_index("candidate")
    return table.sort_values(SELECTION_METRIC)


def ablation(ds: pd.DataFrame, cand: Candidate) -> pd.DataFrame:
    """Validation scores of the chosen candidate with each feature group removed."""
    train, val = ds[ds["split"] == "train"], ds[ds["split"] == "validation"]
    rows = [{"features": "all", **_summary(evaluate(cand.build(), train, val))}]
    for group, columns in FEATURE_GROUPS.items():
        kept = [f for f in cand.features if f not in columns]
        rows.append({"features": f"without {group}", **_summary(evaluate(cand.build(kept), train, val))})
    table = pd.DataFrame(rows).set_index("features")
    table["logloss_change"] = table[SELECTION_METRIC] - table.loc["all", SELECTION_METRIC]
    return table


MIN_GAIN = 0.01  # combined log-loss a group must save on validation to be dropped


def select_groups(ds: pd.DataFrame, cand: Candidate, min_gain: float = MIN_GAIN) -> tuple[Candidate, list[dict]]:
    """Backward elimination of feature groups on validation; returns the reduced candidate and the steps."""
    train, val = ds[ds["split"] == "train"], ds[ds["split"] == "validation"]
    current = cand
    score = _summary(evaluate(current.build(), train, val))[SELECTION_METRIC]
    steps = [{"step": "start", "features": len(current.features), SELECTION_METRIC: score}]
    while True:
        trials = {}
        for group, columns in FEATURE_GROUPS.items():
            kept = tuple(f for f in current.features if f not in columns)
            if kept == current.features or not kept:
                continue
            trials[group] = (kept, _summary(evaluate(current.build(list(kept)), train, val))[SELECTION_METRIC])
        if not trials:
            break
        group, (kept, trial_score) = min(trials.items(), key=lambda kv: kv[1][1])
        if score - trial_score <= min_gain:
            break
        current = replace(current, name=f"{current.name} -{group}", features=kept)
        score = trial_score
        steps.append({"step": f"drop {group}", "features": len(kept), SELECTION_METRIC: score})
    return current, steps


def test_report(ds: pd.DataFrame, cand: Candidate, n_boot: int = 2000, seed: int = 0) -> dict:
    """Fit on train + validation, score the test races once."""
    fit_on = ds[ds["split"].isin(["train", "validation"])]
    test = ds[ds["split"] == "test"]
    model = cand.build().fit(fit_on)
    scored = model.predict_races(test)
    per_race = evaluation.score_races(scored)
    columns = list(evaluation.METRICS) + [f"{b}_{m}" for b in ("quali", "grid") for m in ("podium_hits", "exact_positions", "winner_hit")]
    intervals = evaluation.bootstrap(per_race, columns, n_boot, seed)
    paired = {
        f"{metric} vs {base}": evaluation.paired_difference(per_race, metric, f"{base}_{metric}", n_boot, seed)
        for base in ("quali", "grid")
        for metric in ("podium_hits", "winner_hit")
    }
    return {
        "races": int(len(per_race)),
        "intervals": intervals,
        "paired": paired,
        "calibration": evaluation.calibration(scored),
        "per_race": per_race,
    }


@dataclass
class TrainResult:
    candidate: Candidate
    selection: pd.DataFrame
    ablation: pd.DataFrame
    test: dict
    model: PodiumModel
    trained_through: tuple[int, int]
    group_steps: list[dict] = field(default_factory=list)


def run(ds: pd.DataFrame, candidates: list[Candidate] | None = None, n_boot: int = 2000, seed: int = 0) -> TrainResult:
    for split in ("train", "validation", "test"):
        if not (ds["split"] == split).any():
            raise ValueError(f"the dataset has no {split} races; check the split years")
    selection = select(ds, candidates or default_candidates())
    best_name = selection.index[0]
    best = next(c for c in (candidates or default_candidates()) if c.name == best_name)
    best, steps = select_groups(ds, best)
    ablation_table = ablation(ds, best)
    report = test_report(ds, best, n_boot, seed)
    finished = ds[ds["race_done"].astype(bool)]
    final = best.build().fit(finished)
    last = finished.sort_values("t").iloc[-1]
    return TrainResult(best, selection, ablation_table, report, final, (int(last["year"]), int(last["round"])), steps)


def save(result: TrainResult, out_dir: Path, dataset_card: dict | None = None) -> Path:
    """Write the model artifact (joblib) and a JSON report next to it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "candidate": asdict(result.candidate),
        "features_used": result.model.columns,
        "trained_through": {"year": result.trained_through[0], "round": result.trained_through[1]},
        "train_races": result.model.n_train_weekends,
        "dataset_sha256": (dataset_card or {}).get("sha256"),
        "split_config": (dataset_card or {}).get("split_config"),
    }
    artifact = out_dir / "podium_model.joblib"
    joblib.dump({"model": result.model, "meta": meta}, artifact)
    report = {
        **meta,
        "validation_selection": result.selection.round(4).reset_index().to_dict(orient="records"),
        "validation_group_selection": result.group_steps,
        "validation_ablation": result.ablation.round(4).reset_index().to_dict(orient="records"),
        "test": {
            "races": result.test["races"],
            "metrics": result.test["intervals"].round(4).reset_index(names="metric").to_dict(orient="records"),
            "paired_differences": result.test["paired"],
            "calibration": result.test["calibration"].round(4).reset_index().astype({"p_podium": str}).to_dict(orient="records"),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return artifact


def load(path: Path) -> tuple[PodiumModel, dict]:
    """Load a saved model artifact (only load files you created: joblib runs code on load)."""
    bundle = joblib.load(path)
    return bundle["model"], bundle["meta"]


def format_report(result: TrainResult) -> str:
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    test = result.test
    lines = [
        "MODEL SELECTION (fit on train, scored on validation; sorted by combined log-loss = podium + winner)",
        result.selection.to_string(float_format=fmt),
        "",
        "FEATURE-GROUP SELECTION (validation, backward elimination)",
        *(f"  {s['step']:<20} {s['features']:>2} features  combined log-loss {s[SELECTION_METRIC]:.3f}" for s in result.group_steps),
        "",
        f"chosen: {result.candidate.name}  ({len(result.candidate.features)} features)",
        "",
        "ABLATION (validation; logloss_change > 0 means the removed group was helping)",
        result.ablation.to_string(float_format=fmt),
        "",
        f"TEST ({test['races']} races, fit on train + validation, evaluated once; 95% bootstrap intervals over races)",
        test["intervals"].rename(index=lambda m: evaluation.METRICS.get(m, m)).to_string(float_format=fmt),
        "",
        "Model against baselines on test (paired by race):",
    ]
    for name, d in test["paired"].items():
        lines.append(f"  {name:<28} {d['mean']:+.3f}  [{d['low']:+.3f}, {d['high']:+.3f}]  {d['verdict']}")
    lines += ["", "Calibration on test (predicted podium chance against observed rate):", test["calibration"].to_string(float_format=fmt)]
    lines += ["", f"Final model refitted on all {result.model.n_train_weekends} finished races (through {result.trained_through[0]} round {result.trained_through[1]})."]
    return "\n".join(lines)
