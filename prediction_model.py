from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
import json
import math
import re

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


ROOT = Path(__file__).resolve().parent
DATA_FILES = {
    "hitter": ROOT / "kbo_hitter_stats_2000_2025.json",
    "pitcher": ROOT / "kbo_pitcher_stats_2000_2025.json",
}
MODEL_FILE = ROOT / "kbo_2027_models.joblib"
TARGET_YEAR = 2027
HORIZON = 2
EVALUATION_YEARS = (2022, 2023, 2024, 2025)

TARGETS = {
    "hitter": ("G", "PA", "AVG", "HR", "RBI"),
    "pitcher": ("G", "IP", "ERA", "WHIP", "W", "L", "SO", "SV", "HLD"),
}
TOLERANCES = {
    "hitter": {"G": 15, "PA": 75, "AVG": 0.025, "HR": 5, "RBI": 15},
    "pitcher": {
        "G": 10, "IP": 25, "ERA": 0.75, "WHIP": 0.15,
        "W": 3, "L": 3, "SO": 30, "SV": 8, "HLD": 8,
    },
}
HITTER_LAG_FIELDS = (
    "G", "PA", "AB", "R", "H", "doubles", "triples", "HR", "TB", "RBI",
    "AVG", "SLG", "HR_RATE", "RBI_RATE",
)
PITCHER_LAG_FIELDS = (
    "G", "IP", "ERA", "WHIP", "W", "L", "SV", "HLD", "H", "HR", "BB",
    "HBP", "SO", "R", "ER", "K9", "BB9", "HR9",
)


def _number(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _innings_to_outs(value: Any) -> int:
    text = str(value or "").strip()
    fraction = re.fullmatch(r"(?:(\d+)\s+)?([12])/3", text)
    if fraction:
        return int(fraction.group(1) or 0) * 3 + int(fraction.group(2))
    whole = _number(text)
    return int(whole) * 3 if whole.is_integer() and whole >= 0 else 0


def _aggregate_season(rows: list[dict[str, Any]], player_type: str) -> dict[str, float]:
    if player_type == "hitter":
        fields = ("G", "PA", "AB", "R", "H", "HR", "TB", "RBI")
        totals = {field: sum(_number(row.get(field)) for row in rows) for field in fields}
        totals["doubles"] = sum(_number(row.get("2B")) for row in rows)
        totals["triples"] = sum(_number(row.get("3B")) for row in rows)
        totals["AVG"] = totals["H"] / totals["AB"] if totals["AB"] else 0.0
        totals["SLG"] = totals["TB"] / totals["AB"] if totals["AB"] else 0.0
        totals["HR_RATE"] = totals["HR"] / totals["PA"] if totals["PA"] else 0.0
        totals["RBI_RATE"] = totals["RBI"] / totals["PA"] if totals["PA"] else 0.0
        return totals

    fields = ("G", "W", "L", "SV", "HLD", "H", "HR", "BB", "HBP", "SO", "R", "ER")
    totals = {field: sum(_number(row.get(field)) for row in rows) for field in fields}
    outs = sum(_innings_to_outs(row.get("IP")) for row in rows)
    totals["IP"] = outs / 3
    totals["ERA"] = totals["ER"] * 27 / outs if outs else 0.0
    totals["WHIP"] = (totals["H"] + totals["BB"]) * 3 / outs if outs else 0.0
    totals["K9"] = totals["SO"] * 27 / outs if outs else 0.0
    totals["BB9"] = totals["BB"] * 27 / outs if outs else 0.0
    totals["HR9"] = totals["HR"] * 27 / outs if outs else 0.0
    return totals


def _feature_names(player_type: str) -> list[str]:
    lag_fields = HITTER_LAG_FIELDS if player_type == "hitter" else PITCHER_LAG_FIELDS
    career_fields = (
        ("G", "PA", "AB", "H", "HR", "RBI", "AVG", "SLG", "HR_RATE")
        if player_type == "hitter"
        else ("G", "IP", "W", "L", "SV", "HLD", "H", "HR", "BB", "SO", "ER", "ERA", "WHIP", "K9", "BB9", "HR9")
    )
    trend_fields = ("G", "PA", "AVG", "HR") if player_type == "hitter" else ("G", "IP", "ERA", "WHIP", "SO")
    return (
        ["source_year", "career_seasons"]
        + [f"lag{lag}_{field}" for lag in range(3) for field in lag_fields]
        + [f"career_{field}" for field in career_fields]
        + [f"delta_{field}" for field in trend_fields]
    )


def build_features(
    player_type: str,
    player_rows: list[dict[str, Any]],
    as_of_year: int,
) -> list[float]:
    if player_type not in TARGETS:
        raise ValueError(f"Unknown player type: {player_type}")

    rows_by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in player_rows:
        year = int(row["year"])
        if year <= as_of_year:
            rows_by_year[year].append(row)

    stats_by_year = {
        year: _aggregate_season(rows, player_type)
        for year, rows in rows_by_year.items()
    }
    recent_fields = HITTER_LAG_FIELDS if player_type == "hitter" else PITCHER_LAG_FIELDS
    career_fields = (
        ("G", "PA", "AB", "H", "HR", "RBI", "AVG", "SLG", "HR_RATE")
        if player_type == "hitter"
        else ("G", "IP", "W", "L", "SV", "HLD", "H", "HR", "BB", "SO", "ER", "ERA", "WHIP", "K9", "BB9", "HR9")
    )
    trend_fields = ("G", "PA", "AVG", "HR") if player_type == "hitter" else ("G", "IP", "ERA", "WHIP", "SO")
    features: dict[str, float] = {
        "source_year": float(as_of_year),
        "career_seasons": float(len(stats_by_year)),
    }

    for lag in range(3):
        season = stats_by_year.get(as_of_year - lag, {})
        for field in recent_fields:
            features[f"lag{lag}_{field}"] = _number(season.get(field))

    career = _aggregate_season(
        [row for year, rows in rows_by_year.items() if year <= as_of_year for row in rows],
        player_type,
    )
    for field in career_fields:
        features[f"career_{field}"] = _number(career.get(field))

    current = stats_by_year.get(as_of_year, {})
    previous = stats_by_year.get(as_of_year - 1, {})
    for field in trend_fields:
        features[f"delta_{field}"] = _number(current.get(field)) - _number(previous.get(field))

    names = _feature_names(player_type)
    return [features[name] for name in names]


def _target_values(player_type: str, stats: dict[str, float]) -> list[float]:
    return [float(stats.get(name, 0.0)) for name in TARGETS[player_type]]


def build_training_samples(
    data: dict[str, Any],
    player_type: str,
) -> tuple[list[list[float]], list[list[float]], list[int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in data.get("data", []):
        grouped[str(row["playerId"])].append(row)

    features: list[list[float]] = []
    targets: list[list[float]] = []
    target_years: list[int] = []
    minimum_exposure = 100 if player_type == "hitter" else 60

    for rows in grouped.values():
        by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_year[int(row["year"])].append(row)
        stats_by_year = {
            year: _aggregate_season(season_rows, player_type)
            for year, season_rows in by_year.items()
        }

        for source_year in sorted(by_year):
            target_year = source_year + HORIZON
            if target_year not in by_year:
                continue
            target_stats = stats_by_year[target_year]
            exposure = target_stats["PA"] if player_type == "hitter" else target_stats["IP"] * 3
            if exposure < minimum_exposure:
                continue
            features.append(build_features(player_type, rows, source_year))
            targets.append(_target_values(player_type, target_stats))
            target_years.append(target_year)

    return features, targets, target_years


def _candidate_models(seed: int) -> dict[str, Any]:
    return {
        "Ridge": make_pipeline(
            StandardScaler(),
            MultiOutputRegressor(Ridge(alpha=10.0)),
        ),
        "Random Forest": MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=4,
                max_features=0.8,
                random_state=seed,
                n_jobs=-1,
            )
        ),
        "Extra Trees": MultiOutputRegressor(
            ExtraTreesRegressor(
                n_estimators=100,
                min_samples_leaf=4,
                max_features=0.8,
                random_state=seed,
                n_jobs=-1,
            )
        ),
        "Histogram Gradient Boosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=120,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=seed,
            )
        ),
    }


def _evaluate_predictions(
    player_type: str,
    truth: list[list[float]],
    predicted: list[list[float]],
) -> dict[str, Any]:
    target_names = TARGETS[player_type]
    predicted = [
        _constrain_prediction(player_type, row, target_names)
        for row in predicted
    ]
    tolerances = [TOLERANCES[player_type][name] for name in target_names]
    errors = [
        [abs(actual - estimate) for actual, estimate in zip(actual_row, predicted_row)]
        for actual_row, predicted_row in zip(truth, predicted)
    ]
    within = [
        [error <= tolerance for error, tolerance in zip(row_errors, tolerances)]
        for row_errors in errors
    ]
    r2_values = r2_score(truth, predicted, multioutput="raw_values")
    mae_values = mean_absolute_error(truth, predicted, multioutput="raw_values")
    return {
        "samples": len(truth),
        "accuracy_within_tolerance": sum(sum(row) for row in within) / (len(within) * len(target_names)),
        "mean_r2": float(sum(r2_values) / len(r2_values)),
        "r2_by_target": {name: float(score) for name, score in zip(target_names, r2_values)},
        "mae_by_target": {name: float(error) for name, error in zip(target_names, mae_values)},
    }


def train_player_model(
    data: dict[str, Any],
    player_type: str,
    seed: int = 42,
) -> dict[str, Any]:
    features, targets, target_years = build_training_samples(data, player_type)
    evaluation_years = [year for year in EVALUATION_YEARS if year in target_years]
    if len(set(target_years)) < 2 or not evaluation_years:
        raise ValueError(f"Not enough temporal samples to train a {player_type} model.")

    results: dict[str, dict[str, Any]] = {}
    for name in _candidate_models(seed):
        all_truth: list[list[float]] = []
        all_predictions: list[list[float]] = []
        for evaluation_year in evaluation_years:
            train_indices = [i for i, year in enumerate(target_years) if year < evaluation_year]
            validation_indices = [i for i, year in enumerate(target_years) if year == evaluation_year]
            if len(train_indices) < 20 or len(validation_indices) < 10:
                continue
            model = _candidate_models(seed)[name]
            model.fit([features[i] for i in train_indices], [targets[i] for i in train_indices])
            predictions = model.predict([features[i] for i in validation_indices])
            all_truth.extend(targets[i] for i in validation_indices)
            all_predictions.extend([list(map(float, row)) for row in predictions])

        if not all_truth:
            raise ValueError(f"No valid temporal validation folds for {player_type}.")
        results[name] = _evaluate_predictions(player_type, all_truth, all_predictions)

    selected_name = max(
        results,
        key=lambda name: (
            results[name]["accuracy_within_tolerance"],
            results[name]["mean_r2"],
        ),
    )
    final_model = _candidate_models(seed)[selected_name]
    final_model.fit(features, targets)
    return {
        "player_type": player_type,
        "estimator": final_model,
        "model_name": selected_name,
        "feature_names": _feature_names(player_type),
        "target_names": list(TARGETS[player_type]),
        "training_samples": len(features),
        "training_target_years": [min(target_years), max(target_years)],
        "evaluation": results[selected_name],
        "model_comparison": results,
    }


def train_bundle(data_by_type: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "model_version": 1,
        "prediction_year": TARGET_YEAR,
        "forecast_horizon": HORIZON,
        "latest_data_year": max(
            int(row["year"])
            for data in data_by_type.values()
            for row in data["data"]
        ),
        "models": {
            player_type: train_player_model(data_by_type[player_type], player_type)
            for player_type in ("hitter", "pitcher")
        },
    }


def load_data(player_type: str) -> dict[str, Any]:
    if player_type not in DATA_FILES:
        raise ValueError(f"Unknown player type: {player_type}")
    return json.loads(DATA_FILES[player_type].read_text(encoding="utf-8"))


def _prediction_bounds(player_type: str) -> dict[str, tuple[float, float]]:
    if player_type == "hitter":
        return {
            "G": (0, 144), "PA": (0, 750), "AVG": (0, 0.45),
            "HR": (0, 80), "RBI": (0, 200),
        }
    return {
        "G": (0, 90), "IP": (0, 300), "ERA": (0, 20), "WHIP": (0, 3),
        "W": (0, 30), "L": (0, 30), "SO": (0, 450), "SV": (0, 70), "HLD": (0, 70),
    }


def _constrain_prediction(
    player_type: str,
    values: list[float],
    target_names: tuple[str, ...] | list[str],
) -> list[float]:
    bounds = _prediction_bounds(player_type)
    result: list[float] = []
    for name, value in zip(target_names, values):
        lower, upper = bounds[name]
        bounded = min(upper, max(lower, float(value)))
        if name == "AVG":
            result.append(round(bounded, 3))
        elif name in {"ERA", "WHIP"}:
            result.append(round(bounded, 2))
        elif name == "IP":
            result.append(round(bounded * 3) / 3)
        else:
            result.append(float(round(bounded)))
    return result


def predict_player(
    player_type: str,
    player_rows: list[dict[str, Any]],
    model_bundle: dict[str, Any],
) -> dict[str, Any]:
    if not player_rows:
        raise ValueError("No season records found for this player.")
    latest_year = max(int(row["year"]) for row in player_rows)
    data_year = int(model_bundle["latest_data_year"])
    if latest_year != data_year:
        raise ValueError(
            f"No {data_year} season record exists for this player; "
            f"the 2027 model requires a {data_year} baseline."
        )

    model_info = model_bundle["models"][player_type]
    vector = build_features(player_type, player_rows, latest_year)
    raw_prediction = model_info["estimator"].predict([vector])[0]
    target_names = model_info["target_names"]
    bounded_prediction = _constrain_prediction(player_type, list(raw_prediction), target_names)
    predictions: dict[str, float | int] = dict(zip(target_names, bounded_prediction))

    return {
        "player_type": player_type,
        "prediction_year": int(model_bundle["prediction_year"]),
        "baseline_year": latest_year,
        "model_name": model_info["model_name"],
        "predictions": predictions,
        "evaluation": model_info["evaluation"],
    }
