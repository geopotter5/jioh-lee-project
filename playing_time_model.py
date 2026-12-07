from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prediction_model import _aggregate_season, build_features


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "kbo_hitter_playing_time.joblib"
PA_THRESHOLD = 100
DEVELOPMENT_YEARS = (2022, 2023, 2024)


def build_training_samples(
    data: dict[str, Any],
) -> tuple[list[list[float]], list[float], list[int], int]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in data.get("data", []):
        grouped[str(row["playerId"])].append(row)

    if not grouped:
        raise ValueError("The hitter dataset contains no player records.")

    latest_data_year = max(
        int(row["year"])
        for rows in grouped.values()
        for row in rows
    )
    features: list[list[float]] = []
    targets: list[float] = []
    target_years: list[int] = []

    for rows in grouped.values():
        by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_year[int(row["year"])].append(row)
        stats_by_year = {
            year: _aggregate_season(season_rows, "hitter")
            for year, season_rows in by_year.items()
        }

        for source_year in sorted(by_year):
            target_year = source_year + 1
            if target_year > latest_data_year:
                continue
            target_pa = stats_by_year.get(target_year, {}).get("PA", 0.0)
            features.append(build_features("hitter", rows, source_year))
            targets.append(float(target_pa))
            target_years.append(target_year)

    if not features:
        raise ValueError("The hitter dataset contains no one-year training samples.")
    return features, targets, target_years, latest_data_year


def _candidate_models() -> dict[str, Callable[[], Any]]:
    candidates: dict[str, Callable[[], Any]] = {}
    for alpha in (1.0, 10.0, 50.0):
        candidates[f"Ridge (alpha={alpha:g})"] = (
            lambda value=alpha: make_pipeline(
                StandardScaler(),
                Ridge(alpha=value),
            )
        )

    for model_name, model_type in (
        ("Random Forest", RandomForestRegressor),
        ("Extra Trees", ExtraTreesRegressor),
    ):
        for estimators in (100, 200):
            for leaf_size in (2, 4, 8):
                name = f"{model_name} (trees={estimators}, leaf={leaf_size})"
                candidates[name] = (
                    lambda cls=model_type, count=estimators, leaf=leaf_size: cls(
                        n_estimators=count,
                        min_samples_leaf=leaf,
                        max_features=0.8,
                        random_state=42,
                        n_jobs=-1,
                    )
                )

    for iterations in (80, 140):
        for leaves in (7, 15):
            name = f"Histogram Gradient Boosting (iterations={iterations}, leaves={leaves})"
            candidates[name] = (
                lambda count=iterations, leaf_count=leaves: HistGradientBoostingRegressor(
                    max_iter=count,
                    max_leaf_nodes=leaf_count,
                    l2_regularization=1.0,
                    random_state=42,
                )
            )
    return candidates


def _metrics(actual: list[float], predicted: list[float]) -> dict[str, Any]:
    bounded = [min(750.0, max(0.0, float(value))) for value in predicted]
    rounded = [int(value + 0.5) for value in bounded]
    actual_qualified = [value >= PA_THRESHOLD for value in actual]
    predicted_qualified = [value >= PA_THRESHOLD for value in rounded]
    return {
        "samples": len(actual),
        "mae_pa": float(mean_absolute_error(actual, bounded)),
        "r2_pa": float(r2_score(actual, bounded)),
        "accuracy_100_pa": float(accuracy_score(actual_qualified, predicted_qualified)),
        "balanced_accuracy_100_pa": float(
            balanced_accuracy_score(actual_qualified, predicted_qualified)
        ),
    }


def train_playing_time_model(data: dict[str, Any]) -> dict[str, Any]:
    features, targets, target_years, latest_data_year = build_training_samples(data)
    candidates = _candidate_models()
    comparison: dict[str, dict[str, Any]] = {}

    for name, create_model in candidates.items():
        actual: list[float] = []
        predicted: list[float] = []
        for evaluation_year in DEVELOPMENT_YEARS:
            train_indices = [
                index for index, year in enumerate(target_years)
                if year < evaluation_year
            ]
            validation_indices = [
                index for index, year in enumerate(target_years)
                if year == evaluation_year
            ]
            if len(train_indices) < 20 or len(validation_indices) < 10:
                continue

            model = create_model()
            model.fit(
                [features[index] for index in train_indices],
                [targets[index] for index in train_indices],
            )
            estimates = model.predict(
                [features[index] for index in validation_indices]
            )
            actual.extend(targets[index] for index in validation_indices)
            predicted.extend(float(value) for value in estimates)

        if not actual:
            raise ValueError(
                f"No valid temporal development folds for {name}."
            )
        comparison[name] = _metrics(actual, predicted)

    selected_name = min(
        comparison,
        key=lambda name: (
            comparison[name]["mae_pa"],
            -comparison[name]["accuracy_100_pa"],
        ),
    )
    selected_model = candidates[selected_name]

    holdout_indices = [
        index for index, year in enumerate(target_years)
        if year == latest_data_year
    ]
    holdout_train_indices = [
        index for index, year in enumerate(target_years)
        if year < latest_data_year
    ]
    if len(holdout_train_indices) < 20 or len(holdout_indices) < 10:
        raise ValueError(
            f"Not enough samples to validate the {latest_data_year} holdout."
        )

    holdout_model = selected_model()
    holdout_model.fit(
        [features[index] for index in holdout_train_indices],
        [targets[index] for index in holdout_train_indices],
    )
    holdout_estimates = holdout_model.predict(
        [features[index] for index in holdout_indices]
    )
    holdout_metrics = _metrics(
        [targets[index] for index in holdout_indices],
        [float(value) for value in holdout_estimates],
    )

    final_model = selected_model()
    final_model.fit(features, targets)
    return {
        "model_version": 1,
        "model_name": selected_name,
        "estimator": final_model,
        "latest_data_year": latest_data_year,
        "prediction_year": latest_data_year + 1,
        "training_samples": len(features),
        "training_target_years": [min(target_years), max(target_years)],
        "pa_threshold": PA_THRESHOLD,
        "development_years": list(DEVELOPMENT_YEARS),
        "development_metrics": comparison[selected_name],
        "model_comparison": comparison,
        "holdout_year": latest_data_year,
        "holdout_metrics": holdout_metrics,
    }


def predict_playing_time(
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
            f"the next-season model requires a {data_year} baseline."
        )

    features = build_features("hitter", player_rows, latest_year)
    estimate = float(model_bundle["estimator"].predict([features])[0])
    predicted_pa = int(min(750.0, max(0.0, estimate)) + 0.5)
    return {
        "baseline_year": latest_year,
        "prediction_year": int(model_bundle["prediction_year"]),
        "predicted_pa": predicted_pa,
        "pa_threshold": PA_THRESHOLD,
        "will_reach_pa_threshold": predicted_pa >= PA_THRESHOLD,
        "model_name": model_bundle["model_name"],
        "holdout_year": model_bundle["holdout_year"],
        "holdout_metrics": model_bundle["holdout_metrics"],
    }


def calculate_rate_scenario(
    player_rows: list[dict[str, Any]],
    plate_appearances: int,
) -> dict[str, Any]:
    if not player_rows:
        raise ValueError("No season records found for this player.")
    if (
        isinstance(plate_appearances, bool)
        or not isinstance(plate_appearances, int)
        or not 0 <= plate_appearances <= 750
    ):
        raise ValueError("plate_appearances must be an integer from 0 to 750.")

    rows_by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in player_rows:
        rows_by_year[int(row["year"])].append(row)
    recent_years = sorted(rows_by_year, reverse=True)[:3]
    recent_stats = _aggregate_season(
        [row for year in recent_years for row in rows_by_year[year]],
        "hitter",
    )
    recent_pa = recent_stats["PA"]
    if recent_pa <= 0:
        raise ValueError("The player's recent seasons contain no plate appearances.")

    home_run_rate = recent_stats["HR"] / recent_pa
    rbi_rate = recent_stats["RBI"] / recent_pa
    return {
        "scenario_pa": plate_appearances,
        "rate_seasons": recent_years,
        "rate_basis_pa": int(recent_pa),
        "home_run_rate_per_pa": home_run_rate,
        "rbi_rate_per_pa": rbi_rate,
        "estimated_home_runs": int(home_run_rate * plate_appearances + 0.5),
        "estimated_rbi": int(rbi_rate * plate_appearances + 0.5),
    }
