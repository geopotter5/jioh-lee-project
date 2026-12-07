import unittest

from playing_time_model import (
    PA_THRESHOLD,
    _metrics,
    build_training_samples,
    predict_playing_time,
)


class FixedEstimator:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return [self.value]


class PlayingTimeModelTests(unittest.TestCase):
    def test_training_samples_include_zero_participation_without_future_leakage(self):
        data = {
            "data": [
                {"playerId": "p1", "year": 2020, "G": "60", "PA": "240", "AB": "210", "H": "55", "HR": "8", "RBI": "30"},
                {"playerId": "p1", "year": 2021, "G": "70", "PA": "300", "AB": "260", "H": "70", "HR": "10", "RBI": "40"},
                {"playerId": "p2", "year": 2020, "G": "20", "PA": "50", "AB": "45", "H": "10", "HR": "1", "RBI": "5"},
                {"playerId": "p3", "year": 2022, "G": "30", "PA": "100", "AB": "90", "H": "20", "HR": "2", "RBI": "10"},
            ]
        }

        features, targets, target_years, latest_year = build_training_samples(data)

        self.assertEqual(latest_year, 2022)
        self.assertEqual(target_years, [2021, 2022, 2021])
        self.assertEqual(targets, [300.0, 0.0, 0.0])
        self.assertTrue(all(vector[0] < year for vector, year in zip(features, target_years)))
        self.assertNotIn(2023, target_years)

    def test_metrics_measure_both_regression_error_and_100_pa_accuracy(self):
        metrics = _metrics([0.0, 100.0, 250.0, 400.0], [20.0, 120.0, 200.0, 450.0])

        self.assertEqual(metrics["samples"], 4)
        self.assertEqual(metrics["accuracy_100_pa"], 1.0)
        self.assertEqual(metrics["balanced_accuracy_100_pa"], 1.0)
        self.assertEqual(PA_THRESHOLD, 100)

    def test_prediction_requires_latest_baseline_and_bounds_pa(self):
        bundle = {
            "latest_data_year": 2025,
            "prediction_year": 2026,
            "model_name": "test",
            "holdout_year": 2025,
            "holdout_metrics": {"accuracy_100_pa": 0.81},
            "estimator": FixedEstimator(850),
        }
        rows = [{"playerId": "p1", "year": 2025, "G": "10", "PA": "30"}]

        result = predict_playing_time(rows, bundle)

        self.assertEqual(result["prediction_year"], 2026)
        self.assertEqual(result["predicted_pa"], 750)
        self.assertEqual(result["pa_threshold"], PA_THRESHOLD)
        self.assertTrue(result["will_reach_pa_threshold"])
        with self.assertRaisesRegex(ValueError, "requires a 2025 baseline"):
            predict_playing_time(
                [{"playerId": "p1", "year": 2024, "G": "10", "PA": "30"}],
                bundle,
            )


if __name__ == "__main__":
    unittest.main()
