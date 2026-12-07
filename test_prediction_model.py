import unittest

from prediction_model import (
    TARGETS,
    _feature_names,
    _innings_to_outs,
    build_features,
    build_training_samples,
    predict_player,
)


class FixedEstimator:
    def __init__(self, values):
        self.values = values

    def predict(self, features):
        return [self.values]


class PredictionModelTests(unittest.TestCase):
    def test_innings_are_added_as_outs(self):
        self.assertEqual(_innings_to_outs("12 1/3"), 37)
        self.assertEqual(_innings_to_outs("1 2/3"), 5)
        self.assertEqual(_innings_to_outs("19"), 57)
        self.assertEqual(_innings_to_outs("-"), 0)

    def test_training_features_stop_at_source_season(self):
        data = {
            "data": [
                {"playerId": "p1", "year": 2019, "G": "80", "PA": "300", "AB": "270", "H": "70", "HR": "8", "TB": "100", "RBI": "35"},
                {"playerId": "p1", "year": 2021, "G": "90", "PA": "330", "AB": "300", "H": "80", "HR": "10", "TB": "120", "RBI": "40"},
            ]
        }
        features, targets, target_years = build_training_samples(data, "hitter")
        self.assertEqual(target_years, [2021])
        self.assertEqual(features[0][0], 2019.0)
        self.assertEqual(targets[0][0], 90.0)

    def test_feature_vector_has_stable_length_for_both_roles(self):
        hitter = [{"year": 2025, "G": "1", "PA": "4", "AB": "3", "H": "1"}]
        pitcher = [{"year": 2025, "G": "1", "IP": "1 1/3", "H": "1", "BB": "0"}]
        hitter_features = build_features("hitter", hitter, 2025)
        pitcher_features = build_features("pitcher", pitcher, 2025)
        self.assertEqual(len(hitter_features), len(_feature_names("hitter")))
        self.assertEqual(len(pitcher_features), len(_feature_names("pitcher")))

    def test_prediction_clips_counts_and_requires_2025_baseline(self):
        rows = [{"playerId": "p1", "year": 2025, "G": "10", "PA": "30"}]
        model = {
            "latest_data_year": 2025,
            "prediction_year": 2027,
            "models": {
                "hitter": {
                    "estimator": FixedEstimator([-2, 900, 0.3014, 90, 20]),
                    "target_names": list(TARGETS["hitter"]),
                    "model_name": "test",
                    "evaluation": {},
                }
            },
        }
        result = predict_player("hitter", rows, model)
        self.assertEqual(result["prediction_year"], 2027)
        self.assertEqual(result["predictions"], {"G": 0, "PA": 750, "AVG": 0.301, "HR": 80, "RBI": 20})
        with self.assertRaisesRegex(ValueError, "No 2025 season record"):
            predict_player("hitter", [{"year": 2024, "G": "10"}], model)


if __name__ == "__main__":
    unittest.main()
