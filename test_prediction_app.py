import unittest

from prediction_app import app
from prediction_model import TARGETS, load_data


class PredictionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config.update(TESTING=True)
        cls.client = app.test_client()
        cls.examples = {}
        cls.retired_hitter_id = None
        for player_type in ("hitter", "pitcher"):
            rows = load_data(player_type)["data"]
            active = next(row for row in rows if int(row["year"]) == 2025)
            cls.examples[player_type] = active
            if player_type == "hitter":
                years_by_id = {}
                for row in rows:
                    years_by_id.setdefault(row["playerId"], set()).add(int(row["year"]))
                cls.retired_hitter_id = next(
                    player_id
                    for player_id, years in years_by_id.items()
                    if max(years) < 2025
                )

    def test_prediction_returns_stats_for_both_roles(self):
        for player_type, row in self.examples.items():
            with self.subTest(player_type=player_type):
                response = self.client.post(
                    "/api/predict",
                    json={"type": player_type, "player_id": row["playerId"]},
                )
                self.assertEqual(response.status_code, 200)
                body = response.get_json()
                self.assertEqual(body["prediction_year"], 2027)
                self.assertEqual(body["baseline_year"], 2025)
                self.assertEqual(set(body["predictions"]), set(TARGETS[player_type]))

    def test_search_returns_matching_player_ids(self):
        row = self.examples["hitter"]
        response = self.client.get(
            "/api/players",
            query_string={"type": "hitter", "q": row["선수명"]},
        )
        self.assertEqual(response.status_code, 200)
        player_ids = {player["id"] for player in response.get_json()["players"]}
        self.assertIn(row["playerId"], player_ids)

    def test_predict_rejects_players_without_2025_baseline(self):
        response = self.client.post(
            "/api/predict",
            json={"type": "hitter", "player_id": self.retired_hitter_id},
        )
        self.assertEqual(response.status_code, 422)

    def test_model_info_exposes_validation_metrics(self):
        response = self.client.get("/api/model-info")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn("accuracy_within_tolerance", body["models"]["hitter"]["evaluation"])
        self.assertIn("mean_r2", body["models"]["pitcher"]["evaluation"])


if __name__ == "__main__":
    unittest.main()
