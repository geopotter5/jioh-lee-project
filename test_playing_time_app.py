import unittest

from prediction_app import app
from prediction_model import load_data


class PlayingTimeApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config.update(TESTING=True)
        cls.client = app.test_client()
        rows = load_data("hitter")["data"]
        cls.active = next(row for row in rows if int(row["year"]) == 2025)
        years_by_id = {}
        for row in rows:
            years_by_id.setdefault(row["playerId"], set()).add(int(row["year"]))
        cls.inactive_id = next(
            player_id
            for player_id, years in years_by_id.items()
            if max(years) < 2025
        )

    def test_playing_time_page_is_available_from_home(self):
        home = self.client.get("/")
        page = self.client.get("/playing-time")
        try:
            self.assertEqual(home.status_code, 200)
            self.assertIn(b"/playing-time", home.data)
            self.assertEqual(page.status_code, 200)
            self.assertIn("다음 시즌 출전 규모 예측".encode(), page.data)
        finally:
            home.close()
            page.close()

    def test_prediction_returns_next_year_plate_appearances(self):
        response = self.client.post(
            "/api/playing-time/predict",
            json={"player_id": self.active["playerId"]},
        )

        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["prediction_year"], 2026)
        self.assertEqual(body["baseline_year"], 2025)
        self.assertIsInstance(body["predicted_pa"], int)
        self.assertEqual(
            body["will_reach_pa_threshold"],
            body["predicted_pa"] >= body["pa_threshold"],
        )
        self.assertIn("accuracy_100_pa", body["holdout_metrics"])

    def test_prediction_requires_a_2025_record(self):
        response = self.client.post(
            "/api/playing-time/predict",
            json={"player_id": self.inactive_id},
        )

        self.assertEqual(response.status_code, 422)

    def test_model_info_reports_heldout_metrics(self):
        response = self.client.get("/api/playing-time/model-info")

        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["holdout_year"], 2025)
        self.assertGreaterEqual(
            body["holdout_metrics"]["accuracy_100_pa"],
            0.8,
        )
        self.assertGreaterEqual(
            body["holdout_metrics"]["balanced_accuracy_100_pa"],
            0.8,
        )

    def test_scenario_returns_rate_based_home_run_and_rbi_estimates(self):
        response = self.client.post(
            "/api/playing-time/scenario",
            json={
                "player_id": self.active["playerId"],
                "plate_appearances": 200,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["scenario_pa"], 200)
        self.assertGreaterEqual(len(body["rate_seasons"]), 1)
        self.assertIn("estimated_home_runs", body)
        self.assertIn("estimated_rbi", body)

    def test_scenario_rejects_invalid_plate_appearance_values(self):
        missing = self.client.post(
            "/api/playing-time/scenario",
            json={"player_id": self.active["playerId"], "plate_appearances": "200"},
        )
        too_large = self.client.post(
            "/api/playing-time/scenario",
            json={"player_id": self.active["playerId"], "plate_appearances": 751},
        )

        self.assertEqual(missing.status_code, 400)
        self.assertEqual(too_large.status_code, 422)


if __name__ == "__main__":
    unittest.main()
