from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
import joblib

from prediction_model import DATA_FILES, MODEL_FILE, TARGET_YEAR, load_data, predict_player
from playing_time_model import (
    MODEL_FILE as PLAYING_TIME_MODEL_FILE,
    calculate_rate_scenario,
    predict_playing_time,
)


ROOT = Path(__file__).resolve().parent
NAME_FIELD = "선수명"
app = Flask(__name__)


@lru_cache(maxsize=2)
def _read_dataset(player_type: str) -> dict[str, Any]:
    return load_data(player_type)


@lru_cache(maxsize=1)
def _read_model() -> dict[str, Any]:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Prediction model is missing. Run train_2027_model.py first."
        )
    return joblib.load(MODEL_FILE)


@lru_cache(maxsize=1)
def _read_playing_time_model() -> dict[str, Any]:
    if not PLAYING_TIME_MODEL_FILE.exists():
        raise FileNotFoundError(
            "Playing-time model is missing. Run train_playing_time_model.py first."
        )
    return joblib.load(PLAYING_TIME_MODEL_FILE)


def _hitter_rows(player_id: str) -> list[dict[str, Any]]:
    data = _read_dataset("hitter")
    return [
        row for row in data["data"]
        if str(row.get("playerId", "")).strip() == player_id
    ]


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/playing-time")
def playing_time_page():
    return send_from_directory(ROOT, "playing_time.html")


@app.get("/prediction")
def prediction_page():
    return send_from_directory(ROOT, "prediction.html")


@app.get("/kbo_hitter_stats_2000_2025.json")
def hitter_data():
    return send_from_directory(ROOT, DATA_FILES["hitter"].name)


@app.get("/kbo_pitcher_stats_2000_2025.json")
def pitcher_data():
    return send_from_directory(ROOT, DATA_FILES["pitcher"].name)


@app.get("/api/players")
def search_players():
    player_type = request.args.get("type", "")
    query = " ".join(request.args.get("q", "").split()).casefold()
    if player_type not in DATA_FILES:
        return jsonify({"error": "type must be hitter or pitcher"}), 400
    if not query:
        return jsonify({"players": []})

    data = _read_dataset(player_type)
    grouped: dict[str, dict[str, Any]] = {}
    for row in data["data"]:
        player_id = str(row.get("playerId", "")).strip()
        name = str(row.get(NAME_FIELD, "")).strip()
        if not player_id or query not in name.casefold():
            continue
        player = grouped.setdefault(
            player_id,
            {"id": player_id, "name": name, "years": set()},
        )
        player["years"].add(int(row["year"]))

    results = [
        {
            "id": player["id"],
            "name": player["name"],
            "first_year": min(player["years"]),
            "last_year": max(player["years"]),
            "seasons": len(player["years"]),
        }
        for player in grouped.values()
    ]
    latest_year = max(int(row["year"]) for row in data["data"])
    results.sort(
        key=lambda player: (
            player["last_year"] == latest_year,
            player["last_year"],
            player["seasons"],
        ),
        reverse=True,
    )
    return jsonify({"players": results[:10]})


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    player_type = payload.get("type")
    player_id = str(payload.get("player_id", "")).strip()
    if player_type not in DATA_FILES or not player_id:
        return jsonify({"error": "type and player_id are required"}), 400

    data = _read_dataset(player_type)
    player_rows = [
        row for row in data["data"]
        if str(row.get("playerId", "")).strip() == player_id
    ]
    if not player_rows:
        return jsonify({"error": "Player not found"}), 404

    try:
        bundle = _read_model()
        result = predict_player(player_type, player_rows, bundle)
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503
    except ValueError as error:
        return jsonify({"error": str(error)}), 422

    result["player_name"] = str(player_rows[0][NAME_FIELD])
    return jsonify(result)


@app.post("/api/playing-time/predict")
def predict_playing_time_route():
    payload = request.get_json(silent=True) or {}
    player_id = str(payload.get("player_id", "")).strip()
    if not player_id:
        return jsonify({"error": "player_id is required"}), 400

    player_rows = _hitter_rows(player_id)
    if not player_rows:
        return jsonify({"error": "Player not found"}), 404

    try:
        result = predict_playing_time(player_rows, _read_playing_time_model())
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503
    except ValueError as error:
        return jsonify({"error": str(error)}), 422

    result["player_name"] = str(player_rows[0][NAME_FIELD])
    return jsonify(result)


@app.post("/api/playing-time/scenario")
def playing_time_scenario():
    payload = request.get_json(silent=True) or {}
    player_id = str(payload.get("player_id", "")).strip()
    plate_appearances = payload.get("plate_appearances")
    if (
        not player_id
        or isinstance(plate_appearances, bool)
        or not isinstance(plate_appearances, int)
    ):
        return jsonify({
            "error": "player_id and integer plate_appearances are required"
        }), 400

    player_rows = _hitter_rows(player_id)
    if not player_rows:
        return jsonify({"error": "Player not found"}), 404

    try:
        bundle = _read_playing_time_model()
        result = predict_playing_time(player_rows, bundle)
        result.update(calculate_rate_scenario(player_rows, plate_appearances))
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503
    except ValueError as error:
        return jsonify({"error": str(error)}), 422

    result["player_name"] = str(player_rows[0][NAME_FIELD])
    return jsonify(result)


@app.get("/api/playing-time/model-info")
def playing_time_model_info():
    try:
        bundle = _read_playing_time_model()
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503

    return jsonify({
        "prediction_year": bundle["prediction_year"],
        "latest_data_year": bundle["latest_data_year"],
        "model_name": bundle["model_name"],
        "holdout_year": bundle["holdout_year"],
        "holdout_metrics": bundle["holdout_metrics"],
        "pa_threshold": bundle["pa_threshold"],
    })


@app.get("/api/model-info")
def model_info():
    try:
        bundle = _read_model()
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503

    return jsonify({
        "prediction_year": TARGET_YEAR,
        "latest_data_year": bundle["latest_data_year"],
        "models": {
            player_type: {
                "name": info["model_name"],
                "evaluation": info["evaluation"],
            }
            for player_type, info in bundle["models"].items()
        },
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
