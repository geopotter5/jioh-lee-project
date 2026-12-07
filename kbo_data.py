from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
import json
import math
import re


ROOT = Path(__file__).resolve().parent
DATA_FILES = {
    "hitter": ROOT / "kbo_hitter_stats_2000_2025.json",
    "pitcher": ROOT / "kbo_pitcher_stats_2000_2025.json",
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


def _aggregate_season(
    rows: list[dict[str, Any]],
    player_type: str,
) -> dict[str, float]:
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
        else (
            "G", "IP", "W", "L", "SV", "HLD", "H", "HR", "BB", "SO",
            "ER", "ERA", "WHIP", "K9", "BB9", "HR9",
        )
    )
    trend_fields = (
        ("G", "PA", "AVG", "HR")
        if player_type == "hitter"
        else ("G", "IP", "ERA", "WHIP", "SO")
    )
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
    if player_type not in {"hitter", "pitcher"}:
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
        else (
            "G", "IP", "W", "L", "SV", "HLD", "H", "HR", "BB", "SO",
            "ER", "ERA", "WHIP", "K9", "BB9", "HR9",
        )
    )
    trend_fields = (
        ("G", "PA", "AVG", "HR")
        if player_type == "hitter"
        else ("G", "IP", "ERA", "WHIP", "SO")
    )
    features: dict[str, float] = {
        "source_year": float(as_of_year),
        "career_seasons": float(len(stats_by_year)),
    }

    for lag in range(3):
        season = stats_by_year.get(as_of_year - lag, {})
        for field in recent_fields:
            features[f"lag{lag}_{field}"] = _number(season.get(field))

    career = _aggregate_season(
        [
            row
            for year, rows in rows_by_year.items()
            if year <= as_of_year
            for row in rows
        ],
        player_type,
    )
    for field in career_fields:
        features[f"career_{field}"] = _number(career.get(field))

    current = stats_by_year.get(as_of_year, {})
    previous = stats_by_year.get(as_of_year - 1, {})
    for field in trend_fields:
        features[f"delta_{field}"] = _number(current.get(field)) - _number(
            previous.get(field)
        )

    return [features[name] for name in _feature_names(player_type)]


def load_data(player_type: str) -> dict[str, Any]:
    if player_type not in DATA_FILES:
        raise ValueError(f"Unknown player type: {player_type}")
    return json.loads(DATA_FILES[player_type].read_text(encoding="utf-8"))
