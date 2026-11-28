import json
from pathlib import Path
from datetime import timedelta
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from features import TZ, build_frame, build_replay_features, classify_grade

SUMMARY = json.loads((Path(__file__).resolve().parents[1]/"artifacts/metrics_summary.json").read_text())
CASE = {"date": "2026-06-30", "time": "16:20"}
LIVE = {**CASE, "current_count": 62, "count_30m_ago": 55, "count_60m_ago": 50}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as browser:
        yield browser


def test_health_and_options(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    health = response.json()
    assert health["model_loaded"] and health["model_name"] == "CatBoost L1"
    assert health["feature_count"] == 27 and health["grade_cuts"] == SUMMARY["cuts"]
    lo, hi = health["grade_cuts"]
    assert [classify_grade(x,[lo,hi]) for x in (lo-.01,lo,hi-.01,hi)] == ["여유", "보통", "보통", "혼잡"]
    opts = client.get("/api/options").json()
    assert (opts["date_min"], opts["date_max"]) == ("2025-07-01", "2026-11-18")
    assert len(opts["times"]) == 78 and len(opts["presets"]) == 3
    assert all(len(hours) == 13 for hours in opts["typical_by_weekday_hour"].values())


def test_replay_reference_case(client):
    response = client.post("/api/predict/replay", json=CASE)
    assert response.status_code == 200
    row = response.json()
    assert (row["current_count"], row["predicted_count"], row["predicted_display"], row["predicted_grade"]) == (62, SUMMARY["demo"]["forecast"], round(SUMMARY["demo"]["forecast"],1), "보통")
    actual = row["actual_reveal"]
    assert (actual["actual_count"], actual["model_error"], actual["persistence_error"], actual["last_week_error"]) == (92, SUMMARY["demo"]["absolute_error"], 30, 20)
    assert len(row["history_series"]) == 13 and len(actual["future_series"]) == 6
    assert row["inference_ms"] > 0


def test_replay_invalid_time_or_date(client):
    for override in ({"time": "03:00"}, {"time": "16:21"}, {"date": "2025-06-30"}):
        response = client.post("/api/predict/replay", json=CASE | override)
        assert response.status_code == 422 and isinstance(response.json()["detail"], str)


def test_live_prediction(client):
    response = client.post("/api/predict/live", json=LIVE)
    assert response.status_code == 200
    result = response.json()
    assert math.isfinite(result["predicted_count"]) and result["predicted_grade"] in ("여유", "보통", "혼잡")
    assert len(result["input_series"]) == 13 and result["input_series"][6]["count"] == 50
    assert set(result["used_defaults"]) == {"count_120m_ago", "same_time_yesterday", "same_time_last_week"}
    explicit = client.post("/api/predict/live", json=LIVE | result["used_defaults"]).json()
    assert explicit["predicted_count"] == result["predicted_count"] and explicit["used_defaults"] == {}


def test_live_invalid_inputs(client):
    for override in ({"current_count": -5}, {"same_time_last_week": 301}, {"time": "02:00"}):
        assert client.post("/api/predict/live", json=LIVE | override).status_code == 422


def test_batch_and_replay_match_without_future(client):
    counts = app.state.counts
    # 서로 다른 DST 오프셋이 걸리는 주를 포함합니다.
    for day in ("2026-03-09", "2026-06-30", "2026-11-02"):
        issue = pd.Timestamp(day + " 16:20", tz=TZ)
        sample = counts.loc[issue - timedelta(days=8):issue + timedelta(hours=1)].copy()
        batch, _ = build_frame(sample)
        known = sample.loc[:issue].copy()
        row, _ = build_replay_features(known, issue)
        np.testing.assert_array_equal(row.to_numpy(), batch.loc[[issue]].to_numpy())
        sample.loc[sample.index > issue] = 999
        altered, _ = build_replay_features(sample, issue)
        pd.testing.assert_frame_equal(altered, row)
        known.loc[issue - timedelta(minutes=40)] = np.nan
        with pytest.raises(ValueError, match="누락"):
            build_replay_features(known, issue)
