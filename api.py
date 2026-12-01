"""한 시간 뒤 인원을 예측하고 웹 시연 화면에 결과를 전달합니다."""
from contextlib import asynccontextmanager
from datetime import date as Date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import joblib
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Annotated

from catboost import CatBoostRegressor
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from auditor_agent import ask, finding_cards, summarize_steps
from auditor_tools import Auditor
from audit_presets import PRESETS

from features import (END, FEATURE_COLUMNS, HORIZON, TEST, TZ, build_live_features,
                      build_replay_features, classify_grade, issue_time, load_counts, load_raw_csv)

ROOT = Path(__file__).resolve().parent
TIMES = [f"{hour:02}:{minute:02}" for hour in range(8, 21) for minute in range(0, 60, 10)]
OPERATING_HOURS = {
    "weekday": {"open": 7, "close": 23, "label": "07:00–23:00"},
    "saturday": {"open": 8, "close": 18, "label": "08:00–18:00 (조기 마감)"},
    "sunday": {"open": 8, "close": 23, "label": "08:00–23:00"},
}
Count = Annotated[float, Field(ge=0, le=300, allow_inf_nan=False, strict=True)]


class Issue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: Date
    time: str

    @field_validator("time")
    @classmethod
    def valid_slot(cls, value):
        if value not in TIMES:
            raise ValueError("현지 08:00~20:50 사이의 10분 단위 기준 시각을 선택해 주세요.")
        return value

    def timestamp(self):
        return issue_time(f"{self.date.isoformat()} {self.time}")


class LiveIssue(Issue):
    current_count: Count
    count_30m_ago: Count
    count_60m_ago: Count
    count_120m_ago: Count | None = None
    same_time_yesterday: Count | None = None
    same_time_last_week: Count | None = None


@asynccontextmanager
async def lifespan(app):
    meta = json.loads((ROOT / "artifacts/metadata.json").read_text(encoding="utf-8"))
    path = ROOT / "artifacts/catboost_l1.cbm"
    csv = ROOT / "data/rsf-10min.csv"
    if (hashlib.sha256(path.read_bytes()).hexdigest() != meta["model_sha256"]
            or hashlib.sha256(csv.read_bytes()).hexdigest() != meta["source"]["sha256"]):
        raise RuntimeError("모델·메타데이터·센서 파일의 버전이 다릅니다. train.py --export-model을 실행해 주세요.")
    model = CatBoostRegressor().load_model(str(path))
    if model.feature_names_ != FEATURE_COLUMNS or meta["feature_columns"] != FEATURE_COLUMNS:
        raise RuntimeError("저장된 모델과 서버의 입력 열 순서가 다릅니다.")
    # 화면에 표시할 비교 수치는 저장된 평가 결과에서 읽습니다.
    scores_file = ROOT / "artifacts/metrics_summary.json"
    if scores_file.exists():
        report = json.loads(scores_file.read_text(encoding="utf-8"))
        if (report["source_sha256"] != meta["source"]["sha256"]
                or report["model"]["sha256"] != meta["model_sha256"]
                or report["test"]["n"] != meta["test_n"]):
            raise RuntimeError("제출 결과와 저장 모델의 버전이 다릅니다. 통합 노트북을 다시 실행하세요.")
        demo = report["demo"]
        meta["presets"][0] = {"label":"평일 오후 웹 시연","date":demo["date"],"time":demo["time"]}
        meta["test_mae"] = {key:value["mae"] for key,value in report["test"]["scores"].items()}
        meta["grade_cuts"] = report["test"]["cuts"]["refit"]
    app.state.meta = meta
    app.state.model = model
    app.state.counts = load_counts(load_raw_csv(csv))
    linear_path = ROOT / "artifacts/linear_regression.joblib"
    app.state.auditor = Auditor(model, joblib.load(linear_path), app.state.counts)
    findings = json.loads((ROOT / "artifacts/audit_findings.json").read_text())
    expected = {"catboost_l1.cbm": meta["model_sha256"],
                "linear_regression.joblib": hashlib.sha256(linear_path.read_bytes()).hexdigest()}
    if findings["models"] != expected:
        raise RuntimeError("저장된 감사 결과와 모델 버전이 다릅니다. python audit_presets.py를 실행하세요.")
    app.state.findings = findings
    yield


app = FastAPI(title="웨이트룸 혼잡도 예측 API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    error = exc.errors()[0]
    field = str(error["loc"][-1])
    if field == "time":
        detail = "기준 시각은 현지 08:00~20:50 사이 10분 단위입니다."
    elif field == "date":
        detail = "날짜는 YYYY-MM-DD 형식으로 입력해 주세요."
    elif field in LiveIssue.model_fields:
        detail = f"{field}: 인원은 0~300 사이의 숫자로 입력해 주세요."
    else:
        detail = "요청 형식과 필수 입력 항목을 확인해 주세요."
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/api/health")
def health(request: Request):
    meta = request.app.state.meta
    return {"model_loaded": True, "model_name": meta["model_name"], "feature_count": len(FEATURE_COLUMNS),
            "test_metrics": meta["test_metrics"], "grade_cuts": meta["grade_cuts"]}


@app.get("/api/options")
def options(request: Request):
    meta = request.app.state.meta
    return {"date_min": TEST, "date_max": (Date.fromisoformat(END) - timedelta(days=1)).isoformat(),
            "times": TIMES, "presets": meta["presets"], "typical_by_weekday_hour": meta["typical_by_weekday_hour"],
            "heatmap": meta["heatmap"], "test_mae": meta["test_mae"], "test_n": meta["test_n"],
            "model_name": meta["model_name"], "source": meta["source"],
            "operating_hours": OPERATING_HOURS, "grade_cuts": meta["grade_cuts"]}


def series_points(series):
    return [{"time": ts.tz_convert(TZ).strftime("%H:%M"), "count": float(value)}
            for ts, value in series.items()]


def infer(state, features, issue):
    started = perf_counter()
    raw = max(float(state.model.predict(features, thread_count=1)[0]), 0.0)
    elapsed = (perf_counter() - started) * 1000
    hundredths = round(raw, 2)
    display = float(Decimal(str(hundredths)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return raw, {"issue_time": issue.isoformat(), "target_time": (issue + HORIZON).isoformat(),
                 "weekday_kr": "월화수목금토일"[issue.dayofweek] + "요일",
                 "current_count": float(features["lag_0"].iloc[0]), "predicted_count": raw,
                 "predicted_display": display, "predicted_grade": classify_grade(raw, state.meta["grade_cuts"]),
                 "inference_ms": round(elapsed, 3)}


@app.post("/api/predict/replay")
def replay(payload: Issue, request: Request):
    if not TEST <= payload.date.isoformat() < END:
        raise HTTPException(422, "최종 테스트 기간(2025-07-01~2026-11-18)의 날짜를 선택해 주세요.")
    state = request.app.state
    issue = payload.timestamp()
    try:
        features, history = build_replay_features(state.counts, issue)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    raw, response = infer(state, features, issue)
    # 정답은 모델 호출이 끝난 뒤에 별도로 조회합니다.
    future = state.counts.reindex(pd.date_range(issue, periods=7, freq="10min")[1:])
    if future.isna().any():
        raise HTTPException(422, "기준 시각에서 한 시간 뒤의 실측값이 없어 비교할 수 없습니다.")
    actual = float(future.iloc[-1])
    return {**response, "history_series": series_points(history), "actual_reveal": {
        "actual_count": actual, "actual_grade": classify_grade(actual, state.meta["grade_cuts"]),
        "future_series": series_points(future), "model_error": abs(raw - actual),
        "persistence_error": abs(response["current_count"] - actual),
        "last_week_error": abs(float(features["same_time_last_week"].iloc[0]) - actual)}}


@app.post("/api/predict/live")
def live(payload: LiveIssue, request: Request):
    state = request.app.state
    issue = payload.timestamp()
    target = issue + HORIZON
    lookup = state.meta["typical_by_weekday_hour"]
    defaults = {}

    def previous(value, field, days):
        if value is not None:
            return value
        typical = lookup[str((target.dayofweek - days) % 7)][str(target.hour)]
        defaults[field] = typical
        return typical

    ago120 = payload.count_120m_ago
    if ago120 is None:
        ago120 = defaults["count_120m_ago"] = payload.count_60m_ago
    features, history = build_live_features(
        issue, payload.current_count, payload.count_30m_ago, payload.count_60m_ago, ago120,
        previous(payload.same_time_yesterday, "same_time_yesterday", 1),
        previous(payload.same_time_last_week, "same_time_last_week", 7))
    raw, response = infer(state, features, issue)
    return {**response, "delta_from_current": round(raw - payload.current_count, 2),
            "used_defaults": defaults, "input_series": series_points(history)}


class AuditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=2000)
    allow_sensor_glitch: bool = False
    allow_reveal: bool = False


@app.get("/api/audit/presets")
def audit_presets():
    return [{"id": key, "label": label, "question": question} for key, label, question in PRESETS]


@app.get("/api/audit/preset/{preset_id}")
def audit_preset_result(preset_id: str, request: Request):
    if preset_id == "domain_replan":
        replan_file = ROOT / "artifacts/audit_live_domain.json"
        if not replan_file.exists():
            raise HTTPException(404, "저장된 재계획 감사 기록이 없습니다.")
        data = json.loads(replan_file.read_text(encoding="utf-8"))
        steps = data["steps"]
        events = [
            s for s in steps
            if s.get("guardrail_status") == "BLOCKED" or (s.get("verified_result") or {}).get("warnings")
        ]
        return {
            "mode": "local",
            "llm_used": "recorded-replan",
            "answer": "10분 전 250명 요청이 도메인 안전장치(10분 변화 100명 초과)에 차단된 뒤, 에이전트가 200명으로 조건을 재계획해 CatBoost와 SHAP을 정상 재호출했습니다. "
                      + summarize_steps([s for s in steps if s.get("guardrail_status") == "PASS"]),
            "cards": finding_cards(steps),
            "steps": steps,
            "guardrail_events": events,
        }
    steps = request.app.state.findings["reports"].get(preset_id)
    if steps is None:
        raise HTTPException(404, "알 수 없는 감사 프리셋입니다.")
    events = [
        s for s in steps
        if s["guardrail_status"] == "BLOCKED" or (s.get("verified_result") or {}).get("warnings")
    ]
    return {
        "mode": "local",
        "llm_used": None,
        "answer": summarize_steps(steps),
        "cards": finding_cards(steps),
        "steps": steps,
        "guardrail_events": events,
    }


@app.post("/api/audit/ask")
def audit_ask(payload: AuditRequest, request: Request):
    return ask(request.app.state.auditor, findings=request.app.state.findings, **payload.model_dump())


app.mount("/", StaticFiles(directory=ROOT / "dist", html=True), name="dashboard")
