"""감사 도구로 미리 정한 비교 실험을 실행합니다."""

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from auditor_tools import Auditor
from features import HORIZON, TZ, load_counts, load_raw_csv
from guardrails import GuardrailViolation

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
PRESETS = [
    (
        "weekday",
        "요일 반사실 비교",
        "화요일과 금요일 오후 4시를 비교해 주세요. 계절 피처를 고정하고 과거 참조에 학습 요일별 중앙값을 쓴 두 사례를 보여 주세요.",
    ),
    (
        "ceiling",
        "고혼잡 구간 입력 변화(스윕)",
        "평일 오후 5시에 100명부터 275명까지 두 모델을 비교해 주세요. 전날·지난주를 각각 100명으로 고정한 조건과 현재 인원에 맞춘 조건을 비교해 주세요.",
    ),
    (
        "sensor",
        "센서 급락 민감도",
        "2026-06-30 16:20에 10분 전 센서가 0명이었다면 양옆 관측으로 보간했을 때와 얼마나 다른가요?",
    ),
    (
        "blocked",
        "안전장치 차단",
        "새벽 3시에 현재 -10명인 경우와 10분 만에 150명이 급증한 경우를 검증해 주세요.",
    ),
]
SENSOR = {"date": "2026-06-30", "time": "16:20"}
SWEEP = {
    "date": "2026-06-30",
    "time": "17:00",
    "current_counts": [100, 140, 180, 200, 220, 240, 260, 275],
}


def step(engine, number, name, arguments, **permissions):
    try:
        result = engine.run(name, arguments, **permissions)
        warnings = result.get("warnings", [])
        return dict(
            step_no=number,
            tool_name=name,
            arguments=arguments,
            guardrail_status="PASS",
            guardrail_message=" · ".join(warnings) or "검증 통과",
            verified_result=result,
        )
    except GuardrailViolation as exc:
        return dict(
            step_no=number,
            tool_name=name,
            arguments=arguments,
            guardrail_status="BLOCKED",
            guardrail_message=exc.info["reason"],
            violation=exc.info,
            verified_result=None,
        )


def load_engine():
    raw = load_raw_csv(ROOT / "data/rsf-10min.csv")
    counts = load_counts(raw)
    model = CatBoostRegressor().load_model(str(ART / "catboost_l1.cbm"))
    return Auditor(model, joblib.load(ART / "linear_regression.joblib"), counts), counts


def pair(a, b, **condition):
    return "compare_what_if", dict(scenario_a=a, scenario_b=b, **condition)


def weekday_cases(engine):
    # 재학습 자료의 중앙값을 쓰고, 화요일 참조값을 고정한 조건도 비교합니다.

    target = (engine.train.index + HORIZON).tz_convert(TZ)
    refs = ("same_time_yesterday", "same_time_last_week")
    typical = {
        day: engine.train.loc[
            (target.dayofweek == day) & (target.hour == 17) & (target.minute == 0), list(refs)
        ]
        .median()
        .to_dict()
        for day in (1, 4)
    }
    cases = []
    for count in (80, 120):
        a = dict(date="2026-06-23", time="16:00", current_count=count, **typical[1])
        b = dict(date="2026-06-26", time="16:00", current_count=count, **typical[4])
        cases.append(pair(a, b, lock_season_to_a=True))
    for name, args in cases.copy():
        a, b = args["scenario_a"], args["scenario_b"]
        cases.append(pair(a, b | {key: a[key] for key in refs}, lock_season_to_a=True))
    return cases, typical


def cases(engine):
    sensor = SENSOR | {"source": "replay"}
    flat = SENSOR | {"current_count": 100}
    weekdays, _ = weekday_cases(engine)
    return {
        "weekday": weekdays,
        "saturday": [
            pair(
                dict(
                    date="2026-06-23",
                    time="17:00",
                    current_count=count,
                    same_time_yesterday=100,
                    same_time_last_week=100,
                ),
                dict(
                    date="2026-06-27",
                    time="17:00",
                    current_count=count,
                    same_time_yesterday=100,
                    same_time_last_week=100,
                ),
                lock_season_to_a=True,
            )
            for count in (60, 100)
        ],
        "ceiling": [
            ("run_stress_sweep", SWEEP),
            ("run_stress_sweep", SWEEP | {"reference_mode": "match_current"}),
            ("query_test_error_slice", dict(slice_name="high_occupancy_220")),
        ],
        "sensor": [
            ("explain_replay_case", SENSOR),
            pair(
                sensor | {"repair_lag10": True},
                sensor | {"overrides": {"lag_10": 0}},
                allow_sensor_glitch=True,
            ),
        ],
        "blocked": [
            pair(flat, flat | {"time": "03:00", "current_count": -10}),
            pair(flat, flat | {"current_count": -10}),
            pair(flat, flat | {"overrides": {"lag_10": 250}}),
            ("explain_replay_case", SENSOR | {"reveal_actual": True}),
        ],
    }


def sweep_drop(engine, mode):
    # 최근 관측값 13개를 일정하게 두고 전날·지난주 인원의 고정 여부를 비교합니다.

    stamp = {key: SWEEP[key] for key in ("date", "time")}
    refs = ("same_time_yesterday", "same_time_last_week")
    a, b = [
        stamp | {"current_count": v, **dict.fromkeys(refs, 100 if mode == "fixed_100" else v)}
        for v in (200, 240)
    ]
    name, args = pair(a, b)
    result = engine.run(name, args)
    matrix = pd.DataFrame([result[side]["inputs"] for side in ("a", "b")])
    leaves = engine.model.calc_leaf_indexes(matrix, thread_count=1)
    near = {}
    for side, spec in zip(("a", "b"), (a, b)):
        check = {"lag_0": spec["current_count"], **{key: spec[key] for key in refs}}
        near[side] = int(engine.train[list(check)].sub(check).abs().le(10).all(axis=1).sum())
    return {
        "pair": result,
        "trees": int(leaves.shape[1]),
        "changed_leaves": int((leaves[0] != leaves[1]).sum()),
        "train_support_within_10": near,
        "monotone_constraints": engine.model.get_all_params().get("monotone_constraints"),
    }


def sensor_diagnostic(engine, counts, comparison):
    a, b = (comparison[key] for key in ("a", "b"))
    diffs = comparison["shap_differences"]
    total = comparison["delta_catboost"]
    lag = diffs["lag_10"]
    means = {key: diffs[key] for key in ("mean_30", "mean_60", "mean_120")}
    remaining = sum(value for k, value in diffs.items() if k not in {"lag_10", *means})
    assert np.isclose(total, lag + sum(means.values()) + remaining, atol=1e-4)
    # 이 진단에서만 이동평균을 고정해 10분 전 관측값의 영향을 따로 봅니다.

    artificial = pd.DataFrame([a["inputs"]])
    artificial["lag_10"] = b["inputs"]["lag_10"]
    lag_only = float(engine.model.predict(artificial, thread_count=1).clip(0)[0]) - a["catboost"]
    left, right = counts.shift(1), counts.shift(-1)
    drop = counts.eq(0) & left.ge(30) & right.ge(30)
    target = counts.index.tz_convert(TZ)
    stamp = pd.Timestamp(f"{SENSOR['date']} {SENSOR['time']}", tz=TZ)
    return {
        "issue": stamp.isoformat(),
        "lag_0": a["inputs"]["lag_0"],
        "lag_20": a["inputs"]["lag_20"],
        "raw_lag_10": float(counts.at[stamp - pd.Timedelta(minutes=10)]),
        "interpolated_lag_10": a["inputs"]["lag_10"],
        "total": total,
        "shap_lag_10": lag,
        "shap_means": means,
        "shap_mean_total": sum(means.values()),
        "shap_remaining": remaining,
        "staged_lag_only": lag_only,
        "staged_recompute": total - lag_only,
        "zero_drop_count_all": int(drop.sum()),
        "zero_drop_count_target_hours": int(
            (drop & (target.hour >= 9) & (target.hour < 22)).sum()
        ),
    }


def generate(engine=None, counts=None):
    if engine is None:
        engine, counts = load_engine()
    reports = {
        k: [
            step(engine, i, n, a, allow_sensor_glitch=k == "sensor")
            for i, (n, a) in enumerate(plan, 1)
        ]
        for k, plan in cases(engine).items()
    }
    for key, rows in reports.items():
        assert all(
            row["guardrail_status"] == ("BLOCKED" if key == "blocked" else "PASS") for row in rows
        ), rows
    hashes = {
        file: hashlib.sha256((ART / file).read_bytes()).hexdigest()
        for file in ("catboost_l1.cbm", "linear_regression.joblib")
    }
    _, typical = weekday_cases(engine)
    payload = {
        "models": hashes,
        "test_n": len(engine.test),
        "observed_max": float(counts.max()),
        "reports": reports,
        "weekday_typical": typical,
        "drop_fixed": sweep_drop(engine, "fixed_100"),
        "drop_matched": sweep_drop(engine, "match_current"),
        "sensor": sensor_diagnostic(engine, counts, reports["sensor"][1]["verified_result"]),
    }
    (ART / "audit_findings.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return payload


if __name__ == "__main__":
    generate()
