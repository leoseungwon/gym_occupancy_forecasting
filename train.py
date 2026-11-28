"""Train and evaluate a 60-minute occupancy forecast, then export the replay site."""

# 터미널 인자 처리, 원본 파일 해시 비교, JSON 결과 저장에 쓰는 표준 라이브러리입니다.
import joblib
import argparse
import tempfile
import os
import hashlib
import json
from time import perf_counter
# timedelta는 시간의 길이, Path는 파일 경로, urlopen은 원본을 내려받는 데 사용합니다.
from datetime import timedelta
from pathlib import Path
from urllib.request import urlopen

# NumPy는 수치 배열 계산, pandas는 시각이 붙은 표와 시계열을 다룹니다.
import numpy as np
import pandas as pd
# 두 학습 모델과 오차 계산 함수를 가져옵니다. threadpool_limits는 내부 병렬 계산의 스레드 수를 제한합니다.
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits
from demo_cases import default_replay_case

from features import (TZ, HORIZON, START, VALIDATION, TEST, END, FEATURE_COLUMNS,
                      build_frame, split, past_same_local_time, load_raw_csv,
                      load_counts as sensor_counts, build_replay_features)

# 현재 작업 디렉터리와 무관하게 train.py가 들어 있는 폴더를 기준으로 경로를 찾습니다.
ROOT = Path(__file__).resolve().parent
# SOURCE는 CSV 다운로드 주소입니다. SOURCE_INFO와 HOLIDAY_NOTICE는 결과에 남기는 설명 및 공지 주소입니다.
SOURCE = "https://aozerov.com/berkeley/weightroom/data.txt"
SOURCE_INFO = "https://aozerov.com/berkeley/weightroom/"
HOLIDAY_NOTICE = "https://studentaffairs.berkeley.edu/news-messages/winter-break-curtailment-details-for-student-affairs/"
# 별도 휴관 시연에 쓰는 날짜입니다. 이 관측을 최종 평가 표본으로 추가하지 않습니다.
CLOSURE_DATE = "2024-12-25"

# 왼쪽 키는 계산 결과와 웹 데이터에서 쓰고, 오른쪽 문자열은 화면에 표시합니다.
METHODS = {
    "persistence": "현재 인원",
    "weekly": "지난주 같은 시간",
    "linear": "선형회귀",
    "forest": "Random Forest",
    "boosting": "히스토그램 부스팅",
    "catboost_l1": "CatBoost L1",
}


# 헤더 없는 CSV를 읽어서 UTC가 인덱스인 인원 시계열과 원본 정보 딕셔너리를 반환합니다.
def load_counts(path, refresh):
    # 파일이 없거나 --refresh를 사용했을 때만 다운로드합니다. 기본 실행에서는 저장된 스냅샷을 사용합니다.
    if refresh or not path.exists():
        # with 블록은 파일을 읽은 뒤 네트워크 응답을 닫습니다. timeout은 다운로드 대기 제한입니다.
        with urlopen(SOURCE, timeout=35) as response:
            payload = response.read()
        # parents=True는 상위 폴더도 만들고, exist_ok=True는 이미 있으면 그대로 사용합니다.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    csv = load_raw_csv(path)
    counts = sensor_counts(csv)

    # 메타데이터는 결과의 원본을 확인할 수 있도록 남깁니다. SHA-256이 같으면 같은 스냅샷을 사용했는지 확인할 수 있습니다.
    meta = {
        "url": SOURCE,
        "descriptionUrl": SOURCE_INFO,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(csv),
        "firstUtc": counts.index.min().isoformat(),
        "lastUtc": counts.index.max().isoformat(),
        # missingSlots는 10분 간격으로 확인했을 때 관측값이 없는 시각의 수입니다.
        "missingSlots": int(counts.isna().sum()),
        # between은 양 끝을 포함하며 ~는 참과 거짓을 뒤집습니다. low/high 불일치는 집계만 하고 이 조건으로 행을 버리지 않습니다.
        "countOutsideBounds": int((~csv["count"].between(csv["low"], csv["high"])).sum()),
    }
    return counts, meta


# 선형회귀·랜덤포레스트·히스토그램 부스팅을 만듭니다. 기준선 두 개는 아래 predictions에서 바로 계산합니다.
def predictors():
    return {
        "linear": LinearRegression(),
        # 작은 잎의 과적합을 줄이고 반복 시간을 제한하기 위해 트리 100개, 잎당 최소 20행을 사용합니다.
        "forest": RandomForestRegressor(n_estimators=100, criterion="squared_error",
                                        min_samples_leaf=20, n_jobs=-1, random_state=42),
        # 히스토그램 부스팅은 입력의 수치 범위를 구간화하고, 기존 예측의 오차를 줄이는 작은 트리를 차례로 더합니다.
        "boosting": HistGradientBoostingRegressor(
            # absolute_error는 절댓값 손실, learning_rate는 각 트리의 반영 크기입니다. max_iter와 max_leaf_nodes는 반복 수와 트리의 잎 수를 제한합니다.
            loss="absolute_error", learning_rate=0.08, max_iter=170, max_leaf_nodes=31,
            # 잎에 필요한 최소 표본은 55개이며 L2로 잎 값을 규제합니다. 자동 조기 종료는 끄고 재현성을 위해 시드를 지정합니다.
            min_samples_leaf=55, l2_regularization=1.0, early_stopping=False, random_state=21,
        ),
    }


def catboost_model():
    return CatBoostRegressor(loss_function="MAE", iterations=650, learning_rate=0.07, depth=7,
                             thread_count=4, random_seed=21, verbose=False, allow_writing_files=False)


def compare_models(x, y, source):
    """최종 테스트를 열지 않고 여섯 후보의 반기 점수와 학습·추론 경과 시간을 저장합니다."""
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor
    from sklearn.base import clone

    models = predictors()
    models.update({
        "xgboost_l1": XGBRegressor(objective="reg:absoluteerror", n_estimators=550,
                                   learning_rate=.055, max_depth=6, tree_method="hist", n_jobs=4, random_state=21),
        "lightgbm_l1": LGBMRegressor(objective="regression_l1", n_estimators=550, learning_rate=.055,
                                     num_leaves=31, min_child_samples=40, n_jobs=4, random_state=21,
                                     verbosity=-1, deterministic=True, force_col_wise=True),
        "catboost_l1": catboost_model(),
    })
    bounds = ["2024-01-01", "2024-07-01", VALIDATION, TEST]
    rows = []
    with threadpool_limits(limits=4):
        for start, end in zip(bounds, bounds[1:]):
            tx, ty = split(x, y, START, start)
            vx, vy = split(x, y, start, end)
            assert tx.shape[1] == vx.shape[1] == 27 and tx.index.max() + HORIZON < vx.index.min()
            for name, candidate in models.items():
                model = clone(candidate)
                before = perf_counter()
                model.fit(tx, ty)
                fitted = perf_counter()
                pred = model.predict(vx).clip(0)
                finished = perf_counter()
                rows.append(dict(model=name, start=start, end=end, train_n=len(tx), validation_n=len(vx),
                                 fit_seconds=fitted-before, predict_seconds=finished-fitted,
                                 **score(vy,{name:pred})[name]))
    summary = pd.DataFrame(rows).groupby("model").agg(
        mae=("mae","mean"), rmse=("rmse","mean"), fit_seconds=("fit_seconds","sum"),
        predict_seconds=("predict_seconds","sum")).to_dict("index")
    results = dict(source_sha256=source["sha256"], features=list(x.columns), folds=rows,
                   summary=summary, parameters={k:v.get_params() for k,v in models.items()})
    # JSON에는 비수치 결측 표시를 null로 기록합니다 (XGBoost의 missing 매개변수).
    results["parameters"]["xgboost_l1"]["missing"] = None
    path = ROOT / "results" / "model_cv.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(pd.DataFrame(summary).T.to_string())


def boosting_cv(x, y):
    """세 반기를 차례로 예측해 설정별 검증 MAE(명)를 계산합니다."""
    # 초기 모델을 복제한 뒤 지정한 인수 하나만 바꾸면 그 설정의 영향을 비교할 수 있습니다.
    from sklearn.base import clone
    fixed = predictors()["boosting"]
    changes = {
        "초기 설정": {},
        "제곱오차 손실": {"loss": "squared_error"},
        "학습률 0.05": {"learning_rate": 0.05},
        "학습률 0.10": {"learning_rate": 0.10},
        "반복 100회": {"max_iter": 100},
        "반복 230회": {"max_iter": 230},
        "최소 잎 표본 20": {"min_samples_leaf": 20},
        "최소 잎 표본 90": {"min_samples_leaf": 90},
        "L2 규제 0": {"l2_regularization": 0},
        "L2 규제 3": {"l2_regularization": 3},
        "자동 조기 종료": {"early_stopping": "auto"},
    }
    # 각 후보는 초기 설정에서 출발합니다. 앞 후보의 변경 사항이 다음 후보로 이어지지 않습니다.
    candidates = {name: clone(fixed).set_params(**params) for name, params in changes.items()}
    # 전체 기본값은 별도의 비교군입니다. 난수 시드는 모든 후보에서 같습니다.
    candidates["라이브러리 기본값"] = HistGradientBoostingRegressor(random_state=21)
    # 인접한 두 날짜 사이의 반기를 검증합니다. 마지막 경계는 최종 평가의 시작일입니다.
    boundaries = ["2024-01-01", "2024-07-01", VALIDATION, TEST]
    scores = {}
    with threadpool_limits(limits=4):
        for start, stop in zip(boundaries, boundaries[1:]):
            # 학습 시작일은 고정하고 검증 시작 직전까지 과거 기록을 누적합니다.
            train_x, train_y = split(x, y, START, start)
            # split은 기준 시각과 60분 뒤 정답 시각이 모두 이 반기에 들어오는 행만 남깁니다.
            valid_x, valid_y = split(x, y, start, stop)
            scores[start] = {}
            for name, candidate in candidates.items():
                # 매 반기에 새 모델을 학습하고 그 반기의 실제 인원과 예측을 비교합니다.
                model = clone(candidate).fit(train_x, train_y)
                forecast = model.predict(valid_x).clip(0)
                scores[start][name] = mean_absolute_error(valid_y, forecast)
    # 각 반기에 동일한 가중치를 주고 평균 MAE가 작은 순으로 정렬합니다.
    result = pd.DataFrame(scores)
    result["평균 MAE"] = result.mean(axis=1)
    return result.sort_values("평균 MAE")


# 같은 입력 행에 대한 기준선과 학습 모델의 예측 배열을 한 사전으로 돌려줍니다.
def predictions(x, models):
    return {
        # 현재 인원 유지 기준선은 지금 62명이면 한 시간 뒤에도 62명이라고 예측합니다.
        "persistence": x["lag_0"].to_numpy(),
        # 주간 기준선은 지난주 같은 목표 시각의 112명을 그대로 사용합니다.
        "weekly": x["same_time_last_week"].to_numpy(),
        # **는 학습 모델의 예측 사전을 앞 사전에 합칩니다. clip(0)은 음수만 0으로 올리며 상한은 지정하지 않습니다.
        **{name: model.predict(x).clip(0) for name, model in models.items()},
    }


# 모든 방법은 같은 정답 배열과 비교하므로 인원 오차를 직접 비교할 수 있습니다.
def score(y, estimates):
    return {
        name: {
            # MAE는 |예측−실제|의 평균입니다. 90.83과 실제 92를 비교한 한 건의 절대 오차는 1.17명입니다.
            "mae": float(mean_absolute_error(y, predicted)),
            # RMSE는 오차를 제곱해 평균 낸 뒤 제곱근을 취합니다. 단위가 다시 명이 되며 큰 오차의 영향이 커집니다.
            "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
            # bias는 부호를 유지한 오차의 평균입니다. 양수는 평균적인 과대예측, 음수는 평균적인 과소예측을 뜻합니다.
            "bias": float(np.mean(predicted - y.to_numpy())),
        }
        for name, predicted in estimates.items()
    }


# 오차 딕셔너리에 평가 표본 수와 반개구간 날짜 범위를 함께 기록합니다.
def period(x, y, dates, estimates):
    return {"n": len(x), "start": dates[0], "endExclusive": dates[1], "scores": score(y, estimates)}


# 히트맵은 2025년 원본 관측을 요약하는 탐색 결과입니다. 최종 평가 표본을 따로 평가하는 작업과 구분합니다.
def weekday_heatmap(counts):
    local = counts.index.tz_convert(TZ)
    base = counts[(local.year == 2025) & (local.hour >= 7) & (local.hour < 23)]
    hour = base.index.tz_convert(TZ)
    # 요일과 시(hour)가 같은 관측을 평균 내고, unstack으로 요일×시간 표를 만듭니다.
    grid = base.groupby([hour.dayofweek, hour.hour]).mean().unstack()
    return {"year": 2025, "firstHour": 7, "values": grid.round(1).to_numpy().tolist()}


# 웹앱이 읽을 날짜별 관측 및 사전 계산한 예측을 준비합니다.
def replay_days(counts, x_test, test_estimates, winner):
    forecasts = pd.DataFrame({
        "model": test_estimates[winner], "weekly": test_estimates["weekly"],
    }, index=x_test.index)
    # 첫 평가 시각 이전 하루부터 잘라 현지 날짜로 묶습니다. 뒤의 날짜 조건에서 실제 평가 날짜를 확정합니다.
    in_range = counts.loc[forecasts.index.min().floor("D") - timedelta(days=1):]
    local = in_range.index.tz_convert(TZ)
    days = {}
    for date, samples in in_range.groupby(local.strftime("%Y-%m-%d")):
        if date < TEST or date >= END:
            continue
        hours = samples.index.tz_convert(TZ)
        # 웹 그래프에 쓸 원본 관측 시각 범위입니다. 22:50까지 포함합니다.
        samples = samples[(hours.hour >= 6) & (hours.hour <= 22)]
        if samples.empty:
            continue
        by_minute = {}
        for ts, count in samples.items():
            minute = ts.tz_convert(TZ).strftime("%H:%M")
            # 실측 인원이 없으면 None을 저장합니다. JSON에 쓰면 null이므로 웹앱에서 0명과 구분할 수 있습니다.
            by_minute[minute] = None if pd.isna(count) else int(count)
        # 그 날짜의 관측 인덱스와 예측을 맞추고, 예측이 없는 시각은 건너뜁니다.
        rows = forecasts.reindex(samples.index).dropna()
        # 예측 한 건의 저장 형식은 기준 시각을 키로 사용하는 [모델 예측, 지난주 인원]입니다. 모델 예측은 웹용으로만 두 자리 반올림합니다.
        offers = {
            ts.tz_convert(TZ).strftime("%H:%M"): [
                round(row.model, 2),
                int(row.weekly),
            ]
            for ts, row in rows.iterrows()
        }
        if offers:
            days[date] = {"actual": by_minute, "forecasts": offers}
    if not days:
        raise ValueError("No replay dates in test data.")
    # 공지로 확인한 크리스마스 휴관은 별도 날짜입니다. 실제로 전부 0인지 검사하고 예측 없이 공지 링크만 함께 저장합니다.
    closure_start = pd.Timestamp(CLOSURE_DATE, tz=TZ)
    closure_end = closure_start + pd.DateOffset(days=1)
    closure = counts[(counts.index >= closure_start) & (counts.index < closure_end)]
    if closure.empty or not closure.eq(0).all():
        raise ValueError("Documented closure example does not match the observed count.")
    days[CLOSURE_DATE] = {
        "closed": True,
        "notice": HOLIDAY_NOTICE,
        "actual": {ts.tz_convert(TZ).strftime("%H:%M"): int(count) for ts, count in closure.items()},
        "forecasts": {},
    }
    # 날짜 오름차순으로 정리합니다. YYYY-MM-DD 문자열은 사전순과 시간순이 같습니다.
    return dict(sorted(days.items()))


# 직접 실행하면 원본 준비 → 변수 생성 → 학습·검증·평가 → 결과 저장 순으로 실행됩니다.
def export_artifacts(counts, source, source_path, model, train_y, test_x, test_y, refit_n):
    """Publish the native model only after its reload reproduces the fixed evaluation."""
    destination = ROOT / "artifacts"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        cbm = Path(scratch) / "catboost_l1.cbm"
        model.save_model(str(cbm))
        loaded = CatBoostRegressor()
        loaded.load_model(str(cbm))
        assert list(loaded.feature_names_) == FEATURE_COLUMNS
        estimates = loaded.predict(test_x, thread_count=4).clip(0)
        cuts = train_y.quantile([1/3, 2/3]).tolist()
        actual_grade, predicted_grade = (np.digitize(v, cuts) for v in (test_y, estimates))
        crowded = actual_grade == 2
        metrics = {
            "mae": float(mean_absolute_error(test_y, estimates)),
            "rmse": float(np.sqrt(mean_squared_error(test_y, estimates))),
            "grade_accuracy": float((actual_grade == predicted_grade).mean()),
            "crowded_recall": float((predicted_grade[crowded] == 2).mean()),
        }
        assert (len(test_x), refit_n, cuts) == (39468, 99372, [61., 110.])
        assert (round(metrics["mae"], 4), round(metrics["rmse"], 4)) == (9.9284, 14.1031)
        assert [round(metrics[k] * 100, 2) for k in ("grade_accuracy", "crowded_recall")] == [84.51, 78.42]

        first = default_replay_case(load_raw_csv(source_path), test_x.index)
        ordinary = pd.Timestamp("2026-10-26 16:00", tz=TZ)
        worst = test_x.index[np.abs(estimates - test_y.to_numpy()).argmax()].tz_convert(TZ)
        presets = []
        for label, ts in [("정상 범위 평일 오후", first), ("평일 저녁", ordinary), ("최대 오차", worst)]:
            row, _ = build_replay_features(counts, ts)
            np.testing.assert_array_equal(row.to_numpy(), test_x.loc[[ts]].to_numpy())
            presets.append({"label": label, "date": ts.strftime("%Y-%m-%d"), "time": ts.strftime("%H:%M")})
        target = (train_y.index + HORIZON).tz_convert(TZ)
        typical = train_y.groupby([target.dayofweek, target.hour]).mean().unstack()
        lookup = {str(day): {str(hour): float(typical.loc[day, hour]) for hour in range(9, 22)}
                  for day in range(7)}
        metadata = {
            "model_name": "CatBoost L1", "feature_columns": FEATURE_COLUMNS,
            "grade_cuts": cuts, "test_metrics": metrics, "refit_n": refit_n, "test_n": len(test_y),
            "test_start": TEST, "test_end_exclusive": END, "source": source,
            "model_sha256": hashlib.sha256(cbm.read_bytes()).hexdigest(),
            "typical_by_weekday_hour": lookup, "presets": presets, "heatmap": weekday_heatmap(counts),
            "test_mae": {"현재 인원 유지": float(mean_absolute_error(test_y, test_x["lag_0"])),
                         "지난주 같은 시각": float(mean_absolute_error(test_y, test_x["same_time_last_week"])),
                         "CatBoost L1": metrics["mae"]},
        }
        manifest = Path(scratch) / "metadata.json"
        manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(cbm, destination / cbm.name)
        os.replace(manifest, destination / manifest.name)
    print(json.dumps(metrics, ensure_ascii=False))


def export_linear(x, y):
    assert len(y) == 99372 and list(x.columns) == FEATURE_COLUMNS
    folder = ROOT / "artifacts"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        path = Path(scratch) / "linear_regression.joblib"
        joblib.dump(LinearRegression().fit(x, y), path)
        os.replace(path, folder / path.name)


def main():
    """The notebook owns validation, model selection and the final fit."""
    import subprocess
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-model", action="store_true", help="Run the full validated selection and export pipeline.")
    parser.add_argument("--export-linear", action="store_true")
    args = parser.parse_args()
    if args.export_linear:
        counts, _ = load_counts(ROOT/"data/rsf-10min.csv", False)
        export_linear(*split(*build_frame(counts), START, TEST))
    else:
        subprocess.run([sys.executable, str(ROOT/"scripts/run_notebook.py")], check=True)


if __name__ == "__main__":
    main()
