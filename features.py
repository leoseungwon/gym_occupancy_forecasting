"""Shared, chronological 10-minute occupancy features for training and serving."""
from datetime import timedelta

import numpy as np
import pandas as pd

TZ = "America/Los_Angeles"
HORIZON = timedelta(hours=1)
START, VALIDATION, TEST, END = "2022-01-01", "2025-01-01", "2025-07-01", "2026-11-19"
FEATURE_COLUMNS = [
    "lag_0", "lag_10", "lag_20", "lag_30", "lag_60", "lag_90", "lag_120",
    "delta_30", "delta_60", "mean_30", "mean_60", "mean_120",
    "same_time_yesterday", "same_time_last_week", "hour_sin", "hour_cos",
    "season_sin", "season_cos", *(f"weekday_{day}" for day in range(7)),
    "christmas", "thanksgiving",
]


FEATURE_LABELS = {
    "lag_0": "현재 인원",
    **{f"lag_{m}": f"{m}분 전 인원" for m in (10, 20, 30, 60, 90, 120)},
    **{f"delta_{m}": f"최근 {m}분 인원 변화" for m in (30, 60)},
    **{f"mean_{m}": f"최근 {m}분 평균 인원" for m in (30, 60, 120)},
    "same_time_yesterday": "전날 목표 시각 인원",
    "same_time_last_week": "지난주 목표 시각 인원",
    "hour_sin": "목표 시각의 사인",
    "hour_cos": "목표 시각의 코사인",
    "season_sin": "연중 날짜의 사인",
    "season_cos": "연중 날짜의 코사인",
    **{f"weekday_{i}": f"목표일의 {day}요일 여부" for i, day in enumerate("월화수목금토일")},
    "christmas": "목표일의 성탄절 여부",
    "thanksgiving": "목표일의 추수감사절 여부",
}


def load_raw_csv(path):
    return pd.read_csv(path, header=None, names=["utc", "count", "low", "high"])


def load_counts(raw):
    utc = pd.to_datetime(raw["utc"], utc=True, errors="raise")
    if utc.duplicated().any() or (utc != utc.dt.floor("10min")).any():
        raise ValueError("10분 격자를 벗어났거나 중복된 관측 시각이 있습니다.")
    if not np.isfinite(raw["count"]).all() or raw["count"].lt(0).any():
        raise ValueError("관측 인원에 결측 또는 음수가 있습니다.")
    # 누락 시각을 NaN으로 남겨야 shift(6)이 실제 60분을 뜻합니다.
    return pd.Series(raw["count"].to_numpy(), index=utc).sort_index().asfreq("10min")


def past_same_local_time(counts, local_times, days):
    # 일광절약시간 전환 때도 현지 시각을 맞춥니다. 모호하거나 사라진 시각은 결측 처리합니다.
    earlier = local_times.tz_localize(None) - timedelta(days=days)
    utc = earlier.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    return counts.reindex(utc).to_numpy()


def _inputs(counts, yesterday, last_week):
    targets = (counts.index + HORIZON).tz_convert(TZ)
    target_hour = targets.hour + targets.minute / 60
    x = pd.DataFrame(index=counts.index)
    for lag in [0, 1, 2, 3, 6, 9, 12]:
        x[f"lag_{lag * 10}"] = counts.shift(lag)
    x["delta_30"] = x["lag_0"] - x["lag_30"]
    x["delta_60"] = x["lag_0"] - x["lag_60"]
    # 10분 단위 관측 3·6·12개 시점(30·60·120분 분량) 이동평균
    x["mean_30"] = counts.rolling(3).mean()
    x["mean_60"] = counts.rolling(6).mean()
    x["mean_120"] = counts.rolling(12).mean()
    x["same_time_yesterday"] = yesterday
    x["same_time_last_week"] = last_week
    # 시각과 계절의 양 끝이 이어지도록 원 위의 두 좌표로 표현합니다.
    x["hour_sin"] = np.sin(target_hour * 2 * np.pi / 24)
    x["hour_cos"] = np.cos(target_hour * 2 * np.pi / 24)
    x["season_sin"] = np.sin((targets.dayofyear - 1) * 2 * np.pi / 365.25)
    x["season_cos"] = np.cos((targets.dayofyear - 1) * 2 * np.pi / 365.25)
    for day in range(7):
        x[f"weekday_{day}"] = (targets.dayofweek == day).astype(float)
    x["christmas"] = ((targets.month == 12) & (targets.day == 25)).astype(float)
    x["thanksgiving"] = (
        (targets.month == 11)
        & (targets.dayofweek == 3)
        & (targets.day >= 22)
        & (targets.day <= 28)
    ).astype(float)
    return x[FEATURE_COLUMNS]


def build_frame(counts):
    targets = (counts.index + HORIZON).tz_convert(TZ)
    x = _inputs(counts, past_same_local_time(counts, targets, 1),
                past_same_local_time(counts, targets, 7))
    y = counts.reindex(counts.index + HORIZON).to_numpy()
    # 7개 lag 외에도 최근 2시간 양 끝을 포함한 13개 시점이 연속으로 관측되어야 합니다.
    complete = x.notna().all(axis=1) & counts.rolling(13).count().eq(13) & np.isfinite(y)
    hours = (9 <= targets.hour) & (targets.hour < 22)
    eligible = complete & hours
    return x.loc[eligible], pd.Series(y, index=x.index).loc[eligible]


def split(x, y, start, stop):
    beginning, ending = (pd.Timestamp(day, tz=TZ).tz_convert("UTC") for day in (start, stop))
    # 기준 시각이 학습에 속해도 정답이 다음 기간에 걸치면 제외합니다.
    mask = (x.index >= beginning) & (x.index + HORIZON < ending)
    return x.loc[mask], y.loc[mask]


def issue_time(value):
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.minute % 10 or ts.second or ts.microsecond or ts.nanosecond:
        raise ValueError("기준 시각은 10분 단위로 입력해 주세요.")
    local = ts.tz_convert(TZ) if ts.tzinfo else ts
    if not 8 <= local.hour < 21:
        raise ValueError("기준 시각은 현지 08:00~20:50, 목표 시각은 09:00~21:50입니다.")
    return local if local.tzinfo else local.tz_localize(TZ)


def history_grid(issue):
    return pd.date_range(end=issue.tz_convert("UTC"), periods=13, freq="10min")


def build_replay_features(counts, issue_local_ts):
    issue = issue_time(issue_local_ts)
    known = counts.loc[:issue.tz_convert("UTC")]
    history = known.reindex(history_grid(issue))
    if history.isna().any():
        raise ValueError("최근 2시간의 10분 관측이 누락되어 예측할 수 없습니다.")
    target = pd.DatetimeIndex([issue + HORIZON])
    yesterday, last_week = (past_same_local_time(known, target, days)[0] for days in (1, 7))
    if not np.isfinite([yesterday, last_week]).all():
        raise ValueError("전날 또는 지난주 목표 시각의 관측이 누락되었습니다.")
    return features_from_history(history, yesterday, last_week), history


def features_from_history(history, yesterday, last_week):
    """Build one row from 13 chronological counts and two observed reference values."""
    return _inputs(history, yesterday, last_week).tail(1)


def build_live_features(issue_local_ts, current, ago30, ago60, ago120, yesterday, last_week):
    issue = issue_time(issue_local_ts)
    anchors = [ago120, ago60, ago30, current]
    if not np.isfinite([*anchors, yesterday, last_week]).all():
        raise ValueError("인원은 유한한 숫자로 입력해 주세요.")
    values = np.interp(np.arange(0, 121, 10), [0, 60, 90, 120], anchors)
    history = pd.Series(values, index=history_grid(issue))
    return features_from_history(history, yesterday, last_week), history


def classify_grade(count, cuts):
    return ("여유", "보통", "혼잡")[np.searchsorted(cuts, count, side="right")]
