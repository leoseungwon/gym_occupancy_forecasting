"""예측 오차와 독립적으로 웹 시연 사례를 고릅니다."""
import pandas as pd

from features import HORIZON, TZ


def default_replay_case(raw, eligible_index):
    """시연 시각을 고정하고 두 조건을 만족하는 다음 평일을 고릅니다."""
    stamp = pd.DatetimeIndex(pd.to_datetime(raw["utc"], utc=True))
    inside = pd.Series(raw["count"].between(raw["low"], raw["high"]).to_numpy(), index=stamp)
    local = eligible_index.tz_convert(TZ)
    candidates = eligible_index[
        (local >= pd.Timestamp("2026-06-30 16:20", tz=TZ))
        & (local.dayofweek < 5) & (local.hour == 16) & (local.minute == 20)
    ]
    for issue in candidates:
        future = pd.date_range(issue, periods=7, freq="10min")
        if inside.get(issue, False) and inside.get(issue + HORIZON, False) and future.isin(stamp).all():
            return issue.tz_convert(TZ)
    raise ValueError("시연 기준을 만족하는 관측이 없습니다.")
