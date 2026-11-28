"""Selection of a bounded replay demonstration without conditioning on prediction errors."""
import pandas as pd

from features import HORIZON, TZ


def default_replay_case(raw, eligible_index):
    """Keep the original demo clock. Use the first later weekday with both bounds satisfied."""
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
