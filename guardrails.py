"""Typed model-tool inputs; no arbitrary expression or estimator parameters are accepted."""
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from features import issue_time

MAX_CALLS, MAX_SWEEP = 5, 15


class GuardrailViolation(ValueError):
    def __init__(self, code, reason, blocked_input, suggestion):
        super().__init__(reason)
        self.info = dict(code=code, reason=reason, blocked_input=blocked_input, suggestion=suggestion)


def block(code, reason, value, suggestion):
    raise GuardrailViolation(code, reason, value, suggestion)


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Number = Annotated[float, Field(strict=True)]


class Moment(Arguments):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    time: str = Field(pattern=r"^\d{2}:\d{2}$")


class Replay(Moment):
    reveal_actual: StrictBool = False


class Scenario(Moment):
    source: Literal["flat", "replay"] = "flat"
    current_count: Number | None = None
    same_time_yesterday: Number | None = None
    same_time_last_week: Number | None = None
    overrides: dict[str, Number] = Field(default_factory=dict)
    repair_lag10: StrictBool = False


class Pair(Arguments):
    scenario_a: Scenario
    scenario_b: Scenario
    allow_sensor_glitch: StrictBool = False
    lock_season_to_a: StrictBool = False


class Sweep(Moment):
    current_counts: list[Number] = Field(min_length=1, max_length=MAX_SWEEP)
    trend_mode: Literal["flat", "current_only"] = "flat"
    reference_mode: Literal["fixed_100", "match_current"] = "fixed_100"


class Slice(Arguments):
    slice_name: Literal["high_occupancy_220", "zero_actual", "afternoon_surge",
                        "ex_ante_afternoon", "rapid_increase", "rapid_decrease",
                        "worst_5_errors", "weekday_vs_saturday_evening"]


SCHEMAS = {"explain_replay_case": Replay, "compare_what_if": Pair,
           "run_stress_sweep": Sweep, "query_test_error_slice": Slice}


def validate(name, arguments):
    if name not in SCHEMAS:
        block("unknown_tool", "등록되지 않은 도구입니다.", name, "공개된 네 도구 중 하나를 선택하세요.")
    try:
        return SCHEMAS[name].model_validate(arguments)
    except ValidationError as exc:
        error = exc.errors()[0]
        block("invalid_schema", f"허용하지 않는 항목 또는 값입니다 ({'.'.join(map(str,error['loc']))}).",
              arguments, "원시 인원과 기준 시각만 지정하고 스윕은 1~15개 지점에서만 비교하세요.")


def moment(args):
    try:
        return issue_time(args.date + " " + args.time)
    except (ValueError, OverflowError) as exc:
        block("invalid_time", "유효한 현지 날짜와 08:00~20:50의 10분 단위 기준 시각이 필요합니다.",
              [args.date, args.time], "예: 2026-06-30 16:20")


def validate_counts(values):
    warnings = []
    for value in values:
        if not math.isfinite(value) or not 0 <= value <= 300:
            block("count_range", "인원이 감사 허용 범위(0~300명)를 벗어났습니다.", value, "0~300명을 입력하세요.")
        if value > 275 and "원본 관측 상한(275명) 초과" not in warnings:
            warnings.append("원본 관측 상한(275명) 초과")
    return warnings


def observations(history, refs, glitch):
    warnings = validate_counts([*history, *refs])
    jump = max(abs(b-a) for a, b in zip(history, history[1:]))
    if jump > 100 and not glitch:
        block("jump", "인접 10분의 변화가 100명을 초과합니다.", jump, "입력을 수정하거나 센서 오류 모드를 명시적으로 허용하세요.")
    if glitch:
        warnings.append("센서 오류 시뮬레이션")
    return warnings
