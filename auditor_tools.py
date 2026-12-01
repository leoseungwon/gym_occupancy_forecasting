"""조건별 예측값과 SHAP 기여도, 테스트 구간별 오차를 계산합니다."""

import numpy as np
import pandas as pd
from catboost import Pool

from features import (
    END,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    HORIZON,
    START,
    TEST,
    TZ,
    build_frame,
    build_replay_features,
    classify_grade,
    features_from_history,
    history_grid,
    split,
)
from guardrails import block, moment, observations, validate, validate_counts


class Auditor:
    def __init__(self, catboost, linear, counts):
        self.model, self.linear, self.counts = catboost, linear, counts
        if list(linear.feature_names_in_) != FEATURE_COLUMNS:
            raise ValueError("선형회귀 입력 열이 일치하지 않습니다.")
        frame = build_frame(counts)
        self.train, refit_targets = split(*frame, START, TEST)
        self.grade_cuts = refit_targets.quantile([1 / 3, 2 / 3]).tolist()
        x, y = split(*frame, TEST, END)
        self.test = pd.DataFrame(
            {
                "actual": y,
                "current": x.lag_0,
                "forecast": self.model.predict(x, thread_count=4).clip(0),
            }
        )
        self.test.index = self.test.index.tz_convert(TZ)

    def run(self, name, arguments, *, allow_sensor_glitch=False, allow_reveal=False):
        params = validate(name, arguments)
        if name == "explain_replay_case":
            if params.reveal_actual and not allow_reveal:
                block(
                    "blind",
                    "블라인드 감사에서는 정답을 공개할 수 없습니다.",
                    True,
                    "실측 공개를 직접 허용하세요.",
                )
            return self.explain_replay_case(params)
        if name == "compare_what_if":
            if params.allow_sensor_glitch and not allow_sensor_glitch:
                block(
                    "consent",
                    "센서 오류 모드는 사용자 동의가 필요합니다.",
                    True,
                    "화면에서 센서 오류 모드를 선택하세요.",
                )
            return self.compare_what_if(params)
        if name == "run_stress_sweep":
            return self.run_stress_sweep(params)
        if params.slice_name == "worst_5_errors" and not allow_reveal:
            block(
                "blind",
                "블라인드 감사에서는 개별 최악 시각을 공개할 수 없습니다.",
                params.slice_name,
                "집계 구간을 선택하거나 공개를 직접 허용하세요.",
            )
        return self.query_test_error_slice(params.slice_name, allow_reveal)

    def replay(self, stamp):
        if not TEST <= stamp.date().isoformat() < END:
            block(
                "test_date",
                "최종 평가 기간 밖입니다.",
                str(stamp),
                "2025-07-01~2026-11-18을 선택하세요.",
            )
        try:
            return build_replay_features(self.counts, stamp)
        except ValueError as exc:
            block("missing_history", str(exc), str(stamp), "관측이 완비된 기준 시각을 선택하세요.")

    def explanation(self, row):
        raw = float(self.model.predict(row, thread_count=1)[0])
        linear = float(self.linear.predict(row)[0])
        shap = self.model.get_feature_importance(Pool(row), type="ShapValues", thread_count=1)[0]
        parts = dict(zip(FEATURE_COLUMNS, map(float, shap[:-1])))
        ordered = sorted(parts, key=parts.get)

        def entries(names):
            return [{"feature": k, "label": FEATURE_LABELS[k], "value": parts[k]} for k in names]

        return {
            "catboost": max(0.0, raw),
            "raw_catboost": raw,
            "linear": max(0.0, linear),
            "raw_linear": linear,
            "base_value": float(shap[-1]),
            "shap_values": parts,
            "top_positive": entries([k for k in reversed(ordered) if parts[k] > 0][:5]),
            "top_negative": entries([k for k in ordered if parts[k] < 0][:5]),
        }

    def explain_replay_case(self, args):
        stamp = moment(args)
        row, history = self.replay(stamp)
        warnings = observations(history.to_list(), row.iloc[0, 12:14], False)
        result = self.explanation(row)
        result.update(
            issue_time=str(stamp), current_count=float(history.iloc[-1]), warnings=warnings
        )
        if args.reveal_actual:
            actual = self.counts.get(stamp + HORIZON)
            if pd.isna(actual):
                block(
                    "missing_actual",
                    "목표 실측이 없습니다.",
                    str(stamp),
                    "다른 시점을 선택하세요.",
                )
            result.update(
                actual_count=float(actual),
                model_error=abs(result["catboost"] - actual),
                persistence_error=abs(history.iloc[-1] - actual),
            )
        return result

    def scenario(self, spec, glitch):
        stamp = moment(spec)
        validate_counts(
            [
                v
                for v in (
                    spec.current_count,
                    spec.same_time_yesterday,
                    spec.same_time_last_week,
                    *spec.overrides.values(),
                )
                if v is not None
            ]
        )
        if spec.current_count is not None and "lag_0" in spec.overrides:
            block(
                "ambiguous_input",
                "현재 인원이 두 번 지정되었습니다.",
                "lag_0",
                "current_count와 lag_0 중 하나만 사용하세요.",
            )
        if spec.source == "replay":
            row, history = self.replay(stamp)
            history = history.copy()
            refs = row[["same_time_yesterday", "same_time_last_week"]].iloc[0].tolist()
        else:
            if spec.current_count is None:
                block(
                    "missing_count",
                    "고정 이력에는 현재 인원이 필요합니다.",
                    None,
                    "current_count를 지정하세요.",
                )
            history = pd.Series(spec.current_count, index=history_grid(stamp))
            refs = [100.0, 100.0]
        if spec.current_count is not None:
            history.iloc[-1] = spec.current_count
        for key, value in spec.overrides.items():
            allowed = {f"lag_{m}": -1 - m // 10 for m in range(0, 121, 10)}
            if key not in allowed:
                block(
                    "derived_feature",
                    "파생변수 직접 지정은 허용하지 않습니다.",
                    key,
                    "0~120분의 10분 단위 lag만 입력하세요.",
                )
            history.iloc[allowed[key]] = value
        if spec.repair_lag10:
            if "lag_10" in spec.overrides:
                block(
                    "ambiguous_input",
                    "10분 전 값과 보간을 동시에 지정했습니다.",
                    "lag_10",
                    "한 방식만 지정하세요.",
                )
            history.iloc[-2] = (history.iloc[-3] + history.iloc[-1]) / 2
        for i, override in enumerate((spec.same_time_yesterday, spec.same_time_last_week)):
            if override is not None:
                refs[i] = override
        warnings = observations(history.tolist(), refs, glitch)
        return features_from_history(history, *refs), warnings

    def compare_what_if(self, args):
        # 양쪽 조건 모두 통과해야 첫 모델 호출이 일어납니다.
        rows = [
            self.scenario(s, args.allow_sensor_glitch) for s in (args.scenario_a, args.scenario_b)
        ]
        if args.lock_season_to_a:
            season = ["season_sin", "season_cos"]
            rows[1][0].loc[:, season] = rows[0][0][season].to_numpy()
        a, b = (self.explanation(row) for row, _ in rows)
        for result, (row, _) in zip((a, b), rows):
            result["inputs"] = {k: float(v) for k, v in row.iloc[0].items()}
        differences = {k: b["shap_values"][k] - a["shap_values"][k] for k in FEATURE_COLUMNS}
        return {
            "a": a,
            "b": b,
            "delta_catboost": b["catboost"] - a["catboost"],
            "delta_linear": b["linear"] - a["linear"],
            "season_locked": args.lock_season_to_a,
            "shap_differences": differences,
            "shap_changes": [
                {"feature": k, "label": FEATURE_LABELS[k], "value": differences[k]}
                for k in sorted(differences, key=lambda k: abs(differences[k]), reverse=True)[:5]
            ],
            "warnings": sorted(set(rows[0][1] + rows[1][1])),
        }

    def run_stress_sweep(self, args):
        stamp = moment(args)
        rows, warnings, references = [], set(), []
        for current in args.current_counts:
            ref = current if args.reference_mode == "match_current" else 100.0
            history = pd.Series(
                current if args.trend_mode == "flat" else 100.0, index=history_grid(stamp)
            )
            history.iloc[-1] = current
            warnings.update(observations(history.tolist(), [ref, ref], False))
            rows.append(features_from_history(history, ref, ref))
            references.append(ref)
        x = pd.concat(rows)
        cat = self.model.predict(x, thread_count=1).clip(0)
        linear = self.linear.predict(x).clip(0)
        points = [
            {
                "current": c,
                "catboost": float(y),
                "linear": float(l),
                "grade": classify_grade(y, self.grade_cuts),
                "yesterday": ref,
                "last_week": ref,
            }
            for c, y, l, ref in zip(args.current_counts, cat, linear, references)
        ]
        return {
            "points": points,
            "catboost_max": float(cat.max()),
            "warnings": sorted(warnings),
            "trend_mode": args.trend_mode,
            "reference_mode": args.reference_mode,
            "reference_counts": [100, 100] if args.reference_mode == "fixed_100" else None,
        }

    def query_test_error_slice(self, name, reveal=False):
        t = self.test

        def stats(data):
            error = (data.forecast - data.actual).abs()
            return {
                "n": len(data),
                "catboost_mae": float(error.mean()),
                "catboost_rmse": float(np.sqrt((error**2).mean())),
                "persistence_mae": float((data.current - data.actual).abs().mean()),
                "underpredicted": int((data.forecast < data.actual).sum()),
                "max_prediction": float(data.forecast.max()),
                **({"representative": str(error.idxmax())} if reveal else {}),
            }

        if name == "weekday_vs_saturday_evening":
            evening = t[t.index.hour.isin([16, 17])]
            return {
                "weekday": stats(evening[evening.index.dayofweek < 5]),
                "saturday": stats(evening[evening.index.dayofweek == 5]),
            }
        if name == "worst_5_errors":
            selected = t.loc[(t.actual - t.forecast).abs().nlargest(5).index]
            return stats(selected) | {"issue_times": [str(ts) for ts in selected.index]}
        peak = (t.index.dayofweek < 5) & t.index.hour.isin([15, 16, 17])
        change = t.actual - t.current
        masks = {
            "high_occupancy_220": t.actual >= 220,
            "zero_actual": t.actual == 0,
            "ex_ante_afternoon": peak,
            "rapid_increase": change.ge(30),
            "rapid_decrease": change.le(-30),
            # 기존 호출에서 사용하는 필드 이름도 지원합니다.
            "afternoon_surge": peak & change.between(30, 40),
        }
        return stats(t.loc[masks[name]])
