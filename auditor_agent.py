"""LLM이 실험을 계획하고 파이썬 도구가 계산한 수치를 인용합니다."""

import json
import os
import math
import re
from time import perf_counter

import httpx
from dotenv import dotenv_values

from audit_presets import ART, PRESETS, ROOT, step
from guardrails import MAX_CALLS, SCHEMAS

DESCRIPTIONS = {
    "explain_replay_case": "과거 테스트 기간(2025-07-01~2026-11-18) 특정 시점(date: YYYY-MM-DD, time: HH:MM 08:00~20:50 10분 단위)의 CatBoost·선형 예측과 전체 SHAP. 기본 블라인드.",
    "compare_what_if": "두 조건 A와 B의 예측과 SHAP 차이(B-A). date는 YYYY-MM-DD, time은 HH:MM(08:00~20:50 10분 단위). flat은 최근 2시간 인원을 일정하게 두며 반드시 current_count가 필요(전날·지난주 기본값 100명). replay는 테스트 기간 실제 이력. overrides에는 lag_0~lag_120 원시값만 허용. repair_lag10은 양옆 보간. lock_season_to_a는 계절 고정.",
    "run_stress_sweep": "하루(date: YYYY-MM-DD, time: HH:MM 08:00~20:50) 최대 15개 인원 조건(current_counts) 비교. flat은 최근 13개 시점 동시 변경. reference_mode는 fixed_100 또는 match_current.",
    "query_test_error_slice": "고정 테스트셋 구간 통계 조회: high_occupancy_220(220명 이상 고혼잡), zero_actual(실측 0명), ex_ante_afternoon(평일 오후), afternoon_surge(평일 오후 급증), rapid_increase(급증), rapid_decrease(급감), weekday_vs_saturday_evening(평일vs토요일 저녁), worst_5_errors(최악 오차, 공개 권한 필요).",
}
SYSTEM = """너는 한국어로 답하는 모델 감사자다. 사용자 가설을 실험 가능한 조건으로 옮겨 도구를 호출하고, 앞 결과를 보고 필요한 다음 실험을 선택하라. 최대 다섯 번이다.
- date는 반드시 YYYY-MM-DD, time은 반드시 HH:MM(08:00~20:50, 10분 단위, 예: 17:00)으로 지정하라. 사용자가 날짜를 지정하지 않은 일반 평일/주말 질문은 가까운 기준 날짜(예: 화요일 2026-06-30, 월요일 2026-06-29, 금요일 2026-07-03, 토요일 2026-07-04, 일요일 2026-07-05)를 사용하라.
- 사용자가 운영 외 시간(예: 새벽 2시), 음수 인원, 300명 초과, 급변 등 허용 범위를 벗어난 조건을 요청하더라도 스스로 먼저 거절하지 말고, 반드시 해당 조건으로 도구(run_stress_sweep 또는 compare_what_if)를 먼저 호출해 서버 안전장치의 BLOCKED 판정을 받아라. 특히 인접 10분 급변(jump) 차단을 받았고 센서 오류 모드가 꺼져 있다면, 허용 한도 이내 값(현재 인원과 100명 차이 이내, 예: 현재 100명이면 200명, 현재 80명이면 180명)으로 조건을 수정해 compare_what_if를 즉시 한 번 더 재호출하여 재계획 결과를 함께 보여라.
- 날씨(비·눈·기온), 학사 일정(시험기간·방학), 기구 고장, 2시간 이상 뒤 예측 등 현재 모델의 입력 변수와 네 가지 도구로 검증할 수 없는 범위 밖 질문이면 억지로 무관한 도구를 호출하지 말고, 숫자를 쓰지 않은 간결한 한국어 문장으로 현재 모델의 입력 변수에 포함되지 않은 외부 요인(향후 개선 과제)임을 안내하라.
- 모든 예측 인원·오차·SHAP 수치는 반드시 도구 실행 결과만 사용하라. 추측·암산 금지.
- SHAP은 기저값과 변수 기여로 설명하고 인과관계로 단정하지 마라.
- 최종 답변은 간결한 한국어 문장으로 작성하되, 계산된 숫자 자리에는 숫자를 직접 적지 말고 citations 표기([[단계번호.결과경로]])로 대체하라(예: "예측 인원은 [[1.catboost]]명입니다"). 숫자와 표기를 중복으로 쓰지 말고, verified_result를 경로에 붙이지 마라. 자료가 없는 결론은 유보하라."""
REF = re.compile(r"\[\[(\d+)\.([\w.]+)\]\]")
NUM_TOKEN = re.compile(r"\d+(?:\.\d+)?")
ALLOWED_UNIT_NUMS = re.compile(
    r"(?:(?<![\d.])(?:1|2|3|4|10|20|27|30|60|90|100|120|300)(?=\s*(?:시간|분|위|단계|회|개|명))|L[12]\b)"
)


def _collect_verified_numbers(obj, out):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)) and math.isfinite(obj):
        for val in (obj, abs(obj)):
            out.add(str(int(val)) if float(val).is_integer() else f"{val:.2f}")
            out.add(f"{val:.1f}")
            out.add(f"{val:.2f}")
            out.add(f"{val:.0f}")
    elif isinstance(obj, str):
        for tok in NUM_TOKEN.findall(obj):
            out.add(tok)
            out.add(tok.lstrip("0") or "0")
    elif isinstance(obj, list):
        for item in obj:
            _collect_verified_numbers(item, out)
    elif isinstance(obj, dict):
        for item in obj.values():
            _collect_verified_numbers(item, out)


def render_answer(draft, steps, question=None):
    # 인용 위치를 검증하고, 도구 결과·입력에 없는 미검증 숫자가 섞이면 거부합니다.
    if not draft or not steps:
        return None

    allowed_nums = set()
    for s in steps:
        _collect_verified_numbers(s.get("verified_result"), allowed_nums)
        _collect_verified_numbers(s.get("arguments"), allowed_nums)
        _collect_verified_numbers(s.get("guardrail_message"), allowed_nums)
        _collect_verified_numbers(s.get("violation"), allowed_nums)
    if question:
        _collect_verified_numbers(question, allowed_nums)

    stripped = ALLOWED_UNIT_NUMS.sub("", REF.sub("", draft))
    for tok in NUM_TOKEN.findall(stripped):
        norm = tok.lstrip("0") or "0"
        if tok not in allowed_nums and norm not in allowed_nums:
            return None

    def resolve(match):
        no = int(match[1])
        if not 1 <= no <= len(steps):
            raise ValueError("step")
        value = steps[no - 1]["verified_result"]
        path = match[2]
        if path.startswith("verified_result."):
            path = path[len("verified_result."):]
        for part in path.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError("field")
        return format(value, ".2f") if isinstance(value, float) else str(value)

    try:
        if any(s["guardrail_status"] == "PASS" for s in steps) and not REF.search(draft):
            return None
        text = REF.sub(resolve, draft)
        return None if "[[" in text or "]]" in text else text
    except (ValueError, TypeError, IndexError, KeyError):
        return None


def schema_inline(schema):
    definitions = schema.get("$defs", {})

    def expand(node):
        if isinstance(node, list):
            return [expand(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return expand(definitions[node["$ref"].split("/")[-1]])
        return {k: expand(v) for k, v in node.items() if k != "$defs"}

    return expand(schema)


def finite_json_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("유한한 숫자가 필요합니다.")
    return number


GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
)


def citation_examples(row):
    value = row["verified_result"]
    if value is None:
        return []
    no = row["step_no"]
    paths = (
        [
            "catboost",
            "linear",
            "base_value",
            "top_positive.0.label",
            "top_positive.0.value",
            "top_negative.0.label",
            "top_negative.0.value",
        ]
        if "base_value" in value
        else []
    )
    if "delta_catboost" in value:
        paths = [
            "a.catboost",
            "b.catboost",
            "delta_catboost",
            "a.linear",
            "b.linear",
            "delta_linear",
            "shap_changes.0.label",
            "shap_changes.0.value",
        ]
    if "points" in value:
        last = len(value["points"]) - 1
        paths = [
            "catboost_max",
            "points.0.current",
            "points.0.catboost",
            f"points.{last}.current",
            f"points.{last}.catboost",
            f"points.{last}.linear",
        ]
    if "n" in value:
        paths = ["n", "catboost_mae", "persistence_mae", "underpredicted", "max_prediction"]
    if "weekday" in value and "saturday" in value:
        paths = [
            "weekday.n",
            "weekday.catboost_mae",
            "weekday.persistence_mae",
            "saturday.n",
            "saturday.catboost_mae",
            "saturday.persistence_mae",
        ]
    return [f"[[{no}.{p}]]" for p in paths]


class ChatClient:
    def __init__(self, config=None):
        env = config if config is not None else {**dotenv_values(ROOT / ".env"), **os.environ}
        self.key = env.get("OPENAI_API_KEY")
        self.model = env.get("LLM_MODEL") or "gpt-4o-mini"
        self.url = (env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip(
            "/"
        ) + "/chat/completions"

    def complete(self, messages, tools):
        candidates = [self.model]
        if "generativelanguage.googleapis.com" in self.url:
            candidates.extend(m for m in GEMINI_FALLBACK_MODELS if m not in candidates)
        last_exc = None
        for model_name in candidates:
            payload = {"model": model_name, "messages": messages}
            if tools:
                payload["tools"] = tools
            try:
                response = httpx.post(
                    self.url,
                    headers={"Authorization": f"Bearer {self.key}"},
                    json=payload,
                    timeout=25,
                )
            except httpx.TimeoutException as exc:
                last_exc = exc
                if model_name != candidates[-1]:
                    continue
                raise
            if response.status_code in (404, 429, 503) and model_name != candidates[-1]:
                last_exc = httpx.HTTPStatusError(
                    f"HTTP {response.status_code}", request=response.request, response=response
                )
                continue
            response.raise_for_status()
            self.model = model_name
            return response.json()["choices"][0]["message"]
        raise last_exc


def summarize_steps(steps):
    """도구 실행 결과를 바탕으로 검증된 수치만 요약합니다."""
    parts = []
    for s in steps:
        v = s.get("verified_result")
        if v is None:
            suggestion = s.get("violation", {}).get("suggestion", "")
            parts.append(f"안전장치 차단: {s['guardrail_message']} {suggestion}".strip())
        elif "delta_catboost" in v:
            top = v["shap_changes"][0] if v.get("shap_changes") else None
            extra = f" 가장 큰 SHAP 변화는 {top['label']}({top['value']:+.2f}명)입니다." if top else ""
            parts.append(
                f"조건 A는 CatBoost {v['a']['catboost']:.2f}명, 조건 B는 {v['b']['catboost']:.2f}명으로 "
                f"차이는 {v['delta_catboost']:+.2f}명(선형회귀 {v['delta_linear']:+.2f}명)입니다.{extra}"
            )
        elif "points" in v:
            first, last = v["points"][0], v["points"][-1]
            parts.append(
                f"입력 {first['current']:.0f}명~{last['current']:.0f}명 구간에서 CatBoost 예측은 "
                f"{first['catboost']:.2f}명~{last['catboost']:.2f}명(최대 {v['catboost_max']:.2f}명)입니다."
            )
        elif "base_value" in v:
            top = v["top_positive"][0] if v.get("top_positive") else None
            extra = f" 가장 큰 양의 SHAP 기여는 {top['label']}({top['value']:+.2f}명)입니다." if top else ""
            parts.append(
                f"CatBoost 예측은 {v['catboost']:.2f}명(선형회귀 {v['linear']:.2f}명, 기저값 {v['base_value']:.2f}명)입니다.{extra}"
            )
        elif "weekday" in v and "saturday" in v:
            w, sat = v["weekday"], v["saturday"]
            parts.append(
                f"평일 저녁({w['n']:,}건) CatBoost MAE는 {w['catboost_mae']:.2f}명(현재 유지 {w['persistence_mae']:.2f}명), "
                f"토요일 저녁({sat['n']:,}건)은 {sat['catboost_mae']:.2f}명(현재 유지 {sat['persistence_mae']:.2f}명)입니다."
            )
        elif "n" in v:
            parts.append(
                f"해당 구간 {v['n']:,}건에서 CatBoost MAE는 {v['catboost_mae']:.2f}명(현재 유지 {v['persistence_mae']:.2f}명), "
                f"과소 예측은 {v['underpredicted']:,}건입니다."
            )
    return " ".join(parts)


def finding_cards(rows):
    cards = []
    for s in rows:
        v = s["verified_result"]
        if v is None:
            cards.append(
                {
                    "label": "차단",
                    "text": s["guardrail_message"] + " " + s["violation"]["suggestion"],
                }
            )
        elif "delta_catboost" in v:
            cards.append(
                {
                    "label": "조건 B − A",
                    "text": f"CatBoost {v['delta_catboost']:+.2f}명 · 선형회귀 {v['delta_linear']:+.2f}명",
                }
            )
        elif "points" in v:
            cards.append(
                {
                    "label": "입력을 바꿨을 때 최대 예측 인원",
                    "text": f"CatBoost {v['catboost_max']:.2f}명",
                }
            )
        elif "base_value" in v:
            cards.append(
                {
                    "label": "블라인드 예측" if "actual_count" not in v else "사례 예측",
                    "text": f"CatBoost {v['catboost']:.2f}명 · SHAP 기저값 {v['base_value']:.2f}명",
                }
            )
        else:
            for key, group in v.items() if "weekday" in v else [("선택 구간", v)]:
                cards.append(
                    {
                        "label": key,
                        "text": f"{group['n']:,}건 · CatBoost MAE {group['catboost_mae']:.2f}명 · 현재 유지 MAE {group['persistence_mae']:.2f}명",
                    }
                )
    return cards


def ask(
    engine,
    question,
    *,
    allow_sensor_glitch=False,
    allow_reveal=False,
    client=None,
    findings=None,
    capture_trace=False,
):
    started = perf_counter()
    client = client or ChatClient()
    steps, events, turns = [], [], []

    def report(answer, mode, model=None):
        return {
            "answer": answer,
            "steps": steps,
            "guardrail_events": events,
            "cards": finding_cards(steps),
            "llm_used": model,
            "mode": mode,
            **({"trace": turns} if capture_trace else {}),
            "inference_ms": round((perf_counter() - started) * 1000, 2),
        }

    if not client.key:
        key = next((k for k, _, q in PRESETS if q == question.strip()), None)
        if key:
            findings = findings or json.loads((ART / "audit_findings.json").read_text())
            steps = findings["reports"][key]
            events = [
                s
                for s in steps
                if s["guardrail_status"] == "BLOCKED" or s["verified_result"].get("warnings")
            ]
        note = "LLM API 키 미설정 — 도구 실측 결과만 표시"
        return report(
            note
            + (
                " · 저장된 프리셋 실험입니다."
                if key
                else " · 프리셋을 선택하거나 자유 질문용 LLM을 연결하세요."
            ),
            "offline",
        )
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": DESCRIPTIONS[name],
                "parameters": schema_inline(schema.model_json_schema()),
            },
        }
        for name, schema in SCHEMAS.items()
    ]
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": question,
                    "allow_sensor_glitch": allow_sensor_glitch,
                    "allow_reveal": allow_reveal,
                },
                ensure_ascii=False,
            ),
        },
    ]
    correction_sent = False
    for _ in range(MAX_CALLS + 2):
        try:
            if capture_trace and (
                not steps or (steps[-1]["guardrail_status"] == "BLOCKED" and not correction_sent)
            ):
                note = {
                    "role": "user",
                    "content": "실행하기 전에, 가설과 다음 도구 호출의 조건을 사용자가 읽을 수 있는 한 문장으로만 작성하세요. "
                    "차단을 받았다면 어떤 조건을 바꿀지도 명시하세요. 이 문장은 최종 답변이 아닙니다.",
                }
                plan = client.complete([*messages, note], []).get("content")
                if plan:
                    turns.append({"public_plan": plan, "after_step": len(steps), "steps": []})
                    messages.extend(
                        [
                            note,
                            {"role": "assistant", "content": plan},
                            {
                                "role": "user",
                                "content": "이제 질문에 맞게 감사 도구를 실행하세요.",
                            },
                        ]
                    )
            msg = client.complete(messages, tools if len(steps) < MAX_CALLS else [])
            calls = msg.get("tool_calls") or []
            turn = {"assistant_content": msg.get("content"), "steps": [], "after_step": len(steps)}
            if capture_trace:
                turns.append(turn)
            if not calls:
                content_text = (msg.get("content") or "").strip()
                if not steps and content_text:
                    allowed_q = set()
                    if question:
                        _collect_verified_numbers(question, allowed_q)
                    stripped_scope = ALLOWED_UNIT_NUMS.sub("", content_text)
                    unverified_nums = [
                        t for t in NUM_TOKEN.findall(stripped_scope)
                        if t not in allowed_q and (t.lstrip("0") or "0") not in allowed_q
                    ]
                    if not unverified_nums and "[[" not in content_text:
                        return report(content_text, "scope_notice", client.model)
                verified = render_answer(msg.get("content"), steps, question=question)
                turn["citation_validation"] = "PASS" if verified else "BLOCKED"
                if not verified:
                    events.append(
                        {
                            "guardrail_status": "BLOCKED",
                            "guardrail_message": "최종 답변의 수치 인용 검증에 실패했습니다.",
                        }
                    )
                    if not correction_sent and steps:
                        correction_sent = True
                        examples = ", ".join(
                            ref for row in steps for ref in citation_examples(row)
                        )
                        messages.extend(
                            [
                                {"role": "assistant", "content": msg.get("content") or ""},
                                {
                                    "role": "user",
                                    "content": "앞 답변의 인용이 거부됐습니다. 계산된 숫자는 직접 쓰지 말고 "
                                    "아래 인용 표기를 그대로 복사해 간결하게 답하세요. "
                                    + examples,
                                },
                            ]
                        )
                        continue
                fallback = summarize_steps(steps) if steps else None
                return report(
                    verified
                    or fallback
                    or "검증 가능한 수치 인용을 확보하지 못했습니다. 아래에 도구 실행 결과를 표시합니다.",
                    "llm" if verified else "unverified",
                    client.model,
                )
            assistant_msg = {
                "role": "assistant",
                "content": msg.get("content"),
                "tool_calls": calls,
            }
            if "extra_content" in msg:
                assistant_msg["extra_content"] = msg["extra_content"]
            messages.append(assistant_msg)
            for call in calls:
                if len(steps) >= MAX_CALLS:
                    events.append(
                        {
                            "guardrail_status": "BLOCKED",
                            "guardrail_message": "질의당 최대 5회 호출 한도에 도달했습니다.",
                        }
                    )
                    return report(
                        "호출 한도에 도달했습니다. 완료된 실험 결과를 표시합니다.",
                        "limit",
                        client.model,
                    )
                name = call["function"]["name"]
                try:
                    args = json.loads(
                        call["function"]["arguments"],
                        parse_constant=finite_json_number,
                        parse_float=finite_json_number,
                    )
                except (ValueError, TypeError):
                    args = None
                row = step(
                    engine,
                    len(steps) + 1,
                    name,
                    args,
                    allow_sensor_glitch=allow_sensor_glitch,
                    allow_reveal=allow_reveal,
                )
                steps.append(row)
                turn["steps"].append(row["step_no"])
                if row["guardrail_status"] == "BLOCKED" or row["verified_result"].get("warnings"):
                    events.append(row)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(
                            row | {"citations": citation_examples(row)},
                            ensure_ascii=False,
                            allow_nan=False,
                        ),
                    }
                )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            if capture_trace:
                failure = {"error": type(exc).__name__}
                if isinstance(exc, httpx.HTTPStatusError):
                    failure["http_status"] = exc.response.status_code
                turns.append(failure)
            if not steps:
                key = next((k for k, _, q in PRESETS if q == question.strip()), None)
                if key:
                    findings = findings or json.loads((ART / "audit_findings.json").read_text())
                    steps = findings["reports"][key]
                    events = [
                        s
                        for s in steps
                        if s["guardrail_status"] == "BLOCKED"
                        or (s.get("verified_result") or {}).get("warnings")
                    ]
                    return report(
                        summarize_steps(steps) + " (API 한도로 저장된 검증 결과를 표시합니다.)",
                        "offline",
                    )
            return report(
                summarize_steps(steps)
                if steps
                else "LLM 연결 또는 API 한도를 확인해 주세요. 잠시 후 다시 시도하거나 프리셋을 이용해 주세요.",
                "provider_error",
                client.model,
            )
    return report("도구 한도 내에서 확인된 결과입니다.", "limit", client.model)
