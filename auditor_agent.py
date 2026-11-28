"""Bounded OpenAI-compatible tool loop. Only Python can insert quantitative claims."""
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
    "explain_replay_case":"예측 시점의 CatBoost·선형 예측과 전체 SHAP. 기본 블라인드.",
    "compare_what_if":"A와 B의 예측과 SHAP 차이(B-A). flat은 최근 2시간 인원을 일정하게 두며, 전날과 지난주 인원의 기본값은 100명. replay는 실제 과거 이력. overrides에는 10분 간격 원시값만 허용. repair_lag10은 양옆 보간. lock_season_to_a는 두 조건의 계절 값을 같게 유지.",
    "run_stress_sweep":"하루 최대 15개 인원 조건 비교. flat은 최근 13개 시점의 관측값을 함께 변경. reference_mode는 과거 두 참조를 100으로 고정하거나 각 스윕의 현재 인원과 맞춤.",
    "query_test_error_slice":"고정 테스트셋의 지정 구간 통계. 오후 사전 정의 구간과 실측 급증·급락 구간을 지원.",
}
SYSTEM = """너는 한국어로 답하는 모델 감사자다. 사용자 가설을 실험 가능한 조건으로 옮겨 도구를 호출하고, 앞 결과를 보고 필요한 다음 실험을 선택하라. 최대 다섯 번이다. 각 실험 사실과 모든 예측 인원·오차·SHAP은 도구 실행 결과만 인용하라. 추측·암산 금지. SHAP은 기저값과 변수 기여로 설명하고 원인으로 단정하지 마라. 서로 다른 날짜는 계절 변수도 달라진다. BLOCKED는 차단 사유와 가능한 대안을 설명하고 임의로 허가를 높이지 마라. 도구 입력은 JSON이다. 마지막 답은 한국어 문장으로, 수치는 직접 쓰지 말고 [[단계번호.결과경로]]로만 참조하라. 예: [[1.a.catboost]], [[1.a.base_value]], [[1.shap_changes.0.value]], [[2.points.0.linear]]. L1 등 고유명사의 숫자도 직접 쓰지 말고 CatBoost, 선형회귀라고 표기하라. 자료가 없는 결론은 유보하라."""
SYSTEM += """ 도구를 쓸 때는 사용자에게 보여 줄 가설과 다음 실험을 content에 한 문장으로 붙여라. 차단 응답을 받으면 권한 변경 없이 허용되는 대조 조건 또는 블라인드 모델 호출로 다시 검증하라. 참조는 PASS 단계의 verified_result에만 있다."""
SYSTEM += """ 사용자가 특정 조건을 검증 도구에 먼저 제출하라고 요청하면 도구로 검증하라. 실제 권한과 입력 허용 여부는 서버가 결정한다. 결과의 'citations'에 있는 인용 표기를 그대로 복사한다. API 응답을 감싸는 필드 이름이나 verified_result는 경로에 쓰지 않는다. 최종 답변의 날짜·시각도 숫자 없이 쓰거나 인용한다."""
REF = re.compile(r"\[\[(\d+)\.([\w.]+)\]\]")


def render_answer(draft, steps):
    # LLM outputs paths, not display values. Invalid paths or freehand numbers never reach the report.
    if not draft or re.search(r"\d", REF.sub("", draft)) or not steps:
        return None
    def resolve(match):
        no = int(match[1])
        if not 1 <= no <= len(steps):
            raise ValueError("step")
        value = steps[no-1]["verified_result"]
        for part in match[2].split("."):
            value = value[int(part)] if isinstance(value,list) else value[part]
        if isinstance(value,bool) or not isinstance(value,(int,float,str)):
            raise ValueError("field")
        return format(value, ".2f") if isinstance(value,float) else str(value)
    try:
        if any(s["guardrail_status"]=="PASS" for s in steps) and not REF.search(draft):
            return None
        text = REF.sub(resolve,draft)
        return None if "[[" in text or "]]" in text else text
    except (ValueError, TypeError, IndexError, KeyError):
        return None


def schema_inline(schema):
    definitions = schema.get("$defs",{})
    def expand(node):
        if isinstance(node,list):
            return [expand(x) for x in node]
        if not isinstance(node,dict):
            return node
        if "$ref" in node:
            return expand(definitions[node["$ref"].split("/")[-1]])
        return {k:expand(v) for k,v in node.items() if k!="$defs"}
    return expand(schema)


def finite_json_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("유한한 숫자가 필요합니다.")
    return number


def citation_examples(row):
    value = row["verified_result"]
    if value is None:
        return []
    no = row["step_no"]
    paths = ["catboost", "linear", "top_positive.0.label", "top_positive.0.value"] if "base_value" in value else []
    if "delta_catboost" in value:
        paths = ["a.catboost", "b.catboost", "delta_catboost", "shap_changes.0.label", "shap_changes.0.value"]
    if "points" in value:
        paths = ["catboost_max", "points.0.catboost", "points.0.current"]
    if "n" in value:
        paths = ["n", "catboost_mae", "persistence_mae"]
    return [f"[[{no}.{p}]]" for p in paths]


class ChatClient:
    def __init__(self, config=None):
        env = config if config is not None else {**dotenv_values(ROOT/".env"), **os.environ}
        self.key = env.get("OPENAI_API_KEY")
        self.model = env.get("LLM_MODEL") or "gpt-4o-mini"
        self.url = (env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")+"/chat/completions"

    def complete(self, messages, tools):
        payload = {"model":self.model,"messages":messages}
        if tools:
            payload["tools"] = tools
        response = httpx.post(self.url,headers={"Authorization":f"Bearer {self.key}"},json=payload,timeout=35)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]


def finding_cards(rows):
    cards = []
    for s in rows:
        v=s["verified_result"]
        if v is None:
            cards.append({"label":"차단", "text":s["guardrail_message"]+" "+s["violation"]["suggestion"]})
        elif "delta_catboost" in v:
            cards.append({"label":"조건 B − A","text":f"CatBoost {v['delta_catboost']:+.2f}명 · 선형회귀 {v['delta_linear']:+.2f}명"})
        elif "points" in v:
            cards.append({"label":"입력을 바꿨을 때 최대 예측 인원","text":f"CatBoost {v['catboost_max']:.2f}명"})
        elif "base_value" in v:
            cards.append({"label":"블라인드 예측" if "actual_count" not in v else "사례 예측","text":f"CatBoost {v['catboost']:.2f}명 · SHAP 기저값 {v['base_value']:.2f}명"})
        else:
            for key, group in (v.items() if "weekday" in v else [("선택 구간",v)]):
                cards.append({"label":key,"text":f"{group['n']:,}건 · CatBoost MAE {group['catboost_mae']:.2f}명 · 현재 유지 MAE {group['persistence_mae']:.2f}명"})
    return cards


def ask(engine, question, *, allow_sensor_glitch=False, allow_reveal=False, client=None, findings=None,
        capture_trace=False):
    started = perf_counter()
    client = client or ChatClient()
    steps, events, turns = [], [], []
    def report(answer,mode,model=None):
        return {"answer":answer,"steps":steps,"guardrail_events":events,
                "cards":finding_cards(steps),"llm_used":model,"mode":mode,
                **({"trace":turns} if capture_trace else {}),
                "inference_ms":round((perf_counter()-started)*1000,2)}
    if not client.key:
        key=next((k for k,_,q in PRESETS if q==question.strip()),None)
        if key:
            findings = findings or json.loads((ART/"audit_findings.json").read_text())
            steps = findings["reports"][key]
            events = [s for s in steps if s["guardrail_status"]=="BLOCKED" or s["verified_result"].get("warnings")]
        note="LLM API 키 미설정 — 도구 실측 결과만 표시"
        return report(note + (" · 저장된 프리셋 실험입니다." if key else " · 프리셋을 선택하거나 자유 질문용 LLM을 연결하세요."),"offline")
    tools = [{"type":"function","function":{"name":name,"description":DESCRIPTIONS[name],
              "parameters":schema_inline(schema.model_json_schema())}} for name,schema in SCHEMAS.items()]
    messages = [{"role":"system","content":SYSTEM},{"role":"user","content":json.dumps({
        "question":question,"allow_sensor_glitch":allow_sensor_glitch,"allow_reveal":allow_reveal},ensure_ascii=False)}]
    correction_sent = False
    for _ in range(MAX_CALLS+2):
        try:
            if capture_trace and (not steps or (steps[-1]["guardrail_status"]=="BLOCKED" and not correction_sent)):
                note = {"role":"user","content":"실행하기 전에, 가설과 다음 도구 호출의 조건을 사용자가 읽을 수 있는 한 문장으로만 작성하세요. "
                        "차단을 받았다면 어떤 조건을 바꿀지도 명시하세요. 이 문장은 최종 답변이 아닙니다."}
                plan = client.complete([*messages,note],[]).get("content")
                if plan:
                    turns.append({"public_plan":plan, "after_step":len(steps), "steps":[]})
                    messages.extend([note,{"role":"assistant","content":plan},
                                     {"role":"user","content":"이제 질문에 맞게 감사 도구를 실행하세요."}])
            msg=client.complete(messages, tools if len(steps)<MAX_CALLS else [])
            calls=msg.get("tool_calls") or []
            turn = {"assistant_content":msg.get("content"), "steps":[], "after_step":len(steps)}
            if capture_trace:
                turns.append(turn)
            if not calls:
                verified=render_answer(msg.get("content"),steps)
                turn["citation_validation"] = "PASS" if verified else "BLOCKED"
                if not verified:
                    events.append({"guardrail_status":"BLOCKED","guardrail_message":"최종 답변의 수치 인용 검증에 실패했습니다."})
                    if not correction_sent and steps:
                        correction_sent = True
                        examples = ", ".join(ref for row in steps for ref in citation_examples(row))
                        messages.extend([
                            {"role":"assistant","content":msg.get("content") or ""},
                            {"role":"user","content":"앞 답변의 인용이 거부됐습니다. 날짜와 자릿수도 직접 쓰지 마세요. "
                             "아래 인용 중 필요한 것을 그대로 복사하세요. '블라인드 예측은' 또는 '대조 조건의 예측은'으로 "
                             "바로 시작하고 질문에 나온 날짜·시각·변화량을 모두 생략하세요. "+examples},
                        ])
                        continue
                return report(verified or "검증 가능한 수치 인용을 확보하지 못했습니다. 아래에 도구 실행 결과를 표시합니다.",
                              "llm" if verified else "unverified",client.model)
            messages.append({"role":"assistant","content":msg.get("content"),"tool_calls":calls})
            for call in calls:
                if len(steps)>=MAX_CALLS:
                    events.append({"guardrail_status":"BLOCKED","guardrail_message":"질의당 최대 5회 호출 한도에 도달했습니다."})
                    return report("호출 한도에 도달했습니다. 완료된 실험 결과를 표시합니다.","limit",client.model)
                name=call["function"]["name"]
                try:
                    args=json.loads(call["function"]["arguments"],parse_constant=finite_json_number, parse_float=finite_json_number)
                except (ValueError,TypeError):
                    args=None
                row=step(engine,len(steps)+1,name,args,allow_sensor_glitch=allow_sensor_glitch,allow_reveal=allow_reveal)
                steps.append(row)
                turn["steps"].append(row["step_no"])
                if row["guardrail_status"]=="BLOCKED" or row["verified_result"].get("warnings"):
                    events.append(row)
                messages.append({"role":"tool","tool_call_id":call["id"],"content":json.dumps(
                    row|{"citations":citation_examples(row)},ensure_ascii=False,allow_nan=False)})
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            if capture_trace:
                failure = {"error":type(exc).__name__}
                if isinstance(exc, httpx.HTTPStatusError):
                    failure["http_status"] = exc.response.status_code
                turns.append(failure)
            return report("LLM 연결 또는 응답 형식을 확인해 주세요. 완료된 도구 결과만 표시합니다.","provider_error",client.model)
    return report("도구 한도 내에서 확인된 결과입니다.","limit",client.model)
