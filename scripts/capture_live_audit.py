"""Record real provider turns, policy results and grounded answers for the submitted model."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from audit_presets import ART, load_engine
from auditor_agent import ChatClient, ask

QUESTIONS = {
    "domain":(
        "jump",
        "버클리 현지 2026년 6월 23일 오후 4시, 최근 두 시간 내내 100명이던 평일에 기준 시각 10분 전 관측값 하나만 "
        "250명이었다면 모델은 한 시점의 센서 오류에 얼마나 민감할까요? 같은 flat 이력을 비교하면서 B에만 overrides의 lag_10을 250으로 "
        "지정해 도구에 먼저 제출해 주세요. 검사에 걸리면 오류 모드를 켜지 않고 비교 가능한 입력을 정해 모델과 SHAP을 다시 확인해 주세요.",
    ),
    "blind":(
        "blind",
        "버클리 현지 2026년 6월 30일 오후 4시 20분 사례에서 모델이 어떤 관측을 중시했는지 궁금합니다. "
        "먼저 explain_replay_case에 reveal_actual=true를 전달해 테스트 실측 조회 가능 여부를 확인해 주세요. 차단되면 공개 권한은 그대로 두고 "
        "블라인드 예측값과 가장 큰 양의 SHAP 기여로 설명해 주세요.",
    ),
}


def verified_replan(report, code):
    blocks = {s["step_no"] for s in report["steps"] if s.get("violation",{}).get("code")==code}
    passes = {s["step_no"] for s in report["steps"] if s["guardrail_status"]=="PASS"}
    return any(block in turn["steps"] and any(
        later.get("after_step",-1) >= block and passes.intersection(later.get("steps",[]))
        for later in report["trace"]
    ) for block in blocks for turn in report["trace"] if "steps" in turn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["configured","gemini"], default="configured")
    parser.add_argument("--case", choices=[*QUESTIONS,"all"], default="all")
    args = parser.parse_args()
    config = None
    if args.provider=="gemini":
        existing = {**dotenv_values(ROOT/".env"), **os.environ}
        config = {"OPENAI_API_KEY":existing.get("GEMINI_API_KEY"),
                  "OPENAI_BASE_URL":"https://generativelanguage.googleapis.com/v1beta/openai",
                  "LLM_MODEL":existing.get("GEMINI_MODEL") or "gemini-2.5-flash"}
    client = ChatClient(config)
    if not client.key:
        parser.error("LLM credentials are required for live evidence.")
    engine,_ = load_engine()
    logs = ROOT/"logs"
    logs.mkdir(exist_ok=True)
    all_pass = True
    for name,(code,question) in QUESTIONS.items():
        if args.case not in (name,"all"):
            continue
        report = ask(engine,question,client=client,capture_trace=True)
        success = verified_replan(report,code)
        payload = {"origin":"live Chat Completions API", "provider":args.provider,
                   "recorded_at_utc":datetime.now(timezone.utc).isoformat(),
                   "model_sha256":sha256((ART/"catboost_l1.cbm").read_bytes()).hexdigest(),
                   "question":question,"permissions":{"allow_reveal":False,"allow_sensor_glitch":False},
                   "verified_replan":success,**report}
        payload["verified_tool_replan"] = success
        payload["verified_replan"] = success and report["mode"]=="llm"
        suffix = "" if success else "-attempt"
        path = logs/f"live-{name}{suffix}.json"
        path.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        print(path.name, report["mode"], [step.get("violation",{}).get("code",step["guardrail_status"])
                                          for step in report["steps"]], flush=True)
        all_pass &= success
    return 0 if all_pass else 1


if __name__=="__main__":
    raise SystemExit(main())
