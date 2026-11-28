from pathlib import Path
import json

from fastapi.testclient import TestClient
import numpy as np
import pytest

from api import app
from audit_presets import PRESETS
from auditor_agent import ask, render_answer
from guardrails import GuardrailViolation


@pytest.fixture(scope="module")
def browser():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def engine(browser):
    return app.state.auditor


SUMMARY = json.loads((Path(__file__).resolve().parents[1]/"artifacts/metrics_summary.json").read_text())
DEMO = SUMMARY["demo"]["forecast"]
CASE = {"date":"2026-06-30","time":"16:20"}
FLAT = CASE | {"current_count":100}
PAIR = "compare_what_if"


def pair(engine, change, **permissions):
    args = {"scenario_a": FLAT, "scenario_b":FLAT|change,
            "allow_sensor_glitch":permissions.get("allow_sensor_glitch",False)}
    return engine.run(PAIR,args,**permissions)


def test_exact_tree_shap_and_blind(engine):
    result = engine.run("explain_replay_case",CASE)
    assert len(result["shap_values"])==27
    assert result["base_value"]+sum(result["shap_values"].values())==pytest.approx(result["raw_catboost"],abs=1e-4)
    assert "actual_count" not in result and "future_series" not in result and "model_error" not in result
    with pytest.raises(GuardrailViolation):
        engine.run("explain_replay_case",CASE|{"reveal_actual":True})
    assert engine.run("explain_replay_case",CASE|{"reveal_actual":True},allow_reveal=True)["actual_count"]==92
    assert result["catboost"]==DEMO


@pytest.mark.parametrize(("change","code"),[
    ({"current_count":-10},"count_range"),({"current_count":350},"count_range"),
    ({"time":"03:00"},"invalid_time"),({"overrides":{"lag_10":250}},"jump"),
    ({"overrides":{"delta_30":50}},"derived_feature"),({"weekday_5":1},"invalid_schema"),
])
def test_block_before_prediction(engine,change,code,monkeypatch):
    monkeypatch.setattr(engine,"explanation",lambda row:pytest.fail("blocked input reached model"))
    with pytest.raises(GuardrailViolation) as caught:
        pair(engine,change)
    assert caught.value.info["code"]==code


def test_warning_and_consent(engine):
    assert pair(engine,{"current_count":276})["warnings"]
    args={"scenario_a":FLAT,"scenario_b":FLAT|{"overrides":{"lag_10":250}},"allow_sensor_glitch":True}
    with pytest.raises(GuardrailViolation):
        engine.run(PAIR,args)
    assert "센서 오류 시뮬레이션" in engine.run(PAIR,args,allow_sensor_glitch=True)["warnings"]


def test_sweep_limit_and_slices(engine):
    with pytest.raises(GuardrailViolation):
        engine.run("run_stress_sweep",CASE|{"current_counts":list(range(16))})
    for name in ("high_occupancy_220","afternoon_surge","zero_actual","worst_5_errors","weekday_vs_saturday_evening"):
        section=engine.run("query_test_error_slice",{"slice_name":name},allow_reveal=name=="worst_5_errors")
        if name=="high_occupancy_220":assert section["n"]==section["underpredicted"]==33
        elif name=="afternoon_surge":assert section["n"]==492
        elif name=="weekday_vs_saturday_evening":assert section["saturday"]["n"]>0
        else:assert section["n"]>0

    with pytest.raises(GuardrailViolation,match="블라인드"):
        engine.run("query_test_error_slice",{"slice_name":"worst_5_errors"})
    afternoon=engine.run("query_test_error_slice",{"slice_name":"ex_ante_afternoon"})
    assert afternoon["n"]>492 and "representative" not in afternoon


def test_ml_metrics(engine):
    test=engine.test
    e=test.forecast-test.actual
    predicted=np.digitize(test.forecast,SUMMARY["cuts"])
    actual=np.digitize(test.actual,SUMMARY["cuts"])
    assert len(test)==39468
    assert (round(e.abs().mean(),4),round(np.sqrt((e**2).mean()),4))==tuple(round(SUMMARY["final"]["CatBoost L1"][key],4) for key in ("mae","rmse"))
    assert round((predicted==actual).mean()*100,2)==round(SUMMARY["accuracy"]*100,2)
    assert round((predicted[actual==2]==2).mean()*100,2)==round(SUMMARY["high_recall"]*100,2)


class Planner:
    key="mock"
    model="mock"
    def __init__(self, repeat=False):
        self.repeat=repeat

    def complete(self,messages,tools):
        n=sum(m["role"]=="tool" for m in messages)
        if n>1 and not self.repeat:
            assert json.loads(messages[-1]["content"])["verified_result"]["n"]==33
            return {"content":"사례 예측은 [[1.catboost]]명이며, 고혼잡 구간은 [[2.n]]건입니다."}
        name="query_test_error_slice" if n else "explain_replay_case"
        args={"slice_name":"high_occupancy_220"} if n else CASE
        return {"content":None,"tool_calls":[{"id":f"call{n}","type":"function",
                "function":{"name":name,"arguments":json.dumps(args)}}]}


def test_api_planner_and_offline(browser,monkeypatch):
    assert len(browser.get("/api/audit/presets").json())==4
    monkeypatch.setattr("auditor_agent.ChatClient",Planner)
    report=browser.post("/api/audit/ask",json={"question":"이 사례와 고혼잡 오차를 비교해 줘"}).json()
    assert len(report["steps"])==2 and report["mode"]=="llm" and f"{DEMO:.2f}명" in report["answer"]
    assert render_answer("예측은 777명",report["steps"]) is None
    assert render_answer("[[1.missing]]",report["steps"]) is None
    monkeypatch.setattr(Planner,"key",None)
    cached=browser.post("/api/audit/ask",json={"question":PRESETS[1][2]}).json()
    assert cached["mode"]=="offline" and not cached["llm_used"] and cached["steps"]
    assert not browser.post("/api/audit/ask",json={"question":"새 가설"}).json()["steps"]


def test_call_budget(engine):
    report=ask(engine,"검증",client=Planner(repeat=True))
    assert len(report["steps"])==5 and report["guardrail_events"][-1]["guardrail_status"]=="BLOCKED"


def test_openai_compatible_wire_protocol(browser, monkeypatch):
    import httpx
    monkeypatch.setenv("OPENAI_API_KEY","local-test-only")
    monkeypatch.setenv("OPENAI_BASE_URL","http://provider.invalid/v1")
    monkeypatch.setenv("LLM_MODEL","test-tool-model")
    calls=[]
    def mocked_post(url, *, headers, json, timeout):
        assert url=="http://provider.invalid/v1/chat/completions"
        assert headers["Authorization"]=="Bearer local-test-only" and json["model"]=="test-tool-model"
        assert {t["function"]["name"] for t in json["tools"]}=={
            "explain_replay_case","query_test_error_slice","run_stress_sweep","compare_what_if"}
        msg=Planner().complete(json["messages"],json["tools"])
        calls.append(msg)
        return httpx.Response(200,json={"choices":[{"message":msg}]},request=httpx.Request("POST",url))
    monkeypatch.setattr("auditor_agent.httpx.post",mocked_post)
    result=browser.post("/api/audit/ask",json={"question":"사례 다음 고혼잡 구간을 조사해 주세요."})
    assert result.status_code==200 and result.json()["mode"]=="llm"
    assert f"{DEMO:.2f}" in result.json()["answer"] and len(calls)==3
