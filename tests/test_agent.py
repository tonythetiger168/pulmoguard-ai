"""PulmoGuard 智能體：分析流程、追問工具、LLM 守門與回退（全部 CPU、無網路、假 LLM）。"""
import json

import numpy as np
import pandas as pd
import pytest

from src.agents import Case, PulmoGuardAgent, qa
from src.agents.imaging import detections_with_size, fill_missing_diameters, tracks_from_rows

EX = "examples/lungrads"


@pytest.fixture
def case(tmp_path):
    return PulmoGuardAgent().analyze_outputs(
        tmp_path / "demo", detections=f"{EX}/detections.json", malignancy=f"{EX}/candidate_scores.csv",
        seg=f"{EX}/segmentation_mock.json", series="demo-0001")


class FakeLLM:
    """依序回傳預先寫好的 assistant 訊息；tools_ok=False 時模擬不支援 tool calling 的後端。"""
    name = "llm:fake"

    def __init__(self, replies, tools_ok=True):
        self.replies = list(replies)
        self.tools_ok = tools_ok
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": messages, "tools": tools})
        if tools and not self.tools_ok:
            raise RuntimeError("400 tools not supported")
        r = self.replies.pop(0)
        return r if isinstance(r, dict) else {"role": "assistant", "content": r}


def tool_call(name, args=None):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args or {})}}]}


def test_analyze_outputs_writes_traceable_case(case, tmp_path):
    d = tmp_path / "demo"
    assert case.report["exam_category"] == "4B"
    for f in ("report.json", "report.zh.md", "report.en.md", "agent_log.jsonl"):
        assert (d / f).exists()
    steps = [e["step"] for e in case.log]
    assert steps == ["load_outputs", "lungrads_report", "patient_explanation"]
    assert all(s["sources"] for s in case.report["findings"])
    again = Case.load(d)
    assert again.report["exam_category"] == "4B" and len(again.log) == 3


def test_fact_tools(case):
    rep = case.report
    s = qa.get_exam_summary(rep)
    assert s["nodule_count"] == 3 and s["exam_category"] == "4B"
    n = qa.get_nodule(rep, 1)
    assert n["facts"]["diameter_mm"] == 8.9 and n["facts"]["diameter_source"] == "segmentation"
    assert "error" in qa.get_nodule(rep, 99)
    assert qa.explain_lungrads("4a")["category"] == "4A"
    assert "error" in qa.explain_lungrads("9")
    assert qa.call_tool(rep, "nope", {}, "zh")["error"]


def test_rule_answers_without_llm(case):
    agent = PulmoGuardAgent()
    r = agent.ask(case, "第 1 顆結節多大？")
    assert r["backend"] == "rules" and "8.9 mm" in r["answer"]
    assert "4B" in agent.ask(case, "下次什麼時候要回診？")["answer"]
    assert qa.SAFETY["zh"] in agent.ask(case, "我是不是得了肺癌？")["answer"]
    assert agent.ask(case, "我最近有咳血")["answer"].startswith(qa.RED_FLAG["zh"])
    en = agent.ask(case, "Why is it 4B?")["answer"]
    assert "Nodule 2" in en and "Lung-RADS 4B" in en
    assert len(Case.load(case.case_dir).chat) == 5


def test_llm_with_tools_passes_guard(case):
    llm = FakeLLM([tool_call("get_nodule", {"nodule_id": 1}),
                   "結節 1 平均直徑約 8.9 mm，屬於 Lung-RADS 4A；整體檢查是 Lung-RADS 4B，請和醫師討論。"])
    r = PulmoGuardAgent(llm).ask(case, "第 1 顆結節多大？")
    assert r["guard"] == "passed" and r["backend"] == "llm:fake"
    assert r["tool_calls"] == [{"name": "get_nodule", "args": {"nodule_id": 1}}]
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "8.9" in tool_msg["content"]


@pytest.mark.parametrize("bad,why", [
    ("結節 1 大約 12.5 mm。", "numbers not in the case facts"),
    ("這看起來是 Lung-RADS 1，不用擔心。", "categories not in this case"),
    ("您已經確診肺癌。", "banned phrase"),
])
def test_llm_hallucination_falls_back_to_rules(case, bad, why):
    r = PulmoGuardAgent(FakeLLM([bad])).ask(case, "第 1 顆結節多大？")
    assert r["backend"].startswith("rules") and why in r["guard"] and r["rejected_llm_text"] == bad
    assert "8.9 mm" in r["answer"]


def test_asked_category_is_allowed(case):
    llm = FakeLLM([tool_call("explain_lungrads", {"category": "3"}),
                   "Lung-RADS 3 代表大多可能是良性，通常 6 個月後追蹤。"])
    assert PulmoGuardAgent(llm).ask(case, "Lung-RADS 3 是什麼意思？")["guard"] == "passed"


def test_backend_without_tool_calling_uses_facts_in_prompt(case):
    llm = FakeLLM(["整體是 Lung-RADS 4B，建議進一步檢查，請和醫師討論。"] * 2, tools_ok=False)
    agent = PulmoGuardAgent(llm)
    r = agent.ask(case, "結果怎麼樣？")
    assert r["guard"] == "passed" and agent.tool_mode == "context"
    assert "FACTS" in llm.calls[-1]["messages"][0]["content"]
    agent.ask(case, "還有嗎？")   # 第二次直接用 context 模式，不再嘗試 tools
    assert llm.calls[-1]["tools"] is None and len(llm.calls) == 3


def test_llm_down_falls_back(case):
    class Down:
        name = "llm:down"

        def chat(self, messages, tools=None):
            raise ConnectionError("refused")

    r = PulmoGuardAgent(Down()).ask(case, "下次什麼時候要回診？")
    assert r["backend"] == "rules (fallback)" and "4B" in r["answer"]


def test_red_flag_prepended_to_llm_answer(case):
    r = PulmoGuardAgent(FakeLLM(["整體是 Lung-RADS 4B，請和醫師討論。"])).ask(case, "我有咳血怎麼辦")
    assert r["answer"].startswith(qa.RED_FLAG["zh"])


def test_followup_case_from_tracks(tmp_path):
    case = PulmoGuardAgent().analyze_outputs(tmp_path / "fu", tracks=f"{EX}/tracks_demo.csv", series="demo-T1")
    assert not case.report["baseline"]
    ans = PulmoGuardAgent().ask(case, "跟上次比有變大嗎？")["answer"]
    assert "365 天前" in ans and "新出現" in ans


# ---------------- 影像工具的純 CPU 部分 ----------------

def test_detections_with_size_and_fill():
    items = json.loads(open(f"{EX}/detections.json").read())["validation"]
    d = detections_with_size(items)
    assert len(d) == 5 and d.box_mean_mm.iloc[0] == pytest.approx(9.2)
    rows = [{"det_x": -62.4, "det_y": 41.0, "det_z": -120.5, "seg_voxels": 0, "mean_d": 0.0, "long_d": 0.0,
             "short_d": 0.0, "volume": 0.0},
            {"det_x": 88.2, "det_y": -10.3, "det_z": -75.0, "seg_voxels": 40, "mean_d": 4.1, "long_d": 4.5,
             "short_d": 3.7, "volume": 40.0}]
    out = fill_missing_diameters(rows, d[d.seriesuid == "demo-0001"])
    assert out[0]["size_source"] == "detector_box" and out[0]["mean_d"] == pytest.approx(9.2)
    assert np.isnan(out[0]["volume"])
    assert out[1]["size_source"] == "segmentation" and out[1]["mean_d"] == 4.1


def _rows():
    base = {"PatientID": "case", "long_d": 0, "short_d": 0, "det_prob": 0.9, "malignancy": 0.2,
            "size_source": "segmentation", "seg_voxels": 1}
    return pd.DataFrame([
        {**base, "SeriesInstanceUID": "prior", "exam": 0, "exam_day": 0, "x": 0, "y": 0, "z": 0, "mean_d": 6.0,
         "volume": 113.0},
        {**base, "SeriesInstanceUID": "current", "exam": 1, "exam_day": 365, "x": 1, "y": 0, "z": 0,
         "mean_d": 8.0, "volume": 268.0},
        {**base, "SeriesInstanceUID": "current", "exam": 1, "exam_day": 365, "x": 60, "y": 0, "z": 0,
         "mean_d": 5.0, "volume": 65.0},
    ])


IDENTITY = {"metric": -0.8, **{f"m{i}{j}": float(i == j) for i in range(3) for j in range(3)},
            "o0": 0.0, "o1": 0.0, "o2": 0.0}


def test_tracks_from_rows_registered(tmp_path):
    t = tracks_from_rows(_rows(), IDENTITY)
    cur = t[t.exam == 1].sort_values("x")
    assert cur.comparable.all()
    assert cur.prior_mean_d.iloc[0] == 6.0 and bool(cur.lungrads_growth.iloc[0])
    assert bool(cur.is_new.iloc[1])
    p = tmp_path / "tracks.csv"
    t.to_csv(p, index=False)
    agent = PulmoGuardAgent()
    study = agent._study_from_tracks(p, "current", seg_used=True)
    assert not study.baseline and study.nodules[0].diameter_source == "segmentation"
    assert agent._report(study, tmp_path / "c", []).report["exam_category"] in ("4A", "4B")


def test_tracks_from_rows_bad_registration_is_not_compared():
    t = tracks_from_rows(_rows(), {**IDENTITY, "metric": -0.1})
    cur = t[t.exam == 1]
    assert not cur.comparable.any() and not cur.is_new.any() and not cur.lungrads_growth.any()
