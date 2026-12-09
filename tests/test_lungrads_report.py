"""Lung-RADS 報告原型：分級規則、可追溯性、LLM 守門（全部 CPU、無網路）。"""
import json
import subprocess
import sys

import pandas as pd
import pytest

from src.report import Nodule, Study, assess_nodule, build_report, guard, patient_explanations, to_markdown
from src.report.adapters import build_study, load_detector_json


def nod(d, **kw):
    return Nodule(nodule_id=1, center_mm=(0.0, 0.0, 0.0), diameter_mm=d, diameter_source="detector_box",
                  det_prob=0.9, **kw)


@pytest.mark.parametrize("d,cat", [(4.0, "2"), (5.94, "2"), (5.96, "3"), (6.0, "3"), (7.9, "3"),
                                   (8.0, "4A"), (14.9, "4A"), (15.0, "4B"), (30.0, "4B")])
def test_solid_diameter_thresholds(d, cat):
    assert assess_nodule(nod(d)).category == cat


@pytest.mark.parametrize("v,cat", [(100, "2"), (113, "3"), (267, "3"), (268, "4A"), (1767, "4B")])
def test_solid_volume_thresholds(v, cat):
    n = nod(7.0, volume_mm3=v)
    n.diameter_source = "segmentation"
    assert assess_nodule(n).category == cat


def test_part_solid_and_ggn():
    assert assess_nodule(nod(5.0, nodule_type="part_solid")).category == "2"
    assert assess_nodule(nod(10.0, nodule_type="part_solid", solid_component_mm=4.0)).category == "3"
    assert assess_nodule(nod(10.0, nodule_type="part_solid", solid_component_mm=7.0)).category == "4A"
    assert assess_nodule(nod(12.0, nodule_type="part_solid", solid_component_mm=8.0)).category == "4B"
    assert assess_nodule(nod(25.0, nodule_type="ground_glass")).category == "2"
    assert assess_nodule(nod(30.0, nodule_type="ground_glass")).category == "3"


def test_ai_score_never_changes_category_only_flags():
    a = assess_nodule(nod(6.5, malignancy_prob=0.95))
    assert a.category == "3" and a.flag_4x_review
    assert not assess_nodule(nod(4.0, malignancy_prob=0.95)).flag_4x_review  # 類別 2 不提示


def test_empty_study_is_category_1():
    rep = build_report(Study(study_id="x"))
    assert rep["exam_category"] == "1" and rep["management"]["followup_months"] == 12


def test_every_sentence_is_traceable():
    s = Study(study_id="s", nodules=[nod(9.0, malignancy_prob=0.7)])
    rep = build_report(s)
    for sent in rep["findings"] + [rep["impression"]]:
        assert sent["sources"] and sent["en"] and sent["zh"]
        for src in sent["sources"]:
            if src.startswith("nodules["):
                i = int(src[8:src.index("]")])
                field = src.split(".", 1)[1] if "." in src else None
                assert field is None or field in rep["inputs"]["nodules"][i]
    assert rep["exam_category"] == "4A"


def make_rep():
    rep = build_report(Study(study_id="s", nodules=[nod(9.0, malignancy_prob=0.7)]))
    return rep


def test_guard_passes_faithful_rewrite():
    rep = make_rep()
    ok = "您好，這次檢查在肺部看到 1 顆結節，約 9.0 mm，屬於 Lung-RADS 4A。建議 3 個月後再追蹤一次低劑量電腦斷層。"
    assert guard(ok, rep, "zh") == []


@pytest.mark.parametrize("bad,why", [
    ("Lung-RADS 4A. The nodule is 12 mm.", "numbers"),
    ("Lung-RADS 4A, follow up in 9 months... wait 24 months.", "numbers"),
    ("This scan is Lung-RADS 2, nothing to worry about.", "missing"),
    ("Lung-RADS 4A; you have been diagnosed with early cancer.", "banned"),
    ("屬於 Lung-RADS 4A，可以排除癌症。", "banned"),
])
def test_guard_rejects_hallucinations(bad, why):
    lang = "zh" if any("一" <= c <= "鿿" for c in bad) else "en"
    errs = guard(bad, make_rep(), lang)
    assert errs and any(why in e for e in errs), errs


def test_llm_fallback_to_template_on_violation():
    rep = make_rep()
    out = patient_explanations(rep, llm=lambda msgs: "Lung-RADS 4A. Your 20 mm tumour is cancer, diagnosed.")
    for lang in ("zh", "en"):
        assert out[lang]["backend"] == "template (fallback)"
        assert "rejected_llm_text" in out[lang]


def test_llm_error_falls_back():
    def boom(msgs):
        raise ConnectionError("down")
    assert patient_explanations(make_rep(), llm=boom)["en"]["backend"] == "template (fallback)"


def test_llm_prompt_only_contains_facts():
    seen = []
    patient_explanations(make_rep(), llm=lambda m: seen.append(m) or "x", langs=("en",))
    user = seen[0][1]["content"]
    assert "DRAFT" in user and "4A" in user and "9.0" in user


def test_adapters_join_malignancy_and_seg(tmp_path):
    det = tmp_path / "d.json"
    det.write_text(json.dumps({"validation": [{"image": "/x/u1.mhd",
                                               "box": [[1, 2, 3, 10, 8, 9], [50, 50, 50, 4, 4, 4]],
                                               "label_scores": [0.9, 0.3]}]}))
    dets = load_detector_json(det)
    mal = pd.DataFrame([{"seriesuid": "u1", "coordX": 1.5, "coordY": 2, "coordZ": 3, "probability": 0.9,
                         "malignancy": 0.66}])
    seg = {"mock": True, "lesions": [{"center_mm": [1, 2, 3], "diam_mm": 8.4, "volume_mm3": 300}]}
    s = build_study("u1", dets["u1"], malignancy=mal, seg=seg)
    assert len(s.nodules) == 1  # 0.3 低於門檻
    n = s.nodules[0]
    assert n.malignancy_prob == 0.66 and n.diameter_source == "segmentation" and n.volume_mm3 == 300
    assert "MOCK" in s.models.segmentation
    assert "MOCK" in to_markdown(build_report(s), "en")


def test_cli_on_examples(tmp_path):
    subprocess.run([sys.executable, "-m", "scripts.make_lungrads_report",
                    "--detections", "examples/lungrads/detections.json",
                    "--malignancy", "examples/lungrads/candidate_scores.csv",
                    "--seg", "examples/lungrads/segmentation_mock.json", "--out", str(tmp_path)], check=True)
    rep = json.loads((tmp_path / "demo-0001.json").read_text())
    assert rep["exam_category"] == "4B"
    assert (tmp_path / "demo-0002.zh.md").read_text().count("Lung-RADS 2") >= 1


# ---------------- 追蹤檢查（非基線）----------------

def fu(d, prior=None, days=365, new=False, comparable=True, **kw):
    return nod(d, comparable=comparable, is_new=new, prior_diameter_mm=prior, days_since_prior=days, **kw)


@pytest.mark.parametrize("d,cat", [(3.9, "2"), (4.0, "3"), (5.9, "3"), (6.0, "4A"), (7.9, "4A"), (8.0, "4B")])
def test_followup_new_solid(d, cat):
    assert assess_nodule(fu(d, new=True), baseline=False).category == cat


@pytest.mark.parametrize("prior,d,cat", [(5.0, 6.6, "4A"), (6.0, 7.9, "4A"), (7.0, 8.6, "4B"),
                                         (5.0, 6.5, "3")])  # +1.5 mm 不算增大（需 >1.5）
def test_followup_growth(prior, d, cat):
    assert assess_nodule(fu(d, prior, days=90), baseline=False).category == cat


@pytest.mark.parametrize("d,days,cat", [(7.0, 365, "2"), (7.0, 100, "3"), (10.0, 90, "3"), (10.0, 365, "2"),
                                        (10.0, 30, "4A"), (16.0, 365, "4B"), (4.0, 365, "2")])
def test_followup_stable_stepped(d, days, cat):
    assert assess_nodule(fu(d, d - 0.3, days=days), baseline=False).category == cat


def test_followup_not_comparable_uses_baseline_rules():
    a = assess_nodule(fu(9.0, comparable=False), baseline=False)
    assert a.category == "4A" and "baseline rule applied" in a.rule


def test_baseline_ignores_followup_fields():
    assert assess_nodule(fu(9.0, 5.0), baseline=True).category == "4A"


def test_tracks_example_end_to_end(tmp_path):
    from src.report.adapters import load_tracks
    st = load_tracks("examples/lungrads/tracks_demo.csv")
    assert st["demo-T0"].baseline and not st["demo-T1"].baseline
    rep = build_report(st["demo-T1"])
    assert rep["exam_category"] == "4B"  # 9.4 -> 11.5 mm 增大且 >=8 mm
    cats = sorted(a["category"] for a in rep["nodule_assessments"])
    assert cats == ["2", "3", "4B"]  # 穩定 7 mm 一年 -> 2；新 4.8 mm -> 3
    zh = to_markdown(rep, "zh")
    assert "新出現" in zh and "9.4 mm" in zh and "體積倍增時間 402 天" in zh
    p = patient_explanations(rep)
    assert "1 顆是新出現" in p["zh"]["text"] and guard(p["zh"]["text"], rep, "zh") == []
    assert guard(p["en"]["text"], rep, "en") == []


def test_growth_flag_mismatch_is_reported():
    s = Study(study_id="s", baseline=False, nodules=[fu(8.0, 6.0, upstream_growth_flag=False)])
    assert any("disagrees" in f["en"] for f in build_report(s)["findings"])


def test_low_confidence_new_uses_size_rule_and_asks_manual_check():
    n = fu(9.0, new=True, new_confident=False, prior_nearest_mm=6.2)
    a = assess_nodule(n, baseline=False)
    assert a.category == "4A" and "possible new" in a.rule  # 確定新生 9 mm 會是 4B
    rep = build_report(Study(study_id="s", baseline=False, nodules=[n]))
    assert any("6.2 mm" in f["zh"] and "人工對照" in f["zh"] for f in rep["findings"])
    assert "新出現" not in patient_explanations(rep)["zh"]["text"]
    assert assess_nodule(fu(9.0, new=True, new_confident=True), baseline=False).category == "4B"


def test_refined_tracks_columns(tmp_path):
    import pandas as pd

    from src.report.adapters import load_tracks
    t = pd.read_csv("examples/lungrads/tracks_demo.csv")
    t["is_new_refined"] = False
    t["rematched"] = False
    t["growth_confident"] = False
    t.loc[t.nodule_id == 1, "growth_confident"] = True
    t.loc[(t.exam == 1) & (t.nodule_id == 0), "rematched"] = True
    t.to_csv(tmp_path / "r.csv", index=False)
    s = load_tracks(tmp_path / "r.csv")["demo-T1"]
    assert s.nodules[2].is_new and s.nodules[2].new_confident is False
    en = to_markdown(build_report(s), "en")
    assert "possibly new" in en and "image appearance" in en and "supports the growth" in en


def test_large_nodule_filter_excludes_size_only():
    fp = nod(20.0, large_real=False, large_prob=0.1)
    small = nod(7.0)
    small.nodule_id = 2
    rep = build_report(Study(study_id="s", nodules=[fp, small]))
    assert rep["exam_category"] == "3" and rep["nodule_assessments"][0]["excluded"]
    assert "20.0" not in patient_explanations(rep)["zh"]["text"]
    assert any("可能誤報" in f["zh"] for f in rep["findings"])
    # 增大事件仍然計入
    grow = fu(20.0, 17.0, large_real=False)
    assert build_report(Study(study_id="g", baseline=False, nodules=[grow]))["exam_category"] == "4B"


# --- 2026-12 LLM 潤稿實測後補的守門（NLST 50 份 × MedGemma 2 / Gemma 4 / HeliosLM） ---

def make_rep_3_4b():
    nods = [Nodule(nodule_id=i, center_mm=(0.0, 0.0, float(i)), diameter_mm=d, diameter_source="detector_box",
                   det_prob=0.9) for i, d in enumerate((18.2, 6.0, 5.0), start=1)]
    return build_report(Study(study_id="s3", nodules=nods))


def test_guard_catches_count_change_hidden_by_category_digit():
    rep = make_rep_3_4b()
    assert rep["exam_category"] == "4B"
    bad = "這次在肺部發現了 4 個小結節，最大的約 18.2 mm，屬於 Lung-RADS 4B。"
    assert any("nodule count" in e for e in guard(bad, rep, "zh"))
    assert any("nodule count" in e for e in guard(
        "This scan found 4 small spots in your lungs; the largest is 18.2 mm. Lung-RADS 4B.", rep, "en"))
    ok = "這次在肺部發現了 3 個小結節，最大的約 18.2 mm，屬於 Lung-RADS 4B。"
    assert not any("nodule count" in e for e in guard(ok, rep, "zh"))


def test_guard_rejects_assumed_type_as_solid():
    rep = make_rep_3_4b()
    errs = guard("這次發現 3 顆實性結節，最大的約 18.2 mm，屬於 Lung-RADS 4B。", rep, "zh")
    assert any("type" in e for e in errs)


def test_guard_rejects_not_grown_as_unchanged():
    rep = make_rep()
    rep["baseline"] = False
    rep["inputs"]["nodules"][0].update(comparable=True, is_new=False, prior_diameter_mm=9.0)
    from src.report.patient import template_text
    assert "沒有變大" in template_text(rep, "zh")
    errs = guard("和上次相比，可比對的結節大小沒有變化。屬於 Lung-RADS 4A，約 9.0 mm。", rep, "zh")
    assert any("not grown" in e for e in errs)
    assert guard(template_text(rep, "en"), rep, "en") == []


def test_llm_facts_skip_excluded_nodules_and_assumed_type():
    from src.report.patient import build_messages
    rep = make_rep_3_4b()
    rep["nodule_assessments"][2]["excluded"] = True
    facts = json.loads(build_messages(rep, "zh")[1]["content"].split("FACTS (read-only):\n")[1].split("\n\nDRAFT")[0])
    assert facts["nodule_count"] == 2 and len(facts["nodules"]) == 2
    assert all("nodule_type" not in n for n in facts["nodules"])


def test_new_nodule_without_interval_does_not_crash():
    n = nod(7.0, comparable=True, is_new=True, new_confident=True, days_since_prior=None)
    rep = build_report(Study(study_id="n", nodules=[n], baseline=False, exam_index=1))
    assert any("新出現" in f["zh"] for f in rep["findings"])
