"""
qa.py — 對報告的追問：唯讀「事實工具」、回答守門、無 LLM 時的規則式回答

原則（與 src/report/patient.py 相同）：
- LLM 只能查事實工具、再用白話說明；分級與數字都來自規則與影像模型。
- 回答裡的每個數字都必須出現在本次對話已提供的事實中；Lung-RADS 分級只能是本病例出現過的分級
  （或使用者問到、經 explain_lungrads 查過的分級）；不得出現確診 / 排除癌症等斷言。
- 任何一條不通過 → 改用規則式回答，並把被擋下的原因記錄下來。
"""
from __future__ import annotations

import json
import re

from src.report.lungrads import CATEGORY_ORDER, MANAGEMENT
from src.report.patient import BANNED, CAT_RE, MEANING, NUM_RE, _norm

# ---------- 事實工具（全部唯讀，只回傳報告 JSON 裡已有的內容） ----------


def _lang_pick(d: dict, lang: str):
    return d.get(lang, d.get("en"))


def _nodule_sentences(rep: dict, nid: int, lang: str) -> list[str]:
    tag = (f"Nodule {nid}:", f"結節 {nid}：")
    return [s[lang] for s in rep["findings"] if s["en"].startswith(tag[0]) or s["zh"].startswith(tag[1])]


def get_exam_summary(rep: dict, lang: str = "zh") -> dict:
    excl = {a["nodule_id"] for a in rep["nodule_assessments"] if a.get("excluded")}
    nods = [n for n in rep["inputs"]["nodules"] if n["nodule_id"] not in excl]
    return {
        "exam_category": rep["exam_category"],
        "impression": rep["impression"][lang],
        "baseline_exam": rep.get("baseline", True),
        "nodule_count": len(nods),
        "nodule_ids": [n["nodule_id"] for n in nods],
        "largest_diameter_mm": max((n["diameter_mm"] for n in nods), default=None),
        "per_nodule_category": {a["nodule_id"]: a["category"] for a in rep["nodule_assessments"]},
        "patient_text": rep.get("patient", {}).get(lang, {}).get("text"),
    }


def get_nodule(rep: dict, nodule_id: int, lang: str = "zh") -> dict:
    nid = int(nodule_id)
    n = next((x for x in rep["inputs"]["nodules"] if x["nodule_id"] == nid), None)
    if n is None:
        return {"error": f"no nodule {nid}; valid ids: {[x['nodule_id'] for x in rep['inputs']['nodules']]}"}
    a = next(x for x in rep["nodule_assessments"] if x["nodule_id"] == nid)
    keep = ("nodule_id", "diameter_mm", "diameter_source", "volume_mm3", "nodule_type", "type_source", "det_prob",
            "malignancy_prob", "is_new", "prior_diameter_mm", "days_since_prior", "volume_change_pct", "vdt_days")
    return {"facts": {k: n[k] for k in keep if n.get(k) is not None},
            "lungrads_category": a["category"], "rule": a["rule"],
            "excluded_as_false_positive": a.get("excluded", False),
            "report_sentences": _nodule_sentences(rep, nid, lang)}


def get_followup_plan(rep: dict, lang: str = "zh") -> dict:
    return {"exam_category": rep["exam_category"], "recommendation": rep["management"][lang],
            "followup_months": rep["management"]["followup_months"]}


def explain_lungrads(category: str, lang: str = "zh") -> dict:
    cat = str(category).upper().replace("LUNG-RADS", "").strip()
    if cat not in MEANING:
        return {"error": f"unknown category {category!r}; known: {list(MEANING)}"}
    i = 0 if lang == "en" else 1
    m = MANAGEMENT[cat]
    return {"category": cat, "meaning": MEANING[cat][i], "usual_management": m[lang], "followup_months": m["months"]}


def get_limitations(rep: dict, lang: str = "zh") -> dict:
    return {"limitations": [s[lang] for s in rep["limitations"]], "disclaimer": rep["disclaimer"][lang],
            "models": rep["inputs"]["models"]}


TOOL_SPECS = [
    {"name": "get_exam_summary", "description": "Overall Lung-RADS category, nodule count and impression of this scan.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_nodule", "description": "All measured facts and the Lung-RADS rule for one nodule.",
     "parameters": {"type": "object", "properties": {"nodule_id": {"type": "integer"}}, "required": ["nodule_id"]}},
    {"name": "get_followup_plan", "description": "Recommended next step and follow-up interval.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "explain_lungrads", "description": "General meaning of a Lung-RADS category (1, 2, 3, 4A, 4B).",
     "parameters": {"type": "object", "properties": {"category": {"type": "string"}}, "required": ["category"]}},
    {"name": "get_limitations", "description": "What the AI did not assess, model versions and disclaimer.",
     "parameters": {"type": "object", "properties": {}}},
]


def call_tool(rep: dict, name: str, args: dict, lang: str) -> dict:
    fns = {"get_exam_summary": lambda: get_exam_summary(rep, lang),
           "get_nodule": lambda: get_nodule(rep, args.get("nodule_id", 0), lang),
           "get_followup_plan": lambda: get_followup_plan(rep, lang),
           "explain_lungrads": lambda: explain_lungrads(args.get("category", ""), lang),
           "get_limitations": lambda: get_limitations(rep, lang)}
    if name not in fns:
        return {"error": f"unknown tool {name}"}
    try:
        return fns[name]()
    except Exception as e:  # 參數型別錯等 → 交回模型自己修正
        return {"error": f"{type(e).__name__}: {e}"}


# ---------- 回答守門 ----------

DIAGNOSIS_Q = re.compile(r"是不是.{0,4}癌|是.{0,4}癌嗎|會不會.{0,4}癌|得了.{0,4}癌|is it cancer|do i have cancer|am i going to die|"
                         r"會死|治療|開刀|手術|化療|treatment|surgery|chemo", re.IGNORECASE)
RED_FLAG_Q = re.compile(r"咳血|吐血|呼吸困難|喘不過氣|胸痛|cough(?:ing)? (?:up )?blood|short(?:ness)? of breath|"
                        r"can'?t breathe|chest pain", re.IGNORECASE)


def _numbers_in(obj) -> set[str]:
    s = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    out = set()
    for m in NUM_RE.findall(s):
        out.add(_norm(m))
        if "." in m:  # 允許合理的四捨五入：7.94 → 7.9 / 8
            v = float(m)
            out |= {_norm(f"{v:.1f}"), _norm(f"{v:.0f}"), _norm(f"{v * 100:.0f}")}
    return out


def allowed_numbers(rep: dict, seen: list) -> set[str]:
    nums = _numbers_in(rep) | {"0", "1"}
    for obj in seen:
        nums |= _numbers_in(obj)
    return nums


def allowed_categories(rep: dict, seen: list) -> set[str]:
    cats = {rep["exam_category"]} | {a["category"] for a in rep["nodule_assessments"]}
    for obj in seen:
        if isinstance(obj, dict) and obj.get("category") in CATEGORY_ORDER:
            cats.add(obj["category"])
    return cats


def answer_guard(text: str, rep: dict, seen: list, question: str = "") -> list[str]:
    errs = []
    extra = sorted({_norm(m) for m in NUM_RE.findall(text)} - allowed_numbers(rep, seen + [question]))
    if extra:
        errs.append(f"numbers not in the case facts: {extra}")
    asked = {c.upper() for c in CAT_RE.findall(question)}
    wrong = {c.upper() for c in CAT_RE.findall(text)} - allowed_categories(rep, seen) - asked
    if wrong:
        errs.append(f"Lung-RADS categories not in this case: {sorted(wrong)}")
    for b in BANNED:
        if re.search(b, text, re.IGNORECASE):
            errs.append(f"banned phrase: {b}")
    if not text.strip():
        errs.append("empty answer")
    return errs


# ---------- 無 LLM / LLM 被擋下時的規則式回答 ----------

SAFETY = {
    "zh": "AI 結果只是給醫師的參考，不是診斷；是否為癌症、要不要做其他檢查或治療，請和您的醫師討論。",
    "en": "The AI results are a reference for your doctor, not a diagnosis. Whether it is cancer, and any further "
          "tests or treatment, should be discussed with your doctor.",
}
RED_FLAG = {
    "zh": "如果您現在有咳血、呼吸困難或胸痛等症狀，請不要等追蹤時間，儘快就醫或撥打 119。",
    "en": "If you have coughing up blood, trouble breathing or chest pain now, do not wait for the follow-up "
          "scan: seek medical care right away or call your local emergency number.",
}


def _nodule_ids_in(q: str) -> list[int]:
    m = re.findall(r"(?:nodule|結節|第)\s*#?\s*(\d+)", q, re.IGNORECASE)
    return [int(x) for x in m]


def _detect_lang(q: str) -> str:
    return "zh" if re.search(r"[一-鿿]", q) else "en"


def rule_answer(rep: dict, question: str, lang: str | None = None) -> str:
    lang = lang or _detect_lang(question)
    q = question.lower()
    parts: list[str] = []
    if RED_FLAG_Q.search(question):
        parts.append(RED_FLAG[lang])
    ids = _nodule_ids_in(question)
    for nid in ids:
        info = get_nodule(rep, nid, lang)
        parts += info.get("report_sentences") or [info.get("error", "")]
    fu = get_followup_plan(rep, lang)
    if re.search(r"追蹤|回診|多久|下次|什麼時候|follow|next|when|month", q):
        parts.append(f"Lung-RADS {fu['exam_category']}：{fu['recommendation']}" if lang == "zh"
                     else f"Lung-RADS {fu['exam_category']}: {fu['recommendation']}")
    m = CAT_RE.search(question)
    if m and m.group(1).upper() in MEANING or re.search(r"什麼意思|代表|mean", q):
        cat = m.group(1).upper() if m else rep["exam_category"]
        e = explain_lungrads(cat, lang)
        if "error" not in e:
            parts.append(f"Lung-RADS {cat}：{e['meaning']}。" if lang == "zh" else f"Lung-RADS {cat}: {e['meaning']}.")
    if re.search(r"為什麼|原因|why|rule", q) and not ids:
        for a in rep["nodule_assessments"]:
            if a["category"] == rep["exam_category"]:
                sents = _nodule_sentences(rep, a["nodule_id"], lang)
                parts += sents[:1] + [x for x in sents if "Lung-RADS" in x]
    if re.search(r"變大|長大|增大|前次|上次|新的|grow|prior|previous|new", q) and not ids:
        parts += [s[lang] for s in rep["findings"]
                  if any(k in s["en"] for k in ("prior", "new since", "possibly new", "no usable prior"))]
        if rep.get("baseline", True):
            parts.append("這是基線檢查，沒有前次影像可比較。" if lang == "zh"
                         else "This is a baseline exam; there is no prior scan to compare with.")
    if re.search(r"多大|大小|尺寸|幾顆|多少顆|size|how big|how many|largest", q) and not ids:
        s = get_exam_summary(rep, lang)
        if s["nodule_count"]:
            parts.append(f"共 {s['nodule_count']} 顆結節，最大約 {s['largest_diameter_mm']:.1f} mm。" if lang == "zh"
                         else f"{s['nodule_count']} nodule(s); the largest is about {s['largest_diameter_mm']:.1f} mm.")
        else:
            parts.append("這次沒有發現需要注意的結節。" if lang == "zh" else "No nodules needing attention were found.")
    if re.search(r"限制|準不準|可靠|accura|reliab|limit", q):
        parts += get_limitations(rep, lang)["limitations"]
    if not parts or (len(parts) == 1 and parts[0] == RED_FLAG[lang]):
        parts.append(rep["impression"][lang])
    if DIAGNOSIS_Q.search(question) or not parts:
        parts.append(SAFETY[lang])
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return "\n".join(out)
