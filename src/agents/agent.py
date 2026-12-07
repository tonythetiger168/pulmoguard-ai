"""
agent.py — PulmoGuard 智能體：影像模型當工具，LLM 只負責協調與解釋

    分析（固定流程，不交給 LLM 決定，小模型也不會漏步驟）
      LDCT（＋前次影像）→ 偵測 → 分割 → 惡性度 →（對位、配對、增大/新生）→ 規則式 Lung-RADS 報告
      → 病人說明（LLM 潤稿＋守門，失敗回退模板）
    追問（LLM + 唯讀事實工具）
      get_exam_summary / get_nodule / get_followup_plan / explain_lungrads / get_limitations
      → 回答守門（數字、分級、確診字眼）→ 不通過就改用規則式回答

每一步都寫進病例資料夾的 agent_log.jsonl，報告的每一句都帶 sources，可以逐句追溯到模型輸出。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.report import build_report, patient_explanations, to_markdown
from src.report.adapters import build_study, load_detector_json, load_study_json, load_tracks
from src.report.schema import ModelInfo, Study

from . import qa
from .llm import ChatLLM

SYSTEM_PROMPT = """You are PulmoGuard, an assistant that explains one lung cancer screening low-dose CT (LDCT) result.
Rules you must follow:
1. Use ONLY facts returned by the tools (or given in FACTS). Never invent or estimate a number, size, count,
   probability, date or interval. If something was not measured, say the AI did not measure it.
2. The Lung-RADS category was set by fixed rules from the measurements. Never change it or suggest another one.
3. You do not diagnose. Never say cancer is present, absent, confirmed or ruled out. AI malignancy scores are
   only a reference for the radiologist.
4. Encourage the person to discuss results and next steps with their doctor. If they describe symptoms such as
   coughing up blood, trouble breathing or chest pain, tell them to seek medical care now.
5. Answer in {language}, plainly and briefly (under 150 words)."""

LANG_NAME = {"zh": "Traditional Chinese (繁體中文)", "en": "English"}


@dataclass
class Case:
    case_dir: Path
    report: dict
    log: list[dict] = field(default_factory=list)
    chat: list[dict] = field(default_factory=list)

    def save(self) -> None:
        d = self.case_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.json").write_text(json.dumps(self.report, ensure_ascii=False, indent=1))
        for lang in ("zh", "en"):
            (d / f"report.{lang}.md").write_text(to_markdown(self.report, lang))
        (d / "agent_log.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.log))
        (d / "chat.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.chat))

    @classmethod
    def load(cls, case_dir: str | Path) -> Case:
        d = Path(case_dir)

        def jl(name):
            p = d / name
            return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

        return cls(d, json.loads((d / "report.json").read_text()), jl("agent_log.jsonl"), jl("chat.jsonl"))


class PulmoGuardAgent:
    def __init__(self, llm: ChatLLM | None = None, *, malignancy_review: float = 0.5, det_threshold: float = 0.5,
                 top_k: int = 5, max_tool_rounds: int = 4, history_turns: int = 3):
        self.llm = llm
        self.malignancy_review = malignancy_review
        self.det_threshold = det_threshold
        self.top_k = top_k
        self.max_tool_rounds = max_tool_rounds
        self.history_turns = history_turns
        self.tool_mode: str | None = None  # "tools" | "context"，第一次追問時自動判斷

    # ------------------------------------------------------------------ 分析
    def _report(self, study: Study, case_dir: Path, log: list[dict]) -> Case:
        t0 = time.time()
        rep = build_report(study, self.malignancy_review)
        _log(log, "lungrads_report", {"exam_category": rep["exam_category"], "nodules": len(study.nodules),
                                      "rule_engine": "Lung-RADS v2022 (src/report/lungrads.py)"})
        fn = None
        if self.llm is not None:
            llm = self.llm

            def fn(messages):
                return llm.chat(messages)["content"]

            fn.backend_name = llm.name  # type: ignore[attr-defined]
        rep["patient"] = patient_explanations(rep, fn)
        _log(log, "patient_explanation", {lang: {"backend": v["backend"], "guard": v["guard"]}
                                          for lang, v in rep["patient"].items()} | {"seconds": round(time.time() - t0, 1)})
        case = Case(Path(case_dir), rep, log)
        case.save()
        return case

    def analyze_scan(self, scan: str | Path, case_dir: str | Path, *, prior: str | Path | None = None,
                     days_between: float | None = None, models=None, device: str | None = None) -> Case:
        """從 CT 影像開始：跑全部影像模型，再出報告。需要 torch/monai/SimpleITK（nnunetv2 選配）與模型檔。"""
        from .imaging import ImagingPipeline, ModelPaths, ScanInput

        case_dir = Path(case_dir)
        log: list[dict] = []
        if prior is not None and days_between is None:
            raise ValueError("有前次影像時必須給 days_between（兩次檢查間隔天數），增大與倍增時間都依賴它")
        pipe = ImagingPipeline(models or ModelPaths(), case_dir, device, lambda s, i: _log(log, s, i))
        cur = ScanInput(Path(scan), exam_day=float(days_between or 0))
        pri = ScanInput(Path(prior), exam_day=0.0) if prior is not None else None
        tracks_path = pipe.run(cur, pri)
        study = self._study_from_tracks(tracks_path, cur.uid, seg_used=(pipe.models.seg_model is not None))
        return self._report(study, case_dir, log)

    def _study_from_tracks(self, tracks_path: Path, uid: str, seg_used: bool) -> Study:
        study = load_tracks(tracks_path, det_threshold=self.det_threshold, top_k=self.top_k)[uid]
        t = pd.read_csv(tracks_path, dtype={"SeriesInstanceUID": str})
        g = (t[(t.SeriesInstanceUID == uid) & (t.det_prob >= self.det_threshold)]
             .sort_values("det_prob", ascending=False).head(self.top_k))
        for n, src in zip(study.nodules, g.get("size_source", pd.Series(["segmentation"] * len(g)))):
            n.diameter_source = "segmentation" if src == "segmentation" else "detector_box"
        any_seg = any(n.diameter_source == "segmentation" for n in study.nodules)
        study.models = ModelInfo(
            detector=ModelInfo().detector + ("" if study.baseline else " + affine registration to prior exam"),
            segmentation="LIDC ROI nnU-Net fold 0 (val Dice 0.792)" if seg_used and any_seg else None)
        return study

    def analyze_outputs(self, case_dir: str | Path, *, detections: str | None = None, series: str | None = None,
                        malignancy: str | None = None, seg: str | None = None, tracks: str | None = None,
                        study_json: str | None = None) -> Case:
        """從已經跑好的模型輸出開始（RunPod 結果、examples/、其他系統）。CPU 即可。"""
        log: list[dict] = []
        if study_json:
            study = load_study_json(study_json)
            _log(log, "load_study", {"source": study_json})
        elif tracks:
            studies = load_tracks(tracks, det_threshold=self.det_threshold, top_k=self.top_k)
            study = studies[series or next(iter(studies))]
            _log(log, "load_tracks", {"source": tracks, "series": study.study_id})
        elif detections:
            dets = load_detector_json(detections)
            uid = series or next(iter(dets))
            mal = pd.read_csv(malignancy, dtype={"seriesuid": str}) if malignancy else None
            seg_d = json.loads(Path(seg).read_text()) if seg else None
            if seg_d and seg_d.get("seriesuid") not in (None, uid):
                seg_d = seg_d.get(uid)
            study = build_study(uid, dets[uid], det_threshold=self.det_threshold, top_k=self.top_k,
                                malignancy=mal, seg=seg_d)
            _log(log, "load_outputs", {"detections": detections, "malignancy": malignancy, "seg": seg,
                                       "series": uid})
        else:
            raise ValueError("需要 detections、tracks 或 study_json 其中之一")
        return self._report(study, Path(case_dir), log)

    # ------------------------------------------------------------------ 追問
    def ask(self, case: Case, question: str, lang: str | None = None) -> dict:
        lang = lang or qa._detect_lang(question)
        t0 = time.time()
        if self.llm is None:
            res = {"answer": qa.rule_answer(case.report, question, lang), "backend": "rules", "guard": None,
                   "tool_calls": []}
        else:
            try:
                res = self._ask_llm(case, question, lang)
            except Exception as e:  # 服務掛掉、逾時 → 規則式回答
                res = {"answer": qa.rule_answer(case.report, question, lang), "backend": "rules (fallback)",
                       "guard": f"llm error: {type(e).__name__}: {e}", "tool_calls": []}
        res["seconds"] = round(time.time() - t0, 1)
        case.chat.append({"q": question, "lang": lang, **res})
        case.save()
        return res

    def _history(self, case: Case) -> list[dict]:
        msgs = []
        for turn in case.chat[-self.history_turns:]:
            msgs += [{"role": "user", "content": turn["q"]}, {"role": "assistant", "content": turn["answer"]}]
        return msgs

    def _ask_llm(self, case: Case, question: str, lang: str) -> dict:
        rep = case.report
        system = {"role": "system", "content": SYSTEM_PROMPT.format(language=LANG_NAME[lang])}
        seen: list = [turn["answer"] for turn in case.chat[-self.history_turns:]]
        calls: list[dict] = []
        text = None
        if self.tool_mode in (None, "tools"):
            messages = [system, *self._history(case), {"role": "user", "content": question}]
            try:
                for _ in range(self.max_tool_rounds):
                    msg = self.llm.chat(messages, tools=qa.TOOL_SPECS)
                    tcs = msg.get("tool_calls") or []
                    if not tcs:
                        text = msg["content"].strip()
                        break
                    messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
                    for tc in tcs:
                        fn = tc.get("function", {})
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            args = json.loads(args or "{}")
                        out = qa.call_tool(rep, fn.get("name", ""), args, lang)
                        seen.append(out)
                        calls.append({"name": fn.get("name"), "args": args})
                        messages.append({"role": "tool", "tool_call_id": tc.get("id", fn.get("name")),
                                         "content": json.dumps(out, ensure_ascii=False)})
                self.tool_mode = "tools"
            except Exception as e:
                if self.tool_mode == "tools":
                    raise
                self.tool_mode = "context"   # 這個後端不支援 tools → 改成把事實直接放進提示
                calls.append({"name": "(tools unsupported)", "args": {"error": f"{type(e).__name__}"}})
        if text is None:
            facts = self._all_facts(rep, lang, question)
            seen.append(facts)
            calls.append({"name": "(facts in prompt)", "args": {}})
            messages = [{"role": "system", "content": system["content"] + "\n\nFACTS (read-only):\n"
                         + json.dumps(facts, ensure_ascii=False)},
                        *self._history(case), {"role": "user", "content": question}]
            text = self.llm.chat(messages)["content"].strip()
        if not calls:   # 模型沒查任何工具就回答：仍用全部事實守門，但記錄下來
            seen.append(self._all_facts(rep, lang, question))
        errs = qa.answer_guard(text, rep, seen, question)
        if errs:
            return {"answer": qa.rule_answer(rep, question, lang), "backend": "rules (llm answer rejected)",
                    "guard": "; ".join(errs), "rejected_llm_text": text, "tool_calls": calls}
        if qa.RED_FLAG_Q.search(question) and qa.RED_FLAG[lang] not in text:
            text = qa.RED_FLAG[lang] + "\n" + text
        return {"answer": text, "backend": self.llm.name, "guard": "passed", "tool_calls": calls}

    @staticmethod
    def _all_facts(rep: dict, lang: str, question: str) -> dict:
        facts = {"summary": qa.get_exam_summary(rep, lang),
                 "nodules": [qa.get_nodule(rep, n["nodule_id"], lang) for n in rep["inputs"]["nodules"]],
                 "followup": qa.get_followup_plan(rep, lang), "limitations": qa.get_limitations(rep, lang)}
        m = qa.CAT_RE.search(question)
        if m and m.group(1).upper() in qa.MEANING:
            facts["asked_category"] = qa.explain_lungrads(m.group(1), lang)
        return facts


def _log(log: list[dict], step: str, info: dict) -> None:
    log.append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": step, **info})
