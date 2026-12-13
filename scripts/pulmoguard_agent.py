"""
pulmoguard_agent.py — PulmoGuard 智能體命令列

1) 從 CT 影像分析（需要 GPU 較快；RTX 4060 8 GB 可跑，模型依序載入）：
    bash scripts/fetch_agent_models.sh            # 第一次：下載偵測器、LUNA25、LIDC 分割權重到 models/
    python -m scripts.pulmoguard_agent analyze --scan path/to/ct.nii.gz --out runs/agent/case1
    python -m scripts.pulmoguard_agent analyze --scan now.nii.gz --prior last_year.nii.gz --days 365 --out runs/agent/case2
   --scan / --prior 可以是 DICOM 資料夾、.nii(.gz) 或 .mhd。

2) 從已跑好的模型輸出分析（CPU、免模型檔，例如 RunPod 結果或範例資料）：
    python -m scripts.pulmoguard_agent analyze --detections examples/lungrads/detections.json \
        --malignancy examples/lungrads/candidate_scores.csv --seg examples/lungrads/segmentation_mock.json \
        --series demo-0001 --out runs/agent/demo

3) 追問（有 LLM 就用 LLM + 守門，沒有就用規則式回答）：
    python -m scripts.pulmoguard_agent chat --case runs/agent/demo                # 互動模式
    python -m scripts.pulmoguard_agent chat --case runs/agent/demo -q "第 1 顆結節多大？"

本機 LLM（Ollama，Gemma 4 E4B 4-bit 約 5 GB）：
    ollama pull gemma4:e4b
    PULMOGUARD_LLM_MODEL=gemma4:e4b python -m scripts.pulmoguard_agent chat --case runs/agent/demo --llm openai
HeliosLM 或 vLLM：設定 PULMOGUARD_LLM_BASE_URL / PULMOGUARD_LLM_MODEL 即可。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.agents import Case, OpenAICompatible, PulmoGuardAgent


def make_agent(a) -> PulmoGuardAgent:
    llm = OpenAICompatible() if a.llm == "openai" else None
    return PulmoGuardAgent(llm, det_threshold=a.det_threshold, top_k=a.top_k, malignancy_review=a.malignancy_review)


def main() -> None:
    ap = argparse.ArgumentParser(description="PulmoGuard 智能體")
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="分析一份 LDCT（或已有的模型輸出）並產生報告")
    an.add_argument("--out", required=True, help="病例資料夾")
    an.add_argument("--scan", help="CT：DICOM 資料夾 / .nii(.gz) / .mhd")
    an.add_argument("--prior", help="前次 CT（選配）")
    an.add_argument("--days", type=float, help="前次到本次的天數（有 --prior 時必填）")
    an.add_argument("--models", default="models", help="模型根目錄（bundles/、luna25/、lidc_roi/）")
    an.add_argument("--device", help="cuda / cpu（預設自動）")
    an.add_argument("--detections")
    an.add_argument("--malignancy")
    an.add_argument("--seg")
    an.add_argument("--tracks")
    an.add_argument("--study_json")
    an.add_argument("--series")
    ch = sub.add_parser("chat", help="對已分析的病例追問")
    ch.add_argument("--case", required=True)
    ch.add_argument("-q", "--question", action="append", help="直接問（可重複）；不給就進互動模式")
    ch.add_argument("--lang", choices=["zh", "en"])
    for p in (an, ch):
        p.add_argument("--llm", choices=["none", "openai"], default="none")
        p.add_argument("--det_threshold", type=float, default=0.5)
        p.add_argument("--top_k", type=int, default=5)
        p.add_argument("--malignancy_review", type=float, default=0.5)
    a = ap.parse_args()
    agent = make_agent(a)

    if a.cmd == "analyze":
        if a.scan:
            from src.agents.imaging import ModelPaths

            case = agent.analyze_scan(a.scan, a.out, prior=a.prior, days_between=a.days,
                                      models=ModelPaths.from_root(a.models), device=a.device)
        else:
            case = agent.analyze_outputs(a.out, detections=a.detections, series=a.series, malignancy=a.malignancy,
                                         seg=a.seg, tracks=a.tracks, study_json=a.study_json)
        rep = case.report
        print(f"Lung-RADS {rep['exam_category']}，{len(rep['inputs']['nodules'])} 顆結節 → {Path(a.out)}/report.zh.md")
        print(rep["patient"]["zh"]["text"])
        return

    case = Case.load(a.case)
    qs = a.question
    if qs:
        for q in qs:
            _show(agent.ask(case, q, a.lang))
        return
    print("PulmoGuard 智能體（輸入問題，空白行離開）。AI 結果僅供醫師參考，不是診斷。")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        _show(agent.ask(case, q, a.lang))


def _show(res: dict) -> None:
    print(res["answer"])
    note = res["backend"] + (f"；守門：{res['guard']}" if res.get("guard") not in (None, "passed") else "")
    print(f"  〔{note}〕")


if __name__ == "__main__":
    main()
