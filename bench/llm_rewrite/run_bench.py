"""
run_bench.py — 同一組 Lung-RADS 報告，讓 OpenAI 相容服務上的模型改寫病人說明，記錄 guard 結果與延遲。

用法：python -m bench.llm_rewrite.run_bench --reports bench/llm_rewrite/reports50.json \
          --base http://127.0.0.1:8000/v1 --model <served name> --label <label> --out out.jsonl
"""
from __future__ import annotations

import argparse
import json
import time

import requests

from src.report.patient import build_messages, guard, template_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="{}", help="額外 JSON 參數併入請求")
    a = ap.parse_args()
    reps = json.load(open(a.reports))
    extra = json.loads(a.extra)
    n_ok = n = 0
    with open(a.out, "a") as f:
        for i, rep in enumerate(reps):
            for lang in ("zh", "en"):
                msgs = build_messages(rep, lang)
                t = time.time()
                err = text = None
                try:
                    r = requests.post(f"{a.base}/chat/completions", timeout=300, json={
                        "model": a.model, "messages": msgs, "temperature": 0.2, "max_tokens": 768, **extra})
                    r.raise_for_status()
                    j = r.json()
                    text = (j["choices"][0]["message"].get("content") or "").strip()
                    usage = j.get("usage", {})
                except Exception as e:  # noqa: BLE001
                    err, usage = str(e)[:300], {}
                dt = time.time() - t
                g = guard(text, rep, lang) if text else ["no output"]
                n += 1
                n_ok += not g
                f.write(json.dumps({"label": a.label, "idx": i, "study": rep["study_id"],
                                    "category": rep["exam_category"], "baseline": rep.get("baseline", True),
                                    "lang": lang, "template": template_text(rep, lang), "text": text,
                                    "guard": g, "error": err, "latency_s": round(dt, 2), "usage": usage},
                                   ensure_ascii=False) + "\n")
                f.flush()
    print(f"{a.label}: guard pass {n_ok}/{n}")


if __name__ == "__main__":
    main()
