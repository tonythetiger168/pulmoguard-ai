"""
run_bench.py — 同一組 Lung-RADS 報告，讓 OpenAI 相容服務上的模型改寫病人說明，記錄 guard 結果與延遲。

用法：python -m bench.llm_rewrite.run_bench --reports bench/llm_rewrite/reports50.json \
          --base http://127.0.0.1:8000/v1 --model <served name> --label <label> --out out.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from src.report.patient import build_messages, guard, template_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api", choices=["openai", "ollama"], default="openai")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--extra", default="{}", help="額外 JSON 參數併入請求")
    a = ap.parse_args()
    reps = json.load(open(a.reports))
    extra = json.loads(a.extra)
    jobs = [(i, rep, lang) for i, rep in enumerate(reps) for lang in ("zh", "en")]

    def one(job):
        i, rep, lang = job
        t = time.time()
        err = text = None
        usage = {}
        try:
            if a.api == "ollama":  # Ollama 原生 API：可用 think=false 關掉思考模式
                r = requests.post(f"{a.base}/api/chat", timeout=300, json={
                    "model": a.model, "messages": build_messages(rep, lang), "stream": False, "think": False,
                    "options": {"temperature": 0.2, "num_predict": 768}, **extra})
                r.raise_for_status()
                j = r.json()
                text = (j["message"].get("content") or "").strip()
                usage = {"completion_tokens": j.get("eval_count"), "prompt_tokens": j.get("prompt_eval_count"),
                         "thinking_chars": len(j["message"].get("thinking") or "")}
            else:
                r = requests.post(f"{a.base}/chat/completions", timeout=300, json={
                    "model": a.model, "messages": build_messages(rep, lang), "temperature": 0.2,
                    "max_tokens": 768, **extra})
                r.raise_for_status()
                j = r.json()
                text = (j["choices"][0]["message"].get("content") or "").strip()
                usage = j.get("usage", {})
        except Exception as e:  # noqa: BLE001
            err = str(e)[:300]
        g = guard(text, rep, lang) if text else ["no output"]
        return {"label": a.label, "idx": i, "study": rep["study_id"], "category": rep["exam_category"],
                "baseline": rep.get("baseline", True), "lang": lang, "template": template_text(rep, lang),
                "text": text, "guard": g, "error": err, "latency_s": round(time.time() - t, 2), "usage": usage}

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs))
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n, n_ok = len(rows), sum(not r["guard"] for r in rows)
    errs = sum(bool(r["error"]) for r in rows)
    print(f"{a.label}: guard pass {n_ok}/{n}, request errors {errs}, wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
