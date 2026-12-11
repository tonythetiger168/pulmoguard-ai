"""
foundation_eval.py — 基礎模型實驗的評估（CPU）

  sybil ：Sybil-1.5 分數 vs 我們的 NLST 縱向研究 OOF 分數（single / current / longit），同一批掃描、
          1–6 年 AUC、bootstrap 95% CI、配對差（病人層級重抽）
  probe ：Pillar-0 結節特徵 → 邏輯迴歸線性探針，用和 LUNA25 現有模型完全相同的 5 個 fold
          （folds.csv），算 OOF AUC，再和現有 ResNet-18 / MedicalNet-18（以及 CT-FM，如果有）做 rank 平均

用法：
  python -m scripts.foundation_eval sybil --scores sybil_scores.csv --cohort cohort.csv --oof oof_predictions.csv.gz --out dir
  python -m scripts.foundation_eval probe --feats feats.npz --folds folds.csv --ref r18=oof.csv mn18=oof.csv [ctfm=oof.csv] --out dir
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def boot(y, preds: dict, groups, n=1000, seed=0, base=None):
    """病人層級 bootstrap：每個分數的 95% CI，以及（若給 base）對 base 的配對差 CI"""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups)
    ug = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in ug}
    res = {k: [] for k in preds}
    diff = {k: [] for k in preds if base and k != base}
    for _ in range(n):
        gs = rng.choice(ug, len(ug))
        i = np.concatenate([idx_by_g[g] for g in gs])
        if len(np.unique(y[i])) < 2:
            continue
        a = {k: roc_auc_score(y[i], np.asarray(p)[i]) for k, p in preds.items()}
        for k in preds:
            res[k].append(a[k])
        for k in diff:
            diff[k].append(a[k] - a[base])
    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]
    out = {k: {"auc": auc(y, p), "ci": ci(res[k])} for k, p in preds.items()}
    for k, v in diff.items():
        out[k][f"diff_vs_{base}"] = float(out[k]["auc"] - out[base]["auc"])
        out[k][f"diff_vs_{base}_ci"] = ci(v)
    return out


def rank(p):
    return rankdata(p) / len(p)


def run_sybil(a):
    s = pd.read_csv(a.scores, dtype={"SeriesInstanceUID": str})
    s = s[s.status == "ok"].drop_duplicates("SeriesInstanceUID", keep="last")
    c = pd.read_csv(a.cohort, dtype=str)[["SeriesInstanceUID", "PatientID", "exam"]]
    o = pd.read_csv(a.oof, dtype={"PatientID": str})
    o["exam"] = o.exam.astype(str)
    m = s.merge(c, on="SeriesInstanceUID").merge(o, on=["PatientID", "exam"])
    out = {"scans_scored": int(len(s)), "scans_matched": int(m.SeriesInstanceUID.nunique()),
           "patients": int(m.PatientID.nunique()), "horizons": {}}
    for h in range(1, 7):
        d = m[(m.horizon == h) & (m.y >= 0)]
        if d.y.nunique() < 2:
            continue
        preds = {"sybil15": d[f"logit_{h}y"].values, "single": d.single.values,
                 "current": d.current.values, "longit": d.longit.values}
        preds["sybil15+current"] = rank(preds["sybil15"]) + rank(preds["current"])
        r = boot(d.y.values, preds, d.PatientID.values, base="current")
        r["n"], r["events"] = int(len(d)), int(d.y.sum())
        r["exam0_only"] = {k: auc(d[d.exam == "0"].y, np.asarray(v)[(d.exam == "0").values]) for k, v in preds.items()}
        out["horizons"][f"{h}y"] = r
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "sybil15_summary.json", "w"), indent=2)
    m.to_csv(Path(a.out) / "sybil15_merged.csv.gz", index=False)
    for h, r in out["horizons"].items():
        print(h, f"n={r['n']} events={r['events']}",
              " | ".join(f"{k} {v['auc']:.3f}" for k, v in r.items() if isinstance(v, dict) and "auc" in v))


def probe_oof(X, y, folds, groups, Cs=(0.001, 0.01, 0.1, 1.0)):
    """外層 = 既有的 5 個 fold；內層用訓練 fold 再分 4 份（病人分組）選 C"""
    oof = np.zeros(len(y))
    chosen = []
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=k)
        best, best_c = -1, Cs[0]
        for C in Cs:
            sc = []
            for itr, iva in inner.split(X[tr], y[tr], groups[tr]):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                m.fit(X[tr][itr], y[tr][itr])
                sc.append(auc(y[tr][iva], m.predict_proba(X[tr][iva])[:, 1]))
            if np.nanmean(sc) > best:
                best, best_c = np.nanmean(sc), C
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=2000)).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        chosen.append(best_c)
    return oof, chosen


def run_probe(a):
    z = np.load(a.feats)
    ids = z["ids"].astype(str)
    f = pd.read_csv(a.folds, dtype={"AnnotationID": str, "group": str})
    pos = {k: i for i, k in enumerate(ids)}
    f = f[f.AnnotationID.isin(pos)].reset_index(drop=True)
    rows = np.array([pos[k] for k in f.AnnotationID])
    y, folds, groups = f.label.values.astype(int), f.fold.values.astype(int), f.group.values
    out = {"n_nodules": int(len(f)), "n_malignant": int(y.sum()), "probe": {}}
    preds = {}
    for name in ("centre", "context", "pooled", "centre+context+pooled"):
        X = np.concatenate([z[k][rows].astype(np.float32) for k in name.split("+")], 1)
        p, cs = probe_oof(X, y, folds, groups)
        preds[f"pillar0_{name}"] = p
        out["probe"][name] = {"auc": auc(y, p), "ap": float(average_precision_score(y, p)), "C_per_fold": cs}
        print(f"pillar0 {name}: OOF AUC {auc(y, p):.4f}", flush=True)
    for spec in a.ref:
        k, path = spec.split("=", 1)
        r = pd.read_csv(path, dtype={"AnnotationID": str}).set_index("AnnotationID")
        col = "prob_tta" if "prob_tta" in r and a.tta else "prob"
        preds[k] = r.loc[f.AnnotationID, col].values
    best = max((k for k in preds if k.startswith("pillar0_")), key=lambda k: auc(y, preds[k]))
    refs = [s.split("=", 1)[0] for s in a.ref]
    if {"r18", "mn18"} <= set(refs):
        preds["current_ens(r18+mn18)"] = rank(preds["r18"]) + rank(preds["mn18"])
        preds["r18+mn18+pillar0"] = preds["current_ens(r18+mn18)"] + rank(preds[best])
        if "ctfm" in refs:
            preds["r18+mn18+ctfm"] = preds["current_ens(r18+mn18)"] + rank(preds["ctfm"])
            preds["r18+mn18+ctfm+pillar0"] = preds["r18+mn18+ctfm"] + rank(preds[best])
    base = "current_ens(r18+mn18)" if "current_ens(r18+mn18)" in preds else None
    out["compare"] = boot(y, preds, groups, base=base)
    out["best_pillar0_features"] = best
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "probe_summary.json", "w"), indent=2)
    pd.DataFrame({"AnnotationID": f.AnnotationID, "label": y, "fold": folds,
                  **{k: v for k, v in preds.items()}}).to_csv(Path(a.out) / "probe_oof.csv", index=False)
    for k, v in out["compare"].items():
        print(f"{k:28s} AUC {v['auc']:.4f} CI {v['ci']}" + (f" diff {v.get(f'diff_vs_{base}'):+.4f} {v.get(f'diff_vs_{base}_ci')}" if base and k != base else ""))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sybil")
    s.add_argument("--scores", required=True)
    s.add_argument("--cohort", required=True)
    s.add_argument("--oof", required=True)
    s.add_argument("--out", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--feats", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--ref", nargs="*", default=[])
    p.add_argument("--tta", action="store_true", help="參考模型用 8 向翻轉平均的機率（有 prob_tta 欄時）")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    (run_sybil if a.mode == "sybil" else run_probe)(a)


if __name__ == "__main__":
    main()
