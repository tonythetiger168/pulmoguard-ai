"""
nlst_foundation_validate.py — 把 CT-FM 與 Pillar-0 加進 NLST 病人層級驗證（PR #13 的 564 位 LUNA25 沒看過的病人）

重用 PR #13 已經存好的偵測候選與 ResNet-18 / MedicalNet-18 分數（candidate_scores.csv），只補算新模型：
  ctfm   ：CT-FM 5 個 fold 模型，同一個 50 mm / 64³ patch（與 nlst_validate 相同取法），8 向翻轉平均
  pillar0：pillar_infer.py nodule 模式抽出的候選特徵 → 以全部 LUNA25 結節特徵訓練的邏輯迴歸（C 取交叉驗證選出的值）
病人分數 = 候選最大值；集成 = 各模型病人分數的 rank 平均（與 PR #13 的 ensemble_rank 相同）。

子命令：
  candidates：把候選轉成 pillar_infer 吃的 CSV（AnnotationID / SeriesInstanceUID / CoordX..Z）
  ctfm      ：算 CT-FM 候選分數
  evaluate  ：Pillar-0 探針打分 + 病人層級 AUC、bootstrap 95% CI、對現有 2 模型集成的配對差
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cand_ids(c: pd.DataFrame) -> pd.Series:
    return c.seriesuid.astype(str) + "_" + c.groupby("seriesuid").cumcount().astype(str)


def cmd_candidates(a):
    c = pd.read_csv(a.candidates, dtype={"seriesuid": str, "PatientID": str})
    out = pd.DataFrame({"AnnotationID": cand_ids(c), "SeriesInstanceUID": c.seriesuid,
                        "CoordX": c.coordX, "CoordY": c.coordY, "CoordZ": c.coordZ})
    out.to_csv(a.out, index=False)
    print(f"{len(out)} candidates on {out.SeriesInstanceUID.nunique()} scans -> {a.out}")


def cmd_ctfm(a):
    import SimpleITK as sitk
    import torch

    from scripts.nlst_validate import extract_block
    from scripts.train_luna25 import DEVICE, FLIPS, CTFMClassifier
    from src.datasets.luna25 import hu_scale, resample_patch

    models = []
    for p in sorted(glob.glob(f"{a.runs}/fold*/best.pt")):
        m = CTFMClassifier(pretrained=False)
        m.load_state_dict({k: v.float() for k, v in torch.load(p, map_location="cpu").items()})
        models.append(m.to(DEVICE).eval())
    print(f"loaded {len(models)} CT-FM fold models")
    c = pd.read_csv(a.candidates, dtype={"seriesuid": str, "PatientID": str})
    c["AnnotationID"] = cand_ids(c)
    scores = {}
    for uid, g in c.groupby("seriesuid"):
        mhd = Path(a.mhd_dir) / f"{uid}.mhd"
        if not mhd.exists():
            print(f"missing {mhd}")
            continue
        img = sitk.ReadImage(str(mhd))
        arr = sitk.GetArrayFromImage(img)
        sp = np.array(img.GetSpacing())[::-1]
        patches = []
        for r in g.itertuples():
            idx = img.TransformPhysicalPointToContinuousIndex((float(r.coordX), float(r.coordY), float(r.coordZ)))
            patches.append(hu_scale(resample_patch(extract_block(arr, np.array(idx)[::-1]), sp, 64, 50.0)))
        x = torch.from_numpy(np.stack(patches)[:, None]).float().to(DEVICE)
        with torch.no_grad():
            p = np.mean([[torch.sigmoid(m(torch.flip(x, f) if f else x).squeeze(1).float()).cpu().numpy()
                          for f in FLIPS] for m in models], axis=(0, 1))
        scores.update(dict(zip(g.AnnotationID, p)))
    c["ctfm"] = c.AnnotationID.map(scores)
    c.to_csv(a.out, index=False)
    print(f"CT-FM scored {c.ctfm.notna().sum()} / {len(c)} candidates -> {a.out}")


def auc_ci(y, p, groups=None, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    s = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            s.append(roc_auc_score(y[i], p[i]))
    return float(roc_auc_score(y, p)), [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def paired_diff(y, p1, p0, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y, p1, p0 = map(np.asarray, (y, p1, p0))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    return float(roc_auc_score(y, p1) - roc_auc_score(y, p0)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def cmd_evaluate(a):
    from scipy.stats import rankdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    keys = ("centre", "context", "pooled")
    # 1) Pillar-0 探針：用全部 LUNA25 結節訓練
    z = np.load(a.luna25_feats)
    f = pd.read_csv(a.luna25_folds, dtype={"AnnotationID": str})
    pos = {k: i for i, k in enumerate(z["ids"].astype(str))}
    f = f[f.AnnotationID.isin(pos)]
    rows = [pos[k] for k in f.AnnotationID]
    X = np.concatenate([z[k][rows].astype(np.float32) for k in keys], 1)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=3000)).fit(X, f.label.values)
    zc = np.load(a.cand_feats)
    cid = zc["ids"].astype(str)
    pp = probe.predict_proba(np.concatenate([zc[k].astype(np.float32) for k in keys], 1))[:, 1]

    c = pd.read_csv(a.candidates, dtype={"seriesuid": str, "PatientID": str})
    c["AnnotationID"] = cand_ids(c)
    c["pillar0"] = c.AnnotationID.map(dict(zip(cid, pp)))
    c.to_csv(Path(a.out) / "candidate_scores_foundation.csv", index=False)
    pt = pd.read_csv(a.patients, dtype={"PatientID": str, "SeriesInstanceUID": str})
    cols = {"r18": "malignancy", "mn18": "malignancy2", "ctfm": "ctfm", "pillar0": "pillar0"}
    for name, col in cols.items():
        mx = c.groupby("seriesuid")[col].max()
        pt[name] = pt.SeriesInstanceUID.map(mx).fillna(0.0)
    r = {k: rankdata(pt[k]) / len(pt) for k in cols}
    pt["ens2"] = r["r18"] + r["mn18"]
    pt["ens2+ctfm"] = pt.ens2 + r["ctfm"]
    pt["ens2+pillar0"] = pt.ens2 + r["pillar0"]
    pt["ens4"] = pt.ens2 + r["ctfm"] + r["pillar0"]
    y = pt.label.values
    out = {"n": int(len(pt)), "n_pos": int(y.sum()),
           "missing_candidate_scores": {k: int(c[v].isna().sum()) for k, v in cols.items()},
           "pillar_probe_C": a.C, "models": {}}
    for k in ["r18", "mn18", "ctfm", "pillar0", "ens2", "ens2+ctfm", "ens2+pillar0", "ens4"]:
        auc, ci = auc_ci(y, pt[k])
        out["models"][k] = {"auc": auc, "auc_95ci": ci, "ap": float(average_precision_score(y, pt[k]))}
        if k != "ens2":
            d, dci = paired_diff(y, pt[k], pt.ens2)
            out["models"][k].update({"diff_vs_ens2": d, "diff_vs_ens2_95ci": dci})
        print(f"{k:14s} AUC {auc:.4f} {np.round(ci, 3)} AP {out['models'][k]['ap']:.3f}"
              + (f" diff {out['models'][k]['diff_vs_ens2']:+.4f} {np.round(out['models'][k]['diff_vs_ens2_95ci'], 3)}" if k != "ens2" else ""))
    pt.to_csv(Path(a.out) / "patient_scores_foundation.csv", index=False)
    json.dump(out, open(Path(a.out) / "summary_foundation.json", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("candidates")
    s.add_argument("--candidates", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("ctfm")
    s.add_argument("--candidates", required=True)
    s.add_argument("--mhd_dir", required=True)
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("evaluate")
    s.add_argument("--candidates", required=True, help="ctfm 子命令輸出的 CSV（含 malignancy / malignancy2 / ctfm）")
    s.add_argument("--patients", required=True, help="PR #13 的 patient_scores.csv")
    s.add_argument("--cand_feats", required=True)
    s.add_argument("--luna25_feats", required=True)
    s.add_argument("--luna25_folds", required=True)
    s.add_argument("--C", type=float, default=0.001)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if getattr(a, "out", None) and a.cmd == "evaluate":
        Path(a.out).mkdir(parents=True, exist_ok=True)
    {"candidates": cmd_candidates, "ctfm": cmd_ctfm, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
