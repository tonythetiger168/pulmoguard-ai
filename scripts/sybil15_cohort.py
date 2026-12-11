"""
sybil15_cohort.py — 挑 Sybil-1.5 的公平比較世代：NLST 縱向研究（PR #10）裡、不在 LUNA25、且屬於
Sybil / Google（Ardila 2019）NLST 測試集的病人，取他們每一次篩檢的 CT。

為什麼要限定測試集：Sybil-1.5 用 NLST 訓練／驗證集微調，只有 Google 測試集的病人它沒看過。
我們自己的模型（LUNA25 惡性度 + 縱向風險）在這些病人上也沒看過答案（in_luna25 已排除），
而且 nlst_long 已經有每次檢查的 5-fold OOF 分數，所以兩邊可以在完全相同的掃描上比 1–6 年 AUC。

測試集名單：Ardila et al. Nat Med 2019 補充資料 41591_2019_447_MOESM5_ESM.xlsx（Sybil 的
create_nlst_metadata_json.py 用的同一份檔案）。病人 ID 欄位名稱不固定，自動找「看起來像 NLST pid」的欄位。

用法：
    python -m scripts.sybil15_cohort --google_xlsx test.xlsx --cohorts a.csv b.csv --out cohort.csv [--limit 20]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd


def google_test_pids(xlsx: str) -> set[str]:
    sheets = pd.read_excel(xlsx, sheet_name=None)
    best, best_n = None, 0
    for name, df in sheets.items():
        print(f"sheet {name!r}: {df.shape}, columns {list(df.columns)[:12]}")
        for c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce").dropna()
            n = int(((v >= 100000) & (v <= 220000) & (v == v.round())).sum())
            if n > best_n:
                best, best_n = (name, c), n
    if not best or best_n < 1000:
        raise SystemExit(f"could not find a NLST patient-id column in {xlsx}")
    name, col = best
    v = pd.to_numeric(sheets[name][col], errors="coerce").dropna().astype(int).astype(str)
    print(f"Google test split: sheet {name!r} column {col!r}, {v.nunique()} patients")
    return set(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--google_xlsx", required=True)
    ap.add_argument("--cohorts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="冒煙測試：只取前 N 次掃描（癌症與非癌各半）")
    a = ap.parse_args()

    test = google_test_pids(a.google_xlsx)
    c = pd.concat([pd.read_csv(p, dtype=str) for p in a.cohorts], ignore_index=True)
    c = c.drop_duplicates("SeriesInstanceUID")
    in_l25 = c.in_luna25.astype(str).str.lower().isin(["true", "1"])
    sel = c[~in_l25 & c.PatientID.isin(test)].copy()
    if a.limit:
        pos = sel[sel.event_6y == "1"].head(a.limit // 2)
        sel = pd.concat([pos, sel[sel.event_6y != "1"].head(a.limit - len(pos))])
    sel.to_csv(a.out, index=False)
    info = {"cohort_patients_not_in_luna25": int(c[~in_l25].PatientID.nunique()),
            "google_test_patients": len(test),
            "selected_patients": int(sel.PatientID.nunique()), "selected_scans": len(sel),
            "patients_with_cancer_6y": int(sel[sel.event_6y == "1"].PatientID.nunique())}
    json.dump(info, open(a.out.replace(".csv", "_info.json"), "w"), indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
