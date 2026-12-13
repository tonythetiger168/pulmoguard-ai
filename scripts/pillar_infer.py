"""
pillar_infer.py — 在 YalaLab/pillar-finetune 的環境裡跑 Pillar-0 系列模型（不經過它的訓練框架）

兩種模式（從 pillar-finetune 的 repo 根目錄執行，需要 HF_TOKEN 且已同意 YalaLab 的 gated 條款）：

  sybil  ：Sybil-1.5（Pillar-0 微調，3 個 seed 平均）預測 1–6 年肺癌風險
           python <pg>/scripts/pillar_infer.py sybil --cohort cohort.csv --mhd_dir mhd --ckpt_dir ckpt --out scores.csv
  nodule ：Pillar-0 ChestCT 骨幹，以結節為中心取 256³（1.25 mm）的特徵，給 LUNA25 惡性度線性探針用
           python <pg>/scripts/pillar_infer.py nodule --csv LUNA25.csv --mhd_dir mhd --out feats.npz

前處理照 rad-vision-engine（RAVE）的 chest CT 設定重做一次，只是不經過 HEVC 影片：
  1.25 mm 等向性（nlst_prepare --spacing 1.25 產生的 .mhd）→ HU 夾在 −1024..3071、量化成 4 HU 一階（模擬 10-bit 影片）
  sybil ：取中間 256 張、平面置中裁成 256×256（不足補體積最小值）、深度不足時對稱補 0（與 CSVDataset 相同）
  nodule：以結節世界座標為中心裁 256³，界外補 −1024
輸入再套 lung / mediastinum / bone 三個窗（rve.apply_windowing），與 pillar 的 Classifier.batch_windowing 相同。
mhd_dir 底下出現 PREPARE_DONE 前會一直等新的 .mhd（可以和下載轉檔同時跑）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())   # pillar-finetune repo 根目錄

SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def quantize(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr.astype(np.float32), -1024, 3071)
    return np.round((a + 1024) / 4) * 4 - 1024


def rave_volume(arr: np.ndarray) -> np.ndarray:
    """(Z, Y, X) HU → 與 RAVE ct_chest + CSVDataset 相同的 256³"""
    z = arr.shape[0]
    if z > SIZE:
        s = (z - SIZE) // 2
        arr = arr[s:s + SIZE]
    pad_val = float(arr.min())
    for ax in (1, 2):
        n = arr.shape[ax]
        if n > SIZE:
            s = (n - SIZE) // 2
            arr = np.take(arr, range(s, s + SIZE), axis=ax)
        elif n < SIZE:
            p = [(0, 0)] * 3
            p[ax] = ((SIZE - n) // 2, SIZE - n - (SIZE - n) // 2)
            arr = np.pad(arr, p, constant_values=pad_val)
    z = arr.shape[0]
    if z < SIZE:
        arr = np.pad(arr, (((SIZE - z) // 2, SIZE - z - (SIZE - z) // 2), (0, 0), (0, 0)), constant_values=0)
    return arr


def centred_crop(arr: np.ndarray, centre_zyx, fill: float = -1024.0) -> np.ndarray:
    out = np.full((SIZE,) * 3, fill, dtype=np.float32)
    lo = [int(round(c)) - SIZE // 2 for c in centre_zyx]
    src = tuple(slice(max(0, a), min(n, a + SIZE)) for a, n in zip(lo, arr.shape))
    dst = tuple(slice(s.start - a, s.stop - a) for s, a in zip(src, lo))
    out[dst] = arr[src]
    return out


def windowed(vol: np.ndarray) -> torch.Tensor:
    import rve
    x = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None].to(DEVICE)   # (1, D, H, W)
    return torch.stack([rve.apply_windowing(x, w, "CT") for w in rve.get_available_windows("CT")], 1)


def make_batch(x: torch.Tensor) -> dict:
    return {"x": x, "anatomy": ["chest_ct"], "mask": torch.zeros((1, 1, *x.shape[2:]), dtype=torch.bool, device=DEVICE)}


def wait_for(mhd_dir: Path, uids: list[str], poll: int = 20):
    """依序產生已轉好的 series；PREPARE_DONE 出現後還沒轉好的就跳過"""
    pending = list(dict.fromkeys(uids))
    while pending:
        done_flag = (mhd_dir / "PREPARE_DONE").exists()
        ready = [u for u in pending if (mhd_dir / f"{u}.mhd").exists() and (mhd_dir / f"{u}.zraw").exists()]
        for u in ready:
            yield u, mhd_dir / f"{u}.mhd"
            pending.remove(u)
        if done_flag:
            for u in pending:
                yield u, None
            return
        if not ready:
            time.sleep(poll)


def load_cfg():
    from pillar.utils.parsing import load_config
    return load_config("configs/csv_dataset.yaml")


def run_sybil(a):
    import SimpleITK as sitk
    from pillar import models
    cfg = load_cfg()
    nets = []
    for seed in range(3):
        net = models.__dict__[cfg.model.type](args=cfg, **dict(cfg.model.kwargs))
        ck = torch.load(Path(a.ckpt_dir) / f"seed{seed}" / "epoch=2.ckpt", map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        sd = {k.removeprefix("module.").removeprefix("model."): v for k, v in sd.items()}
        missing, unexpected = net.load_state_dict(sd, strict=False)
        print(f"seed{seed}: {len(sd)} tensors, missing {len(missing)} {missing[:3]}, unexpected {len(unexpected)} {unexpected[:3]}", flush=True)
        if len(missing) > 5:
            raise SystemExit(f"Sybil-1.5 checkpoint seed{seed} does not match the model ({len(missing)} missing)")
        nets.append(net.eval().to(DEVICE))
    cohort = pd.read_csv(a.cohort, dtype=str)
    out = Path(a.out)
    done = set(pd.read_csv(out, dtype=str).SeriesInstanceUID) if out.exists() else set()
    t0, n = time.time(), 0
    for uid, path in wait_for(Path(a.mhd_dir), [u for u in cohort.SeriesInstanceUID if u not in done]):
        row = {"SeriesInstanceUID": uid}
        if path is None:
            row["status"] = "missing"
        else:
            try:
                arr = quantize(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
                x = windowed(rave_volume(arr))
                logits = []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                    for net in nets:
                        logits.append(net(x, batch=make_batch(x), split="test")["survival"].float().cpu().numpy()[0])
                lg = np.stack(logits)
                row.update({"status": "ok", **{f"logit_{h + 1}y": float(lg[:, h].mean()) for h in range(lg.shape[1])},
                            **{f"seed{s}_{h + 1}y": float(lg[s, h]) for s in range(len(lg)) for h in range(lg.shape[1])}})
                if a.delete_mhd:
                    path.unlink(missing_ok=True)
                    path.with_suffix(".zraw").unlink(missing_ok=True)
            except Exception as e:   # 一張壞掉不要拖垮整批
                row.update({"status": "error", "error": f"{type(e).__name__}: {e}"[:300]})
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        n += 1
        if n % 25 == 0 or n < 4:
            print(f"sybil: {n} scans, {(time.time() - t0) / n:.1f} s/scan, last {row['status']}", flush=True)
    print(f"sybil done: {n} scans in {(time.time() - t0) / 60:.1f} min", flush=True)


def run_nodule(a):
    import SimpleITK as sitk
    from pillar.models.backbones.mmatlas import MultimodalAtlas
    cfg = load_cfg()
    bb = MultimodalAtlas(cfg, device=DEVICE, model_repo_id=a.repo, model_revision="main", pretrained=True).eval()
    df = pd.read_csv(a.csv)
    df["AnnotationID"] = df.AnnotationID.astype(str)
    if a.limit_series:
        keep = df.SeriesInstanceUID.drop_duplicates().head(a.limit_series)
        df = df[df.SeriesInstanceUID.isin(keep)]
    out = Path(a.out)
    part = out.with_suffix(".parts")
    part.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in part.glob("*.npz")}
    todo = df[~df.SeriesInstanceUID.isin(done)]
    t0, n, shapes_logged = time.time(), 0, False
    for uid, path in wait_for(Path(a.mhd_dir), todo.SeriesInstanceUID.drop_duplicates().tolist()):
        if path is None:
            continue
        try:
            img = sitk.ReadImage(str(path))
            if a.resample:   # 例如 nlst_validate 的 1 mm .mhd → Pillar-0 的 1.25 mm
                sp = a.resample
                size = [int(round(n * s / sp)) for n, s in zip(img.GetSize(), img.GetSpacing())]
                img = sitk.Resample(img, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), (sp,) * 3,
                                    img.GetDirection(), -1024, img.GetPixelID())
            arr = quantize(sitk.GetArrayFromImage(img))
            ids, centre, pooled, ctx = [], [], [], []
            for r in todo[todo.SeriesInstanceUID == uid].itertuples():
                i, j, k = img.TransformPhysicalPointToContinuousIndex((float(r.CoordX), float(r.CoordY), float(r.CoordZ)))
                x = windowed(centred_crop(arr, (k, j, i)))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                    o = bb(x, batch=make_batch(x))
                act = o["activ"].float()   # (1, C, r0, r1, r2)，r = 256 / patch，中心 = 結節
                c = [s // 2 for s in act.shape[2:]]
                if not shapes_logged:
                    print(f"activ {tuple(act.shape)} pooled {tuple(o['pooled'].shape)}", flush=True)
                    shapes_logged = True
                centre.append(act[0, :, c[0] - 1:c[0] + 1, c[1] - 1:c[1] + 1, c[2] - 1:c[2] + 1].mean((1, 2, 3)).cpu().numpy())
                ctx.append(act[0, :, c[0] - 3:c[0] + 3, c[1] - 3:c[1] + 3, c[2] - 3:c[2] + 3].mean((1, 2, 3)).cpu().numpy())
                pooled.append(o["pooled"].float()[0].cpu().numpy())
                ids.append(r.AnnotationID)
            np.savez(part / f"{uid}.npz", ids=np.array(ids), centre=np.stack(centre).astype(np.float16),
                     context=np.stack(ctx).astype(np.float16), pooled=np.stack(pooled).astype(np.float16))
            if a.delete_mhd:
                path.unlink(missing_ok=True)
                path.with_suffix(".zraw").unlink(missing_ok=True)
        except Exception as e:
            print(f"  nodule features failed for {uid}: {type(e).__name__}: {e}"[:300], flush=True)
        n += 1
        if n % 50 == 0 or n < 4:
            print(f"nodule: {n} series, {(time.time() - t0) / n:.1f} s/series", flush=True)
    merged = {"ids": [], "centre": [], "context": [], "pooled": []}
    for p in sorted(part.glob("*.npz")):
        z = np.load(p)
        for k in merged:
            merged[k].append(z[k])
    if merged["ids"]:
        np.savez_compressed(out, **{k: np.concatenate(v) for k, v in merged.items()})
        print(f"nodule features: {sum(len(v) for v in merged['ids'])} nodules -> {out}", flush=True)
    json.dump({"series": n, "minutes": round((time.time() - t0) / 60, 1)}, open(out.with_suffix(".json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sybil")
    s.add_argument("--cohort", required=True)
    s.add_argument("--mhd_dir", required=True)
    s.add_argument("--ckpt_dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--delete_mhd", action="store_true")
    n = sub.add_parser("nodule")
    n.add_argument("--csv", required=True)
    n.add_argument("--mhd_dir", required=True)
    n.add_argument("--out", required=True)
    n.add_argument("--repo", default="YalaLab/Pillar0-ChestCT")
    n.add_argument("--limit_series", type=int, default=0)
    n.add_argument("--delete_mhd", action="store_true")
    n.add_argument("--resample", type=float, default=0.0, help="先重取樣成這個等向性間距（mm）；0 = 不重取樣")
    a = ap.parse_args()
    (run_sybil if a.mode == "sybil" else run_nodule)(a)


if __name__ == "__main__":
    main()
