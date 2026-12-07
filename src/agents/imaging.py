"""
imaging.py — 智能體的「影像工具」：一份（或兩份，含前次）LDCT → 結節事實表

全部沿用已驗證過的管線程式碼，不另寫新模型：
  1) 前處理：DICOM 資料夾 / .nii(.gz) / .mhd → 1 mm 等向 .mhd（scripts.nlst_prepare 同一設定）
  2) 偵測：MONAI lung_nodule_ct_detection 預訓練 bundle（LUNA16 CPM 0.888）
  3) 分割：LIDC ROI nnU-Net（release lidc-nnunet-20261103_0855，val Dice 0.792）→ 體積、長短徑
  4) 惡性度：LUNA25 ResNet-18 5-fold 集成（release luna25-20261103_0849，NLST AUC 0.876）
  5) 有前次影像時：SimpleITK 仿射對位 + 結節一對一配對 → 增大量、體積倍增時間、新生結節
輸出的 tracks.csv 欄位與 scripts/nlst_longitudinal_tracks.py 相同，因此可直接交給 src.report.adapters.load_tracks。

8 GB 顯卡（RTX 4060）：各模型依序載入、用完釋放；LLM 在影像工具全部跑完之後才會被呼叫。
重量級套件（torch、monai、SimpleITK、nnunetv2）都在函式內才 import，CI 可以不裝。
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DET_MIN = 0.3     # 與 NLST 縱向管線相同：先留下較多候選，報告層再用 det_threshold 篩
TOP_K = 10
REG_METRIC_MAX = -0.5   # 對位 Mattes MI 低於此值（越負越好）才視為可比較，同 nlst_longitudinal_tracks

Log = Callable[[str, dict], None]


@dataclass
class ModelPaths:
    """模型檔位置。預設版面與 RunPod 腳本相同，可用 scripts/fetch_agent_models.sh 下載。"""
    bundle_dir: Path = Path("models/bundles")
    luna25_runs: Path = Path("models/luna25")      # fold*/best.pt
    seg_model: Path | None = Path("models/lidc_roi")  # plans.json、dataset.json、fold_0/checkpoint_final.pth

    @classmethod
    def from_root(cls, root: str | Path) -> ModelPaths:
        r = Path(root)
        return cls(r / "bundles", r / "luna25", r / "lidc_roi")


@dataclass
class ScanInput:
    path: Path
    exam_day: float = 0.0   # 相對第一次檢查的天數；前次 = 0，本次 = 間隔天數
    uid: str = ""
    meta: dict = field(default_factory=dict)


def prepare_scan(src: str | Path, out_dir: Path, uid: str) -> Path:
    """任何 SimpleITK 讀得到的 CT → 1 mm 等向、int16 的 .mhd（偵測器以 whether_raw_luna16 讀）。"""
    import SimpleITK as sitk

    from scripts.nlst_prepare import AIR_HU, convert_series

    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{uid}.mhd"
    src = Path(src)
    if src.is_dir():
        convert_series(str(src), str(dst))
        return dst
    img = sitk.Cast(sitk.ReadImage(str(src)), sitk.sitkFloat32)
    sp = np.array(img.GetSpacing())
    size = [int(round(n * s)) for n, s in zip(img.GetSize(), sp)]
    res = sitk.Resample(img, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), (1.0,) * 3,
                        img.GetDirection(), AIR_HU, sitk.sitkFloat32)
    res = sitk.Cast(sitk.Clamp(res, sitk.sitkFloat32, -1024, 3071), sitk.sitkInt16)
    sitk.WriteImage(res, str(dst), useCompression=True)
    return dst


def detections_with_size(items: list[dict]) -> pd.DataFrame:
    """MONAI 偵測結果（cccwhd 世界座標）→ 每個框一列，保留框大小供分割失敗時估計直徑。"""
    rows = []
    for it in items:
        uid = Path(it["image"]).name.removesuffix(".mhd")
        for b, s in zip(it["box"], it["label_scores"]):
            rows.append({"seriesuid": uid, "coordX": b[0], "coordY": b[1], "coordZ": b[2],
                         "box_mean_mm": (float(b[3]) + float(b[4])) / 2, "probability": float(s)})
    return pd.DataFrame(rows, columns=["seriesuid", "coordX", "coordY", "coordZ", "box_mean_mm", "probability"])


def fill_missing_diameters(rows: list[dict], dets: pd.DataFrame) -> list[dict]:
    """分割沒抓到結節（mean_d = 0）時，改用偵測框估直徑，並標註來源。"""
    for r in rows:
        r["size_source"] = "segmentation"
        if r.get("seg_voxels", 0) > 0 and r.get("mean_d", 0) > 0:
            continue
        d = dets.iloc[((dets.coordX - r["det_x"]) ** 2 + (dets.coordY - r["det_y"]) ** 2
                       + (dets.coordZ - r["det_z"]) ** 2).to_numpy().argmin()]
        r["mean_d"] = r["long_d"] = r["short_d"] = float(d.box_mean_mm)
        r["volume"] = float("nan")
        r["size_source"] = "detector_box"
    return rows


def tracks_from_rows(rows: pd.DataFrame, transform_row: dict | None) -> pd.DataFrame:
    """逐次掃描的結節列 → 與 tracks.csv 相同欄位（含 comparable）。"""
    from src.eval.nodule_growth import build_tracks

    df = rows.rename(columns={"PatientID": "patient_id"}).copy()
    tfs = {}
    comparable = False
    if transform_row is not None:
        from scripts.nlst_longitudinal_extract import apply_affine

        comparable = transform_row["metric"] <= REG_METRIC_MAX
        if comparable:
            pid = df.patient_id.iloc[0]
            tfs[(pid, 0, 1)] = lambda p, r=transform_row: apply_affine(r, p)
    t = build_tracks(df, tfs or None).rename(columns={"patient_id": "PatientID"})
    t["comparable"] = (t.exam > 0) & comparable
    if (t.exam > 0).any():  # 新生結節也要有間隔天數（報告寫「前次檢查 N 天前未見」）
        gap = t.loc[t.exam > 0, "exam_day"].max() - t.loc[t.exam == 0, "exam_day"].max()
        t.loc[(t.exam > 0) & t.days_since_prior.isna(), "days_since_prior"] = gap
    if not comparable:   # 對位不可信 → 不判定新生/增大，報告會寫「無法與前次影像對位」
        t.loc[t.exam > 0, ["is_new", "lungrads_growth"]] = False
    return t


class ImagingPipeline:
    """一個病例的影像工具。每個步驟都呼叫 log(step, info)，讓智能體記錄可追溯的工具軌跡。"""

    def __init__(self, models: ModelPaths, work_dir: Path, device: str | None = None, log: Log | None = None):
        self.models = models
        self.work = Path(work_dir)
        self.device = device
        self.log = log or (lambda step, info: None)

    def _device(self):
        import torch

        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @staticmethod
    def _free():
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def run(self, current: ScanInput, prior: ScanInput | None = None) -> Path:
        """回傳 tracks.csv 路徑（本次 exam=1、前次 exam=0；沒有前次時只有 exam=0）。"""
        from scripts.eval_monai_detector import BUNDLE, fetch_bundle
        from scripts.nlst_validate import detect_all

        scans = [prior, current] if prior is not None else [current]
        mhd_dir = self.work / "scans"
        for k, s in enumerate(scans):
            s.uid = s.uid or ("prior" if (prior is not None and k == 0) else "current")
            t0 = time.time()
            s.meta["mhd"] = str(prepare_scan(s.path, mhd_dir, s.uid))
            self.log("prepare_scan", {"uid": s.uid, "source": str(s.path), "seconds": round(time.time() - t0, 1)})

        bundle_root = self.models.bundle_dir.resolve() / BUNDLE
        fetch_bundle(bundle_root)
        t0 = time.time()
        failed: list[str] = []
        items = detect_all(bundle_root, mhd_dir.resolve(), self.work.resolve(), [s.uid for s in scans], failed)
        (self.work / "detections.json").write_text(json.dumps({"validation": items}))
        if failed:
            raise RuntimeError(f"detector failed on {failed}")
        dets = detections_with_size(items)
        self.log("detect_nodules", {"model": "MONAI lung_nodule_ct_detection", "seconds": round(time.time() - t0, 1),
                                    "candidates": {s.uid: int((dets.seriesuid == s.uid).sum()) for s in scans}})
        self._free()

        transform_row = None
        if prior is not None:
            from scripts.nlst_longitudinal_extract import register_prior_to_current

            t0 = time.time()
            transform_row = register_prior_to_current(Path(prior.meta["mhd"]), Path(current.meta["mhd"]))
            self.log("register_prior", {"metric": round(transform_row["metric"], 3),
                                        "usable": transform_row["metric"] <= REG_METRIC_MAX,
                                        "seconds": round(time.time() - t0, 1)})

        rows = self._features(scans, dets)
        tracks = tracks_from_rows(rows, transform_row)
        if prior is None:
            tracks["comparable"] = False
        out = self.work / "tracks.csv"
        tracks.to_csv(out, index=False)
        return out

    def _features(self, scans: list[ScanInput], dets: pd.DataFrame) -> pd.DataFrame:
        from scripts import nlst_longitudinal_extract as nle

        nle.DET_MIN, nle.TOP_K = DET_MIN, TOP_K
        device = self._device()
        seg = None
        if self.models.seg_model is not None and (self.models.seg_model / "fold_0").exists():
            seg = nle.Segmenter(str(self.models.seg_model), device)
        models = nle.load_luna25(str(self.models.luna25_runs), device)
        all_rows = []
        for exam, s in enumerate(scans):
            d = dets[dets.seriesuid == s.uid]
            t0 = time.time()
            rows, _ = nle.process_scan(Path(s.meta["mhd"]), d, seg, models, device)
            rows = fill_missing_diameters(rows, d) if len(d) else rows
            for r in rows:
                r.update({"PatientID": "case", "exam": exam, "exam_day": s.exam_day, "SeriesInstanceUID": s.uid})
            all_rows += rows
            self.log("segment_and_score", {
                "uid": s.uid, "nodules": len(rows), "seconds": round(time.time() - t0, 1),
                "segmentation": "LIDC ROI nnU-Net fold 0" if seg is not None else "not available (detector box size)",
                "malignancy": f"LUNA25 ResNet-18 x{len(models)} folds"})
        del seg, models
        self._free()
        cols = ["PatientID", "SeriesInstanceUID", "exam", "exam_day", "x", "y", "z", "long_d", "short_d", "mean_d",
                "volume", "det_prob", "malignancy", "size_source", "seg_voxels"]
        return pd.DataFrame(all_rows, columns=cols)
