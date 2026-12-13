"""
make_demo_video.py — 把智能體一次真實分析的結果做成示範動畫（Demo.mp4 + Demo.gif）

輸入是 `scripts.pulmoguard_agent analyze` 的輸出資料夾（scans/current.mhd、detections.json、tracks.csv、
report.json），動畫裡每個框、輪廓、數字都來自那次真實推論，不另外畫假的結果。
分割輪廓：用同一個 LIDC ROI nnU-Net、同一個 64 mm 裁切重算一次遮罩（只為了畫圖，CPU 數秒）。

    python -m scripts.pulmoguard_agent analyze --scan <LIDC DICOM 資料夾> --out runs/agent/demo
    python -m scripts.make_demo_video --case runs/agent/demo --out docs/demo \
        --source "LIDC-IDRI-0001 (TCIA / NCI IDC, CC BY 3.0)"

需要 ffmpeg。研究示範用，不可用於臨床。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 12
W, H = 1280, 720
BG = "#0b1220"
PANEL = "#121c2e"
FG = "#e6edf6"
MUTED = "#8b9bb4"
ACCENT = "#38bdf8"     # 偵測框
CONTOUR = "#facc15"    # 分割輪廓
WARN = "#f87171"
OK = "#4ade80"
CAT_COLOR = {"1": OK, "2": OK, "3": "#facc15", "4A": "#fb923c", "4B": WARN, "4X": WARN}
STEPS = [("前處理", "Resample to 1 mm isotropic"),
         ("偵測", "MONAI RetinaNet detector (LUNA16 CPM 0.888)"),
         ("分割", "LIDC ROI nnU-Net (val Dice 0.79)"),
         ("惡性度", "LUNA25 ResNet-18 x5 (NLST AUC 0.876)"),
         ("分級", "Lung-RADS v2022 rule engine")]


def window(a: np.ndarray, level: float = -600, width: float = 1500) -> np.ndarray:
    return np.clip((a - (level - width / 2)) / width, 0, 1)


def load_case(case: Path):
    import SimpleITK as sitk

    img = sitk.ReadImage(str(case / "scans" / "current.mhd"))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)   # z, y, x（1 mm 等向）
    origin = np.array(img.GetOrigin())
    det = json.loads((case / "detections.json").read_text())["validation"][0]
    boxes = [(np.array(b, float), float(s)) for b, s in zip(det["box"], det["label_scores"])]
    tracks = pd.read_csv(case / "tracks.csv")
    report = json.loads((case / "report.json").read_text())
    return img, arr, origin, boxes, tracks, report


def world_to_idx(origin: np.ndarray, p) -> np.ndarray:
    """世界座標 (x, y, z) mm → 陣列索引 (z, y, x)；前處理後方向為單位矩陣、間距 1 mm。"""
    return (np.asarray(p, float) - origin)[::-1]


def nodule_masks(arr: np.ndarray, origin: np.ndarray, kept: list, seg_model: Path | None) -> np.ndarray:
    """對保留的結節重跑一次 ROI 分割（與管線相同的裁切與後處理），貼回整個體積。"""
    full = np.zeros(arr.shape, bool)
    if seg_model is None or not (seg_model / "fold_0").exists():
        return full
    import torch

    from scripts.nlst_longitudinal_extract import ROI, Segmenter, central_component, crop_cube

    seg = Segmenter(str(seg_model), torch.device("cpu"))
    for b, _ in kept:
        c = world_to_idx(origin, b[:3])
        m = central_component(seg(crop_cube(arr, c)))
        lo = [int(round(v - ROI / 2)) for v in c]
        for z, y, x in np.argwhere(m):
            zz, yy, xx = z + lo[0], y + lo[1], x + lo[2]
            if 0 <= zz < arr.shape[0] and 0 <= yy < arr.shape[1] and 0 <= xx < arr.shape[2]:
                full[zz, yy, xx] = True
    return full


class Renderer:
    def __init__(self, arr, origin, boxes, tracks, report, masks, det_threshold, source):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        for f in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",):
            if Path(f).exists():
                font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
        self.plt = plt
        self.arr, self.origin, self.boxes, self.tracks, self.report = arr, origin, boxes, tracks, report
        self.masks, self.thr, self.source = masks, det_threshold, source
        self.kept = [(b, s) for b, s in boxes if s >= det_threshold]
        self.cands = [(b, s) for b, s in boxes if 0.02 <= s < det_threshold]
        self.n_cand = len(boxes)

    # ---------- 共用元件 ----------
    def _fig(self):
        fig = self.plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        fig.text(0.02, 0.955, "PulmoGuard AI", color=FG, fontsize=20, weight="bold", va="center")
        fig.text(0.175, 0.955, "低劑量電腦斷層 (LDCT) 肺結節自動偵測流程 · Lung nodule detection demo",
                 color=MUTED, fontsize=12, va="center")
        fig.text(0.98, 0.955, "Research demo · not for clinical use", color=WARN, fontsize=11, ha="right",
                 va="center", bbox=dict(boxstyle="round,pad=0.35", fc="#2a1215", ec=WARN, lw=1))
        fig.text(0.02, 0.022, f"Data: {self.source}  ·  de-identified public scan", color=MUTED, fontsize=9)
        fig.text(0.98, 0.022, "github.com/tonythetiger168/pulmoguard-ai", color=MUTED, fontsize=9, ha="right")
        return fig

    def _steps(self, fig, active: int, done: int, extra: dict | None = None):
        ax = fig.add_axes([0.655, 0.47, 0.325, 0.43], facecolor=PANEL)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#22304a")
        ax.text(0.04, 0.93, "AI 流程 Pipeline", color=FG, fontsize=13, weight="bold", va="center")
        extra = extra or {}
        for i, (zh, en) in enumerate(STEPS):
            y = 0.78 - i * 0.165
            if i < done:
                mark, col = "✓", OK
            elif i == active:
                mark, col = "▶", ACCENT
            else:
                mark, col = "○", MUTED
            ax.text(0.05, y, mark, color=col, fontsize=14, va="center", weight="bold")
            ax.text(0.13, y + 0.025, f"{i + 1}. {zh}", color=FG if i <= max(active, done - 1) else MUTED,
                    fontsize=12, va="center", weight="bold")
            ax.text(0.13, y - 0.045, extra.get(i, en), color=MUTED, fontsize=9, va="center")

    def _scout(self, fig, k: int):
        """右下：冠狀切面縮圖，標出目前的軸切面位置與結節位置。"""
        ax = fig.add_axes([0.655, 0.07, 0.325, 0.36], facecolor="black")
        j = int(round(world_to_idx(self.origin, self.kept[0][0][:3])[1])) if self.kept else self.arr.shape[1] // 2
        cor = window(self.arr[:, j, :])[::-1]
        ax.imshow(cor, cmap="gray", aspect="auto", interpolation="bilinear")
        ax.axhline(self.arr.shape[0] - 1 - k, color=ACCENT, lw=1.2)
        for b, _s in self.kept:
            z, _, x = world_to_idx(self.origin, b[:3])
            ax.add_patch(self.plt.Circle((x, self.arr.shape[0] - 1 - z), 9, fill=False, ec=WARN, lw=1.5))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title("冠狀面定位 Coronal scout", color=MUTED, fontsize=10, loc="left", pad=4)
        for s in ax.spines.values():
            s.set_color("#22304a")

    def _axial(self, fig, k: int, show_cands=True, show_contour=False, zoom=False):
        import matplotlib.patches as mp

        ax = fig.add_axes([0.02, 0.07, 0.48, 0.835], facecolor="black")
        ax.imshow(window(self.arr[k]), cmap="gray", interpolation="bilinear")
        z_mm = self.origin[2] + k
        for b, s in (self.cands if show_cands else []):
            zc, yc, xc = world_to_idx(self.origin, b[:3])
            if abs(k - zc) <= b[5] / 2:
                ax.add_patch(mp.Rectangle((xc - b[3] / 2, yc - b[4] / 2), b[3], b[4], fill=False, ec=MUTED,
                                          lw=1, ls="--"))
                ax.text(xc + b[3] / 2 + 3, yc, f"{s:.2f} < {self.thr:.1f}", color=MUTED, fontsize=8, va="center")
        hit = False
        for n, (b, s) in enumerate(self.kept, 1):
            zc, yc, xc = world_to_idx(self.origin, b[:3])
            if abs(k - zc) <= b[5] / 2 + 1:
                hit = True
                pad = 4
                ax.add_patch(mp.Rectangle((xc - b[3] / 2 - pad, yc - b[4] / 2 - pad), b[3] + 2 * pad,
                                          b[4] + 2 * pad, fill=False, ec=ACCENT, lw=2))
                ax.text(xc - b[3] / 2 - pad, yc - b[4] / 2 - pad - 4, f"Nodule {n} · det {s:.2f}", color=ACCENT,
                        fontsize=10, weight="bold", va="bottom")
        if show_contour and self.masks[k].any():
            ax.contour(self.masks[k].astype(float), levels=[0.5], colors=[CONTOUR], linewidths=1.6)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#22304a")
        ax.text(6, 12, f"Axial  z = {z_mm:+.0f} mm   slice {self.arr.shape[0] - k}/{self.arr.shape[0]}",
                color=FG, fontsize=10, va="top", bbox=dict(fc="black", ec="none", alpha=0.6))
        ax.text(6, self.arr.shape[1] - 8, "Lung window W1500 / L-600   R ⟷ L (radiological)", color=MUTED,
                fontsize=8, va="bottom", bbox=dict(fc="black", ec="none", alpha=0.6))
        if zoom and self.kept:
            b, _ = self.kept[0]
            zc, yc, xc = world_to_idx(self.origin, b[:3])
            r = 32
            ins = fig.add_axes([0.505, 0.47, 0.14, 0.249], facecolor="black")
            y0, x0 = int(yc - r), int(xc - r)
            ins.imshow(window(self.arr[k, y0:y0 + 2 * r, x0:x0 + 2 * r]), cmap="gray", interpolation="bilinear")
            if show_contour:
                ins.contour(self.masks[k, y0:y0 + 2 * r, x0:x0 + 2 * r].astype(float), levels=[0.5],
                            colors=[CONTOUR], linewidths=1.8)
            ins.set_xticks([]), ins.set_yticks([])
            for s in ins.spines.values():
                s.set_color(ACCENT)
            ins.set_title("64 mm ROI", color=MUTED, fontsize=9, pad=3)
        return hit

    def _facts(self, fig, level: int):
        """中間欄：逐步出現的量測數字（level 1=偵測、2=分割、3=惡性度）。"""
        if not len(self.tracks):
            return
        t = self.tracks.iloc[0]
        ax = fig.add_axes([0.505, 0.07, 0.14, 0.38], facecolor=BG)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        rows = [("偵測信心", f"{t.det_prob:.2f}", ACCENT, 1),
                ("長徑 Long", f"{t.long_d:.1f} mm", CONTOUR, 2),
                ("短徑 Short", f"{t.short_d:.1f} mm", CONTOUR, 2),
                ("體積 Volume", f"{t.volume:,.0f} mm³", CONTOUR, 2)]
        for i, (k, v, c, lv) in enumerate(rows):
            if level >= lv:
                y = 0.94 - i * 0.17
                ax.text(0.02, y, k, color=MUTED, fontsize=9, va="top")
                ax.text(0.02, y - 0.07, v, color=c, fontsize=13, weight="bold", va="top")
        if level >= 3:
            y = 0.94 - 4 * 0.17
            ax.text(0.02, y, "AI 惡性風險 (0–1)", color=MUTED, fontsize=9, va="top")
            ax.add_patch(self.plt.Rectangle((0.02, y - 0.13), 0.96, 0.05, fc="#22304a", ec="none"))
            ax.add_patch(self.plt.Rectangle((0.02, y - 0.13), 0.96 * float(t.malignancy), 0.05,
                                            fc=WARN if t.malignancy >= 0.5 else OK, ec="none"))
            ax.text(0.02, y - 0.16, f"{t.malignancy:.2f}  (not a diagnosis)", color=FG, fontsize=10, va="top")

    # ---------- 畫面 ----------
    def title(self):
        fig = self.plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        fig.text(0.5, 0.64, "PulmoGuard AI", color=FG, fontsize=44, weight="bold", ha="center")
        fig.text(0.5, 0.54, "如何在低劑量電腦斷層 (LDCT) 找出肺結節", color=FG, fontsize=24, ha="center")
        fig.text(0.5, 0.47, "How AI finds lung nodules on a low-dose CT scan", color=MUTED, fontsize=16, ha="center")
        fig.text(0.5, 0.36, "偵測 Detect  →  分割 Segment  →  惡性度 Malignancy  →  Lung-RADS", color=ACCENT,
                 fontsize=16, ha="center")
        fig.text(0.5, 0.2, f"Real model outputs on a public de-identified scan: {self.source}", color=MUTED,
                 fontsize=11, ha="center")
        fig.text(0.5, 0.15, "Research demo · not for clinical use · 研究示範，非醫療診斷", color=WARN, fontsize=12,
                 ha="center")
        return fig

    def scroll(self, k: int):
        fig = self._fig()
        hit = self._axial(fig, k)
        self._steps(fig, active=1, done=1, extra={0: "1 mm isotropic, lung window",
                                                  1: f"Scanning slices… {self.n_cand} candidates, "
                                                     f"{len(self.kept)} ≥ {self.thr:.1f}"})
        self._scout(fig, k)
        if hit:
            self._facts(fig, 1)
        return fig

    def focus(self, k: int, stage: int):
        """stage 1=偵測框、2=分割輪廓+量測、3=惡性度。"""
        fig = self._fig()
        self._axial(fig, k, show_contour=stage >= 2, zoom=True)
        t = self.tracks.iloc[0]
        extra = {0: "1 mm isotropic, lung window",
                 1: f"{self.n_cand} candidates → {len(self.kept)} kept (score ≥ {self.thr:.1f})"}
        if stage >= 2:
            extra[2] = f"Contour → long {t.long_d:.1f} mm, volume {t.volume:,.0f} mm³"
        if stage >= 3:
            extra[3] = f"5-fold ensemble score {t.malignancy:.2f} (not a diagnosis)"
        self._steps(fig, active=stage, done=stage, extra=extra)
        self._scout(fig, k)
        self._facts(fig, stage)
        return fig

    def summary(self):
        r = self.report
        cat = r["exam_category"]
        fig = self._fig()
        ax = fig.add_axes([0.04, 0.08, 0.92, 0.82], facecolor=BG)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        ax.text(0.0, 0.95, "結構化報告摘要 · Structured report (auto-generated draft)", color=FG, fontsize=18,
                weight="bold", va="top")
        ax.add_patch(self.plt.Rectangle((0.0, 0.62), 0.2, 0.25, fc=PANEL, ec=CAT_COLOR.get(cat, WARN), lw=2))
        ax.text(0.1, 0.8, "Lung-RADS v2022", color=MUTED, fontsize=11, ha="center")
        ax.text(0.1, 0.7, cat, color=CAT_COLOR.get(cat, WARN), fontsize=46, weight="bold", ha="center",
                va="center")
        hdr = ["#", "位置 (x, y, z) mm", "長徑", "體積", "偵測", "AI 惡性", "Lung-RADS"]
        xs = [0.24, 0.28, 0.48, 0.57, 0.69, 0.77, 0.87]
        ax.text(0.24, 0.86, "結節 Nodules", color=FG, fontsize=13, weight="bold")
        for x, h in zip(xs, hdr):
            ax.text(x, 0.8, h, color=MUTED, fontsize=10)
        cats = {a["nodule_id"]: a["category"] for a in r["nodule_assessments"]}
        for i, t in enumerate(self.tracks.itertuples(), 1):
            y = 0.8 - 0.06 * i
            vals = [str(i), f"({t.x:.0f}, {t.y:.0f}, {t.z:.0f})", f"{t.long_d:.1f} mm", f"{t.volume:,.0f} mm³",
                    f"{t.det_prob:.2f}", f"{t.malignancy:.2f}", cats.get(i, "")]
            for x, v in zip(xs, vals):
                ax.text(x, y, v, color=FG, fontsize=11)
        ax.text(0.0, 0.53, "建議 Management", color=FG, fontsize=13, weight="bold")
        ax.text(0.0, 0.47, r["management"]["zh"], color=FG, fontsize=11, wrap=True)
        ax.text(0.0, 0.42, r["management"]["en"], color=MUTED, fontsize=9.5, wrap=True)
        notes = [
            "• 分級只依量測數字與型態（規則引擎）；AI 惡性分數不會自動升級，只提示醫師評估 4X。",
            "• 結節型態預設為實性（偵測器不分辨實性 / 部分實性 / 毛玻璃），須由放射科醫師確認。",
            "• 此病例屬於 LUNA16 / LIDC，偵測器與分割模型訓練時可能看過：本片是流程示範，不是效能證明。",
            "• Lung-RADS category is computed from measurements by rules; AI score only prompts radiologist review.",
        ]
        for i, n in enumerate(notes):
            ax.text(0.0, 0.32 - i * 0.065, n, color=MUTED, fontsize=10.5)
        ax.text(0.0, 0.02, "研究示範，非醫療診斷 · Research demo, not for clinical use — every number above comes "
                "from one real run of the pipeline on CPU.", color=WARN, fontsize=11)
        return fig


def lung_range(arr: np.ndarray, min_frac: float = 0.02) -> tuple[int, int]:
    """肺所在的切面範圍：身體輪廓內的空氣（逐張填洞）占切面 > min_frac。回傳 (最上, 最下) 索引。"""
    from scipy import ndimage

    frac = np.zeros(arr.shape[0])
    for k in range(arr.shape[0]):
        body = ndimage.binary_fill_holes(ndimage.binary_opening(arr[k] > -500, iterations=2))
        frac[k] = (body & (arr[k] < -500)).mean()
    idx = np.where(frac > min_frac)[0]
    return (int(idx.max()), int(idx.min())) if len(idx) else (arr.shape[0] - 1, 0)


def render(r: Renderer, out_dir: Path, frames_dir: Path, keep_png: bool = False) -> None:
    plt = r.plt
    n = 0

    def save(fig, repeat=1):
        nonlocal n
        fig.savefig(frames_dir / f"{n:05d}.png", dpi=100, facecolor=fig.get_facecolor())
        plt.close(fig)
        for _ in range(repeat - 1):
            shutil.copy(frames_dir / f"{n:05d}.png", frames_dir / f"{n + 1:05d}.png")
            n += 1
        n += 1

    save(r.title(), int(FPS * 3))
    top, bottom = lung_range(r.arr)
    kz = int(round(world_to_idx(r.origin, r.kept[0][0][:3])[0])) if r.kept else (top + bottom) // 2
    # 由頭往腳捲過整個肺；靠近結節時放慢（每張都畫），其餘每 2 張畫 1 張；看完再回到結節
    ks = [k for k in range(top, bottom - 1, -1) if abs(k - kz) <= 18 or (top - k) % 2 == 0]
    for k in ks:
        save(r.scroll(k), int(FPS * 0.6) if k == kz else 1)
    for stage, sec in ((1, 2.0), (2, 3.0), (3, 3.0)):
        save(r.focus(kz, stage), int(FPS * sec))
    save(r.summary(), int(FPS * 6))
    print(f"{n} frames")

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4, gif = out_dir / "Demo.mp4", out_dir / "Demo.gif"
    pat = str(frames_dir / "%05d.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pat, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(mp4)], check=True)
    # GIF：寬 800、8 fps、共用調色盤，控制檔案大小
    vf = "fps=8,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pat, "-vf", vf,
                    "-loop", "0", str(gif)], check=True)
    for f in (mp4, gif):
        print(f"{f}  {f.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description="把智能體的真實分析結果做成 Demo.mp4 / Demo.gif")
    ap.add_argument("--case", required=True, help="scripts.pulmoguard_agent analyze 的輸出資料夾")
    ap.add_argument("--models", default="models", help="含 lidc_roi/ 的模型資料夾（畫分割輪廓用）")
    ap.add_argument("--out", default="docs/demo")
    ap.add_argument("--source", default="public de-identified LDCT")
    ap.add_argument("--det_threshold", type=float, default=0.5, help="與報告相同的偵測門檻")
    a = ap.parse_args()

    case = Path(a.case)
    img, arr, origin, boxes, tracks, report = load_case(case)
    kept = [(b, s) for b, s in boxes if s >= a.det_threshold]
    masks = nodule_masks(arr, origin, kept, Path(a.models) / "lidc_roi")
    r = Renderer(arr, origin, boxes, tracks, report, masks, a.det_threshold, a.source)
    with tempfile.TemporaryDirectory() as tmp:
        render(r, Path(a.out), Path(tmp))


if __name__ == "__main__":
    main()
