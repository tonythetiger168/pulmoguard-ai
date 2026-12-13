#!/usr/bin/env bash
# 下載智能體需要的模型權重到 models/（約 0.5 GB）：
#   models/bundles/lung_nodule_ct_detection   MONAI 預訓練偵測器（第一次分析時也會自動下載）
#   models/luna25/fold{0..4}/best.pt          LUNA25 惡性度 5-fold（release luna25-20261103_0849，CC BY-NC 4.0 研究用）
#   models/lidc_roi/                          LIDC ROI nnU-Net fold 0（release lidc-nnunet-20261103_0855）
set -euo pipefail
ROOT=${1:-models}
REPO=https://github.com/tonythetiger168/pulmoguard-ai/releases/download
LUNA_TAG=${LUNA25_WEIGHTS_TAG:-luna25-20261103_0849}
SEG_TAG=${SEG_WEIGHTS_TAG:-lidc-nnunet-20261103_0855}
get() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fL --retry 5 -o "$2" "$1"; }; }
for k in 0 1 2 3 4; do
  get "$REPO/$LUNA_TAG/luna25_resnet18_fold${k}_fp16.pt" "$ROOT/luna25/fold$k/best.pt"
done
get "$REPO/$SEG_TAG/checkpoint_final.pth" "$ROOT/lidc_roi/fold_0/checkpoint_final.pth"
get "$REPO/$SEG_TAG/nnUNetPlans.json" "$ROOT/lidc_roi/plans.json"
get "$REPO/$SEG_TAG/dataset.json" "$ROOT/lidc_roi/dataset.json"
python -c "from pathlib import Path; from scripts.eval_monai_detector import BUNDLE, fetch_bundle; fetch_bundle(Path('$ROOT/bundles').resolve() / BUNDLE)"
echo "models ready in $ROOT/"
