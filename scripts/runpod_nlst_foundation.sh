#!/usr/bin/env bash
# runpod_nlst_foundation.sh — 四模型組合（ResNet-18 + MedicalNet-18 + CT-FM + Pillar-0）的 NLST 病人層級驗證
#   重用 PR #13 的偵測候選與兩個舊模型分數（564 位 LUNA25 沒看過的 NLST 病人），只補算新模型
#   A) 背景：LUNA25 blocks → CT-FM 5-fold 重訓（上次沒存權重）→ fp16 權重存成 GitHub Release
#   B) 下載有候選的 NLST T0 CT（1 mm）→ Pillar-0 候選特徵（重取樣成 1.25 mm）
#   C) CT-FM 候選分數 → 推回結果（Pillar-0 探針與 AUC 可在 CPU 上算，也在這裡算一次）
# 需要 GH_TOKEN、HF_TOKEN。LIMIT=1 → 冒煙測試
set -euo pipefail
export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 WANDB_MODE=disabled HF_HUB_ENABLE_HF_TRANSFER=0
WS=${WS:-/workspace}
STAMP=$(date +%Y%m%d_%H%M)
PG=$(pwd)
RUN=$WS/runs/nlst_foundation
OUT_DIR="results/nlst_foundation_$STAMP"
LOG=$RUN/run.log
L25=$WS/data/luna25
mkdir -p "$RUN" "$OUT_DIR"
exec > >(tee -a "$LOG") 2>&1
t0=$(date +%s)
REPO=${RESULTS_REPO:-tonythetiger168/pulmoguard-ai}
REMOTE=${RESULTS_REMOTE:-https://github.com/$REPO.git}
SMOKE=${LIMIT:-}
BG_PIDS=""
PILLAR_REF=${PILLAR_REF:-main}
pipi() { for i in 1 2 3; do pip install -q "$@" && return 0; echo "pip install failed (try $i)"; sleep $((30 * i)); done; return 1; }
status() { python - "$RUN/status.json" "$1" "$(( ($(date +%s) - t0) / 60 ))" <<'PY'
import json, sys, time
json.dump({"stage": sys.argv[2], "elapsed_min": int(sys.argv[3]), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
          open(sys.argv[1], "w"))
PY
}

git_auth() {
  local auth; auth=$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 -w0)
  git -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $auth" "$@"
}
clone_results() {
  git_auth clone -q --depth 1 --branch pilot-results "$REMOTE" "$1"
}
preflight() {
  [ -n "${GH_TOKEN:-}" ] || { echo "PREFLIGHT FAILED: GH_TOKEN not set"; return 1; }
  local tmp; tmp=$(mktemp -d)
  clone_results "$tmp" || { echo "PREFLIGHT FAILED: clone"; return 1; }
  git -C "$tmp" -c user.name=runpod -c user.email=runpod@users.noreply.github.com commit -q --allow-empty -m preflight
  (cd "$tmp" && git_auth push --dry-run -q origin HEAD:pilot-results) || { echo "PREFLIGHT FAILED: token cannot push"; return 1; }
  cp -r "$tmp" "$WS/pilot_results"   # 舊結果（縱向研究的世代與 OOF、LUNA25 參考 OOF）
  echo "preflight ok"
}
push_results() {
  status "$1"
  cp "$RUN"/status.json "$LOG" "$OUT_DIR/" 2>/dev/null || true
  for f in cands.csv cand_feats.npz cand_feats.json candidates_ctfm.csv eval/summary_foundation.json eval/patient_scores_foundation.csv \
           eval/candidate_scores_foundation.csv ctfm/summary.json ctfm/oof_predictions.csv ctfm.log prepare.log weights.txt; do
    [ -f "$RUN/$f" ] && { mkdir -p "$OUT_DIR/$(dirname "$f")"; cp "$RUN/$f" "$OUT_DIR/$f"; }
  done
  nvidia-smi --query-gpu=name --format=csv,noheader > "$OUT_DIR/gpu.txt" 2>/dev/null || true
  [ -n "${GH_TOKEN:-}" ] || return 1
  local tmp; tmp=$(mktemp -d)
  clone_results "$tmp" || return 1
  mkdir -p "$tmp/$OUT_DIR" && cp -r "$OUT_DIR/." "$tmp/$OUT_DIR/"
  git -C "$tmp" add "$OUT_DIR"
  git -C "$tmp" -c user.name=runpod-nlst-foundation -c user.email=runpod-nlst-foundation@users.noreply.github.com \
    commit -qm "nlst foundation $STAMP: $1" || true
  for i in 1 2 3 4; do
    if (cd "$tmp" && git_auth pull -q --rebase origin pilot-results 2>/dev/null; git_auth push -q origin HEAD:pilot-results); then
      echo "results pushed ($1): https://github.com/$REPO/tree/pilot-results/$OUT_DIR"; return 0
    fi
    sleep $((2 ** i))
  done
  return 1
}
save_ctfm_weights() {  # 5 個 fold 的 CT-FM 權重轉 fp16（每個約 155 MB）上傳成 GitHub Release
  ls "$RUN"/ctfm/fold*/best.pt >/dev/null 2>&1 || { echo "no CT-FM weights"; return 1; }
  local W=$WS/weights; mkdir -p "$W"
  python - "$RUN/ctfm" "$W" <<'PY'
import glob, os, sys, torch
for p in sorted(glob.glob(f"{sys.argv[1]}/fold*/best.pt")):
    k = os.path.basename(os.path.dirname(p))
    torch.save({n: (t.half() if t.is_floating_point() else t) for n, t in torch.load(p, map_location="cpu").items()},
               f"{sys.argv[2]}/luna25_ctfm_{k}_fp16.pt")
PY
  cp "$RUN/ctfm/summary.json" "$W/ctfm_summary.json"
  local tag="luna25-ctfm-$STAMP" api="https://api.github.com/repos/$REPO" rel id ok=1
  local body; body=$(python -c "import json;s=json.load(open('$RUN/ctfm/summary.json'));print(json.dumps({'tag_name':'$tag','target_commitish':'main','name':'LUNA25 malignancy CT-FM ($STAMP)','prerelease':True,'body':f\"CT-FM (project-lighter/ct_fm_feature_extractor, Apache-2.0) fine-tuned on LUNA25, 5-fold patient-level CV, OOF AUC {s['oof_auc']:.3f}, TTA {s['oof_auc_tta']:.3f}. fp16 state_dicts for scripts.train_luna25.CTFMClassifier; input 64^3 patch, 50 mm FOV, HU -1000..400 scaled to 0..1. LUNA25 labels CC BY-NC 4.0: research use only.\"}))")
  rel=$(curl -sS -X POST -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" "$api/releases" -d "$body")
  id=$(echo "$rel" | python -c "import json,sys;print(json.load(sys.stdin).get('id',''))" 2>/dev/null)
  [ -n "$id" ] || { echo "release create failed: $(echo "$rel" | head -c 300)"; return 1; }
  for f in "$W"/*; do
    curl -sS -f -X POST -H "Authorization: Bearer $GH_TOKEN" -H "Content-Type: application/octet-stream" \
      -T "$f" "https://uploads.github.com/repos/$REPO/releases/$id/assets?name=$(basename "$f")" >/dev/null \
      && echo "uploaded $(basename "$f")" || ok=0
  done
  [ "$ok" = 1 ] && echo "https://github.com/$REPO/releases/tag/$tag" > "$RUN/weights.txt" && cat "$RUN/weights.txt"
}
finish() {
  local rc=$?
  for p in ${BG_PIDS:-}; do kill "$p" 2>/dev/null || true; done
  echo "exit code $rc; elapsed $(( ($(date +%s) - t0) / 60 )) min"
  push_results "finished rc=$rc" || echo "results NOT pushed"
}
trap finish EXIT
trap 'exit 143' TERM INT

command -v unzip >/dev/null || (apt-get update -qq && apt-get install -y -qq unzip wget) || true
preflight
push_results "started"
pipi -r requirements.txt
pipi idc-index huggingface_hub safetensors
NCPU=$(python -c "from src.preprocess.pipeline import _container_limits as c;print(c()[0])")
NW=$(( NCPU > 8 ? 6 : (NCPU > 2 ? NCPU - 2 : 1) ))
PR=$WS/pilot_results/results
OLD=$PR/nlst_20261121_0401
echo "cpus=$NCPU prepare_workers=$NW smoke=${SMOKE:-no}"

echo "== A) CT-FM retrain + weights (background) =="
mkdir -p "$L25"
(
  bash scripts/download_luna25.sh "$L25"
  if [ -n "$SMOKE" ]; then EXTRA="--limit 200 --epochs 1 --folds 2"; else EXTRA=""; fi
  # shellcheck disable=SC2086
  python -m scripts.train_luna25 --arch ctfm --lr 1e-4 --batch_size 32 --out "$RUN/ctfm" \
    --csv "$L25/LUNA25_Public_Training_Development_Data.csv" --blocks "$L25/nodule_blocks" $EXTRA
  rm -rf "$L25/nodule_blocks"
  save_ctfm_weights || echo "CT-FM WEIGHTS NOT SAVED"
) > "$RUN/ctfm.log" 2>&1 & CTFM_PID=$!
BG_PIDS="$CTFM_PID"

echo "== B) NLST candidates: download + Pillar-0 features =="
python -m scripts.nlst_foundation_validate candidates --candidates "$OLD/candidate_scores.csv" --out "$RUN/cands.csv"
if [ -n "$SMOKE" ]; then
  python - "$RUN/cands.csv" <<'PY'
import sys, pandas as pd
c = pd.read_csv(sys.argv[1], dtype=str)
c[c.SeriesInstanceUID.isin(c.SeriesInstanceUID.drop_duplicates().head(4))].to_csv(sys.argv[1], index=False)
PY
fi
python -m scripts.nlst_prepare --cohort "$RUN/cands.csv" --out "$WS/data/nlst_mhd" --spacing 1.0 \
  --workers "$NW" --batch 24 > "$RUN/prepare.log" 2>&1 & PREP=$!
BG_PIDS="$BG_PIDS $PREP"
git clone -q https://github.com/YalaLab/pillar-finetune "$WS/pillar" && git -C "$WS/pillar" checkout -q "$PILLAR_REF"
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null && export PATH="$HOME/.local/bin:$PATH"
FA_WHL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
(cd "$WS/pillar" && uv sync -q --no-install-package flash-attn && { uv pip install -q "$FA_WHL" || echo "flash-attn not installed (continuing)"; })
(cd "$WS/pillar" && uv run --no-sync python "$PG/scripts/pillar_infer.py" nodule --csv "$RUN/cands.csv" \
  --mhd_dir "$WS/data/nlst_mhd" --out "$RUN/cand_feats.npz" --resample 1.25)
wait "$PREP" || echo "prepare exited non-zero"; tail -2 "$RUN/prepare.log"
push_results "pillar-0 candidate features done"

echo "== C) CT-FM candidate scores + evaluation =="
wait "$CTFM_PID" && echo "CT-FM job done" || echo "CT-FM job failed"; tail -12 "$RUN/ctfm.log"
python -m scripts.nlst_foundation_validate ctfm --candidates "$OLD/candidate_scores.csv" --mhd_dir "$WS/data/nlst_mhd" \
  --runs "$RUN/ctfm" --out "$RUN/candidates_ctfm.csv"
if [ -z "$SMOKE" ]; then
  python -m scripts.nlst_foundation_validate evaluate --candidates "$RUN/candidates_ctfm.csv" --patients "$OLD/patient_scores.csv" \
    --cand_feats "$RUN/cand_feats.npz" --luna25_feats "$PR/foundation_20261211_2110/pillar/feats.npz" \
    --luna25_folds "$PR/luna25_20261103_0849/folds.csv" --out "$RUN/eval" || echo "evaluate failed"
fi
echo "all stages done in $(( ($(date +%s) - t0) / 60 )) min"
