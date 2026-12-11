#!/usr/bin/env bash
# runpod_foundation.sh — 三個基礎模型的實驗，一個 pod 跑完，每一段做完就把結果推回 GitHub（pilot-results 分支）
#   0) GitHub push 預檢 + Hugging Face gated 權限檢查（YalaLab 兩個模型），失敗立刻結束
#   A) 背景：LUNA25 nodule blocks → CT-FM 骨幹 5-fold（和現有 ResNet-18 同一套 fold）
#   B) Sybil-1.5：Google NLST 測試集 ∩ 我們縱向研究的病人（排除 LUNA25）→ 1–6 年 AUC，和我們的 OOF 分數比
#   C) Pillar-0 ChestCT：LUNA25 每顆結節取 256³ 特徵 → 線性探針 → 和 ResNet-18 / MedicalNet-18 / CT-FM 集成比較
# 用法（pod 內，repo 根目錄）：bash scripts/runpod_foundation.sh     LIMIT=1 → 冒煙測試（每段只跑幾筆）
# 需要環境變數 GH_TOKEN（本 repo Contents: Read and write）、HF_TOKEN（已同意 YalaLab gated 條款）
set -euo pipefail
export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 WANDB_MODE=disabled HF_HUB_ENABLE_HF_TRANSFER=0
WS=${WS:-/workspace}
STAMP=$(date +%Y%m%d_%H%M)
PG=$(pwd)
RUN=$WS/runs/foundation
OUT_DIR="results/foundation_$STAMP"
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
push_results() {  # $1 = 訊息；把目前有的輸出都推上去（每段結束、離開時各推一次）
  status "$1"
  cp "$RUN"/status.json "$LOG" "$OUT_DIR/" 2>/dev/null || true
  for f in sybil/cohort.csv sybil/cohort_info.json sybil/scores.csv sybil/eval/sybil15_summary.json sybil/eval/sybil15_merged.csv.gz \
           pillar/feats.json pillar/eval/probe_summary.json pillar/eval/probe_oof.csv pillar/l25_series_check.json; do
    [ -f "$RUN/$f" ] && { mkdir -p "$OUT_DIR/$(dirname "$f")"; cp "$RUN/$f" "$OUT_DIR/$f"; }
  done
  [ -f "$RUN/pillar/feats.npz" ] && [ "$(stat -c %s "$RUN/pillar/feats.npz")" -lt 95000000 ] && cp "$RUN/pillar/feats.npz" "$OUT_DIR/pillar/" || true
  for f in summary.json oof_predictions.csv folds.csv; do
    [ -f "$RUN/ctfm/$f" ] && { mkdir -p "$OUT_DIR/ctfm"; cp "$RUN/ctfm/$f" "$OUT_DIR/ctfm/"; }
  done
  [ -f "$RUN/ctfm.log" ] && cp "$RUN/ctfm.log" "$OUT_DIR/" || true
  nvidia-smi --query-gpu=name --format=csv,noheader > "$OUT_DIR/gpu.txt" 2>/dev/null || true
  [ -n "${GH_TOKEN:-}" ] || return 1
  local tmp; tmp=$(mktemp -d)
  clone_results "$tmp" || return 1
  mkdir -p "$tmp/$OUT_DIR" && cp -r "$OUT_DIR/." "$tmp/$OUT_DIR/"
  git -C "$tmp" add "$OUT_DIR"
  git -C "$tmp" -c user.name=runpod-foundation -c user.email=runpod-foundation@users.noreply.github.com \
    commit -qm "foundation $STAMP: $1" || true
  for i in 1 2 3 4; do
    if (cd "$tmp" && git_auth pull -q --rebase origin pilot-results 2>/dev/null; git_auth push -q origin HEAD:pilot-results); then
      echo "results pushed ($1): https://github.com/$REPO/tree/pilot-results/$OUT_DIR"; return 0
    fi
    sleep $((2 ** i))
  done
  return 1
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
pipi idc-index openpyxl huggingface_hub safetensors
NCPU=$(python -c "from src.preprocess.pipeline import _container_limits as c;print(c()[0])")
NW=$(( NCPU > 8 ? 6 : (NCPU > 2 ? NCPU - 2 : 1) ))
echo "cpus=$NCPU prepare_workers=$NW smoke=${SMOKE:-no}"

echo "== 0/3 Hugging Face gated access =="
python - <<'PY'
from huggingface_hub import hf_hub_download
for repo, f in (("YalaLab/Pillar0-ChestCT", "config.json"), ("YalaLab/Pillar0-Sybil-1.5", "seed0/epoch=2.ckpt")):
    try:
        hf_hub_download(repo, f)
        print(f"HF access ok: {repo}")
    except Exception as e:
        raise SystemExit(f"HF ACCESS FAILED for {repo}: {type(e).__name__}: {str(e)[:200]}")
PY

echo "== pillar-finetune environment =="
git clone -q https://github.com/YalaLab/pillar-finetune "$WS/pillar" && git -C "$WS/pillar" checkout -q "$PILLAR_REF"
echo "pillar-finetune $(git -C "$WS/pillar" rev-parse --short HEAD)"
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null && export PATH="$HOME/.local/bin:$PATH"
# flash-attn 沒有宣告 torch 為建置依賴，uv sync 會失敗：先跳過它，再裝官方預編譯 wheel（失敗才退回編譯）
FA_WHL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
(cd "$WS/pillar" && uv sync -q --no-install-package flash-attn \
  && { uv pip install -q "$FA_WHL" || { uv pip install -q setuptools wheel packaging ninja psutil \
       && timeout 1500 uv pip install -q flash-attn==2.8.3 --no-build-isolation; } || echo "flash-attn not installed (continuing)"; })
(cd "$WS/pillar" && uv run --no-sync python -c "import torch, rve, importlib.util; print('flash_attn', importlib.util.find_spec('flash_attn') is not None, 'pillar env torch', torch.__version__, torch.cuda.is_available())")
(cd "$WS/pillar" && uv run --no-sync hf download YalaLab/Pillar0-Sybil-1.5 --local-dir "$WS/sybil_ckpt" >/dev/null)

echo "== A) LUNA25 blocks + CT-FM (background) =="
mkdir -p "$L25"
wget -q -O "$L25/LUNA25_Public_Training_Development_Data.csv" \
  "https://zenodo.org/records/14673658/files/LUNA25_Public_Training_Development_Data.csv?download=1"
CTFM_PID=""
if [ -z "$SMOKE" ] || [ "${CTFM_SMOKE:-0}" = "1" ]; then
  (
    bash scripts/download_luna25.sh "$L25"
    if [ -n "$SMOKE" ]; then EXTRA="--limit 200 --epochs 1 --folds 2"; else EXTRA=""; fi
    # shellcheck disable=SC2086
    python -m scripts.train_luna25 --arch ctfm --lr 1e-4 --batch_size 32 --out "$RUN/ctfm" \
      --csv "$L25/LUNA25_Public_Training_Development_Data.csv" --blocks "$L25/nodule_blocks" $EXTRA
  ) > "$RUN/ctfm.log" 2>&1 & CTFM_PID=$!
  BG_PIDS="$CTFM_PID"
else
  echo "smoke run: CT-FM skipped (its forward pass was checked on CPU)"
fi

echo "== B) Sybil-1.5 on the Google NLST test split =="
mkdir -p "$RUN/sybil"
curl -sSfL -o "$RUN/sybil/google_test.xlsx" \
  "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-019-0447-x/MediaObjects/41591_2019_447_MOESM5_ESM.xlsx"
PR=$WS/pilot_results/results
python -m scripts.sybil15_cohort --google_xlsx "$RUN/sybil/google_test.xlsx" \
  --cohorts "$PR/nlst_long_20261113_full_s0/cohort.csv" "$PR/nlst_long_20261113_full_s1b/cohort.csv" \
  --out "$RUN/sybil/cohort.csv" ${SMOKE:+--limit 6}
python -m scripts.nlst_prepare --cohort "$RUN/sybil/cohort.csv" --out "$WS/data/sybil_mhd" --spacing 1.25 \
  --workers "$NW" --batch 24 > "$RUN/sybil/prepare.log" 2>&1 & SPREP=$!
BG_PIDS="$BG_PIDS $SPREP"
(cd "$WS/pillar" && uv run --no-sync python "$PG/scripts/pillar_infer.py" sybil --cohort "$RUN/sybil/cohort.csv" \
  --mhd_dir "$WS/data/sybil_mhd" --ckpt_dir "$WS/sybil_ckpt" --out "$RUN/sybil/scores.csv" --delete_mhd)
wait "$SPREP" || echo "sybil prepare exited non-zero"; tail -2 "$RUN/sybil/prepare.log"
python -m scripts.foundation_eval sybil --scores "$RUN/sybil/scores.csv" --cohort "$RUN/sybil/cohort.csv" \
  --oof "$PR/nlst_long_20261113_analysis/oof_predictions.csv.gz" --out "$RUN/sybil/eval" || echo "sybil eval failed"
push_results "sybil-1.5 done"

echo "== C) Pillar-0 ChestCT nodule features on LUNA25 =="
mkdir -p "$RUN/pillar"
L25CSV=$RUN/pillar/luna25.csv
cp "$L25/LUNA25_Public_Training_Development_Data.csv" "$L25CSV"
python - "$L25CSV" "$RUN/pillar/l25_series_check.json" ${SMOKE:+12} <<'PY'
import json, sys, pandas as pd
from idc_index import IDCClient
l = pd.read_csv(sys.argv[1], dtype=str)
s = IDCClient().sql_query("SELECT SeriesInstanceUID FROM index WHERE collection_id = 'nlst'")
u = l.SeriesInstanceUID.drop_duplicates()
ok = u.isin(set(s.SeriesInstanceUID))
info = {"columns": list(l.columns), "nodules": len(l), "series": len(u), "series_in_idc": int(ok.sum())}
print(json.dumps(info)); json.dump(info, open(sys.argv[2], "w"))
if ok.mean() < 0.9:
    raise SystemExit("LUNA25 series are not in IDC NLST; nodule features skipped")
if len(sys.argv) > 3:
    keep = u[ok].head(int(sys.argv[3]))
    l[l.SeriesInstanceUID.isin(keep)].to_csv(sys.argv[1], index=False)
PY
python -m scripts.nlst_prepare --cohort "$L25CSV" --out "$WS/data/l25_mhd" --spacing 1.25 \
  --workers "$NW" --batch 24 > "$RUN/pillar/prepare.log" 2>&1 & LPREP=$!
BG_PIDS="$BG_PIDS $LPREP"
(cd "$WS/pillar" && uv run --no-sync python "$PG/scripts/pillar_infer.py" nodule --csv "$L25CSV" \
  --mhd_dir "$WS/data/l25_mhd" --out "$RUN/pillar/feats.npz" --delete_mhd)
wait "$LPREP" || echo "luna25 prepare exited non-zero"; tail -2 "$RUN/pillar/prepare.log"
push_results "pillar-0 features done"

echo "== waiting for CT-FM =="
if [ -n "$CTFM_PID" ]; then wait "$CTFM_PID" && echo "CT-FM done" || echo "CT-FM failed"; tail -25 "$RUN/ctfm.log"; fi
REF="r18=$PR/luna25_20261103_0849/oof_predictions.csv mn18=$PR/luna25_20261103_1724/medicalnet18/oof_predictions.csv"
[ -f "$RUN/ctfm/oof_predictions.csv" ] && [ -z "$SMOKE" ] && REF="$REF ctfm=$RUN/ctfm/oof_predictions.csv"
# shellcheck disable=SC2086
python -m scripts.foundation_eval probe --feats "$RUN/pillar/feats.npz" --folds "$PR/luna25_20261103_0849/folds.csv" \
  --ref $REF --tta --out "$RUN/pillar/eval" || echo "probe eval failed"
echo "all stages done in $(( ($(date +%s) - t0) / 60 )) min"
