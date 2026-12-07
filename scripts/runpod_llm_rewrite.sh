#!/usr/bin/env bash
# runpod_llm_rewrite.sh — 報告潤稿比較：MedGemma 2 E4B vs Gemma 4 E4B vs HeliosLM Chat E4B（vLLM bf16）
#   另外用 Ollama 跑 4-bit 版（RTX 4060 8GB 能跑的版本）。結果推到 pilot-results 後由啟動指令刪 pod。
# 需要：GH_TOKEN（本 repo Contents: RW）、HF_TOKEN（MedGemma 2 需在 HF 接受 HAI-DEF 條款）
set -uo pipefail
WS=${WS:-/workspace}; mkdir -p "$WS/runs"
STAMP=$(date +%Y%m%d_%H%M)
OUT=$WS/runs/llm_rewrite_$STAMP; mkdir -p "$OUT"
LOG=$OUT/run.log
exec > >(tee -a "$LOG") 2>&1
t0=$(date +%s)
REPO=${RESULTS_REPO:-tonythetiger168/pulmoguard-ai}
REMOTE=https://github.com/$REPO.git
REPORTS=bench/llm_rewrite/reports50.json
git_auth() { local auth; auth=$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 -w0)
  git -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $auth" "$@"; }

save_results() {  # $1 = commit 訊息；同一個資料夾可多次推送（每個模型跑完就推一次）
  nvidia-smi --query-gpu=name --format=csv,noheader > "$OUT/gpu.txt" 2>/dev/null || true
  echo "elapsed_min $(( ($(date +%s) - t0) / 60 ))" >> "$OUT/gpu.txt"
  local tmp D="results/llm_rewrite_$STAMP" msg=${1:-final}; tmp=$(mktemp -d)
  git_auth clone -q --depth 1 --branch pilot-results "$REMOTE" "$tmp" || return 1
  mkdir -p "$tmp/$D" && cp "$OUT"/* "$tmp/$D/"
  git -C "$tmp" add "$D"
  git -C "$tmp" -c user.name=runpod-llm -c user.email=runpod-llm@users.noreply.github.com commit -qm "llm rewrite bench $STAMP: $msg" || true
  for i in 1 2 3 4; do
    (cd "$tmp" && git_auth pull -q --rebase origin pilot-results; git_auth push -q origin HEAD:pilot-results) \
      && { echo "results pushed ($msg): https://github.com/$REPO/tree/pilot-results/$D"; rm -rf "$tmp"; return 0; }
    sleep $((2 ** i))
  done; return 1
}
FINAL_DONE=0
final() { [ "$FINAL_DONE" = 1 ] && return; FINAL_DONE=1; save_results final || echo "results NOT pushed"; }
trap final EXIT
trap 'echo "got TERM/INT"; final; exit 143' TERM INT

python3 -c "import requests" 2>/dev/null || pip install -q requests
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import vllm;print('vllm', vllm.__version__)"
cp /workspace/pip.log "$OUT/pip.log" 2>/dev/null || true
save_results start || echo "early push failed"

wait_up() {  # $1 url  $2 pid（選配）：服務掛掉就立刻放棄，不空等
  for i in $(seq 1 120); do
    curl -sf "$1/models" >/dev/null && return 0
    [ -n "${2:-}" ] && ! kill -0 "$2" 2>/dev/null && return 1
    sleep 5
  done; return 1; }

run_vllm() {  # $1 label  $2 HF repo
  local label=$1 repo=$2 port=8000
  echo "== vLLM $label ($repo) =="
  local mm=(--limit-mm-per-prompt '{"image":0,"audio":0}')
  vllm serve "$repo" --served-model-name m --dtype bfloat16 --max-model-len 8192 \
    --gpu-memory-utilization 0.88 "${mm[@]}" --port $port > "$OUT/vllm_$label.log" 2>&1 & local pid=$!
  if ! wait_up "http://127.0.0.1:$port/v1" $pid && grep -qi "limit.mm.per.prompt\|limit_mm_per_prompt" "$OUT/vllm_$label.log"; then
    echo "$label: retry without --limit-mm-per-prompt"; kill $pid 2>/dev/null; wait $pid 2>/dev/null
    vllm serve "$repo" --served-model-name m --dtype bfloat16 --max-model-len 8192 \
      --gpu-memory-utilization 0.88 --port $port >> "$OUT/vllm_$label.log" 2>&1 & pid=$!
  fi
  if ! wait_up "http://127.0.0.1:$port/v1" $pid; then
    echo "$label: server did not start"; tail -30 "$OUT/vllm_$label.log"; kill $pid 2>/dev/null; wait $pid 2>/dev/null
    return 1
  fi
  timeout 1200 python3 -m bench.llm_rewrite.run_bench --reports $REPORTS --base "http://127.0.0.1:$port/v1" --model m \
    --label "$label" --out "$OUT/generations.jsonl" --extra '{"chat_template_kwargs":{"enable_thinking":false}}' \
    || echo "$label: bench failed or timed out"
  kill $pid; wait $pid 2>/dev/null; sleep 5
  save_results "$label" || true
}

MED_OK=1
run_vllm medgemma2_e4b_bf16 google/medgemma-2-e4b-it || MED_OK=0
run_vllm gemma4_e4b_bf16 google/gemma-4-E4B-it
run_vllm helioslm_chat_e4b_bf16 chienhsinlin/helioslm-chat-e4b
rm -rf ~/.cache/huggingface/hub

echo "== Ollama 4-bit (RTX 4060 class) =="
(apt-get update -qq && apt-get install -y -qq zstd curl >/dev/null) || true
curl -fsSL https://ollama.com/install.sh | sh >/dev/null 2>&1 || echo "ollama install failed"
OLLAMA_HOST=127.0.0.1:11434 ollama serve > "$OUT/ollama.log" 2>&1 &
wait_up "http://127.0.0.1:11434/v1" || echo "ollama not up"
tags="medgemma2:e4b gemma4:e4b"
[ "$MED_OK" = 0 ] && tags="medgemma2:e4b-bf16 gemma4:e4b-it-bf16 $tags"
for t in $tags; do
  ollama pull "$t" >/dev/null 2>&1 || { echo "pull $t failed"; continue; }
  timeout 1200 python3 -m bench.llm_rewrite.run_bench --reports $REPORTS --base http://127.0.0.1:11434/v1 --model "$t" \
    --label "ollama_${t/:/_}" --out "$OUT/generations.jsonl" --workers 2 || echo "ollama $t: failed or timed out"
  ollama show "$t" > "$OUT/ollama_show_${t/:/_}.txt" 2>&1 || true
done
echo "done in $(( ($(date +%s) - t0) / 60 )) min"
