#!/usr/bin/env bash
# runpod_llm_rewrite_ollama.sh — 只用 Ollama 補測：MedGemma 2 / Gemma 4（bf16 + 4-bit），think=false。每個模型跑完就推結果。
set -uo pipefail
WS=${WS:-/workspace}; STAMP=$(date +%Y%m%d_%H%M)
OUT=$WS/runs/llm_rewrite_ollama_$STAMP; mkdir -p "$OUT"; LOG=$OUT/run.log
exec > >(tee -a "$LOG") 2>&1
t0=$(date +%s); REPO=tonythetiger168/pulmoguard-ai; REMOTE=https://github.com/$REPO.git
REPORTS=bench/llm_rewrite/reports50.json
git_auth() { local auth; auth=$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 -w0)
  git -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $auth" "$@"; }
save_results() {
  nvidia-smi --query-gpu=name --format=csv,noheader > "$OUT/gpu.txt" 2>/dev/null; echo "elapsed_min $(( ($(date +%s) - t0) / 60 ))" >> "$OUT/gpu.txt"
  local tmp D="results/llm_rewrite_ollama_$STAMP" msg=${1:-final}; tmp=$(mktemp -d)
  timeout 300 git_auth clone -q --depth 1 --branch pilot-results "$REMOTE" "$tmp" || return 1
  mkdir -p "$tmp/$D" && cp "$OUT"/* "$tmp/$D/" && git -C "$tmp" add "$D"
  git -C "$tmp" -c user.name=runpod-llm -c user.email=runpod-llm@users.noreply.github.com commit -qm "llm rewrite ollama $STAMP: $msg" || true
  for i in 1 2 3; do (cd "$tmp" && timeout 120 git_auth pull -q --rebase origin pilot-results; timeout 120 git_auth push -q origin HEAD:pilot-results) \
    && { echo "results pushed ($msg)"; rm -rf "$tmp"; return 0; }; sleep $((2 ** i)); done; return 1; }
python3 -c "import requests" 2>/dev/null || pip install -q requests
(apt-get update -qq && apt-get install -y -qq zstd >/dev/null) 2>/dev/null
timeout 300 bash -c 'curl -fsSL https://ollama.com/install.sh | sh' >/dev/null 2>&1 || echo "ollama install failed"
OLLAMA_NUM_PARALLEL=4 OLLAMA_HOST=127.0.0.1:11434 ollama serve > "$OUT/ollama.log" 2>&1 &
for i in $(seq 1 60); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 2; done
save_results start || echo "early push failed"
for t in medgemma2:e4b-bf16 medgemma2:e4b gemma4:e4b gemma4:e4b-it-bf16; do
  echo "== $t =="; timeout 600 ollama pull "$t" >/dev/null 2>&1 || { echo "pull $t failed"; continue; }
  timeout 600 python3 -m bench.llm_rewrite.run_bench --api ollama --reports $REPORTS --base http://127.0.0.1:11434 \
    --model "$t" --label "ollama_nothink_${t/:/_}" --out "$OUT/generations.jsonl" --workers 4 || echo "$t: failed or timed out"
  ollama show "$t" > "$OUT/ollama_show_${t/:/_}.txt" 2>&1; ollama stop "$t" 2>/dev/null
  save_results "$t" || true
done
echo "done in $(( ($(date +%s) - t0) / 60 )) min"
