#!/usr/bin/env bash
# Overnight LLM pipeline (run on 18 Nov 2026). Runs detached; safe to lose SSH.
#  1. wait for the Ollama v0.40.16 download, verify SHA-256, start the private Ollama on :11500
#  2. Gemma 4 E4B: pull -> G1 smoke test (20 requests) -> G1 on all 1,050 requests
#  3. pull Qwen3.6 27B, Gemma 4 12B, Gemma 4 31B (each only if >= 15 GB disk stays free afterwards)
#  4. G1 with each big model, each only when the GPU has enough free memory (waits up to 8 h per model)
# Guards protect other users: disk floor 15 GB; GPU memory check before every model run; nice 10.
# Log: ~/smm-hait/logs/overnight.log
set -uo pipefail
cd "$HOME/smm-hait"
LOG="$HOME/smm-hait/logs/overnight.log"; mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
export OLLAMA_HOST=127.0.0.1:11500
export OLLAMA_MODELS="$HOME/ollama-local/models"
OLLAMA="$HOME/ollama-local/bin/ollama"
TARBALL="$HOME/ollama-local/dl/ollama-linux-amd64.tar.zst"
WANT_BYTES=1545767640
DISK_FLOOR_GB=15
say() { echo "[$(date '+%F %T')] $*"; }
free_gb() { df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9'; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc '0-9'; }

say "=== overnight pipeline started"
# 1. wait for the download
while pgrep -f "curl -sSL -o ollama-linux-amd64.tar.zst" >/dev/null; do sleep 30; done
size=$(stat -c %s "$TARBALL" 2>/dev/null || echo 0)
if [ "$size" != "$WANT_BYTES" ]; then
  say "download incomplete ($size bytes); resuming"
  curl -sSL -C - -o "$TARBALL" https://github.com/ollama/ollama/releases/download/v0.40.16/ollama-linux-amd64.tar.zst
fi
bash llm/start_private_ollama.sh || { say "could not start private Ollama; stopping"; exit 1; }

pull() {   # pull <model> <size_gb>
  local m=$1 need=$2
  if "$OLLAMA" list | awk '{print $1}' | grep -qx "$m"; then say "$m already present"; return 0; fi
  local avail; avail=$(free_gb)
  if [ $((avail - need)) -lt $DISK_FLOOR_GB ]; then say "SKIP pull $m: ${avail} GB free, needs ${need} GB + ${DISK_FLOOR_GB} GB floor"; return 1; fi
  say "pulling $m (${need} GB; ${avail} GB free)"
  for attempt in 1 2 3; do "$OLLAMA" pull "$m" >/dev/null && { say "pulled $m"; return 0; }; say "pull $m failed (attempt $attempt)"; sleep 60; done
  return 1
}
wait_gpu() {   # wait_gpu <MB needed>
  local need=$1 waited=0
  while [ "$(gpu_free_mb)" -lt "$need" ]; do
    [ $waited -ge 28800 ] && { say "GPU never had ${need} MB free within 8 h"; return 1; }
    sleep 300; waited=$((waited + 300))
  done
  return 0
}
g1() {   # g1 <model> <MB GPU needed> [limit]
  local m=$1 need=$2 lim=${3:-}
  wait_gpu "$need" || { say "SKIP G1 $m (GPU busy)"; return 1; }
  say "G1 $m ${lim:+(first $lim requests)} - GPU free $(gpu_free_mb) MB"
  nice -n 10 .venv/bin/python experiments/llm_precompute_g1.py --model "$m" ${lim:+--limit $lim} | tail -15
}

# 2. Gemma 4 E4B
pull gemma4:e4b 7 && g1 gemma4:e4b 10000 20 && g1 gemma4:e4b 10000
# 3. big models (downloads do not need the GPU)
pull qwen3.6:27b 19; pull gemma4:12b 8; pull gemma4:31b 20
say "disk after pulls: $(free_gb) GB free"
# 4. G1 with the big models when the GPU allows
"$OLLAMA" list | awk '{print $1}' | grep -qx qwen3.6:27b && g1 qwen3.6:27b 24000
"$OLLAMA" list | awk '{print $1}' | grep -qx gemma4:12b  && g1 gemma4:12b 12000
"$OLLAMA" list | awk '{print $1}' | grep -qx gemma4:31b  && g1 gemma4:31b 24000
say "=== overnight pipeline finished"
