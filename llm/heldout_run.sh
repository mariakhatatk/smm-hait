#!/usr/bin/env bash
# E6 held-out wording test: run I1 (embedding) and G1 with the three LLMs on data/task_requests_heldout.csv.
# Detached and logged to logs/heldout.log. GPU check before each model (nice 10).
set -uo pipefail
cd "$HOME/smm-hait"
exec >>logs/heldout.log 2>&1
export OLLAMA_HOST=127.0.0.1:11500 OLLAMA_MODELS="$HOME/ollama-local/models"
OLLAMA="$HOME/ollama-local/bin/ollama"
say() { echo "[$(date '+%F %T')] $*"; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc '0-9'; }
wait_gpu() { local w=0; while [ "$(gpu_free_mb)" -lt "$1" ]; do [ $w -ge 14400 ] && return 1; sleep 120; w=$((w+120)); done; }
say "=== held-out run started"
bash llm/start_private_ollama.sh
"$OLLAMA" list | awk '{print $1}' | grep -q "^nomic-embed-text" || "$OLLAMA" pull nomic-embed-text >/dev/null
nice -n 10 .venv/bin/python experiments/llm_precompute_g1.py --embedding nomic-embed-text --heldout | tail -12
for m in gemma4:e4b:10000 gemma4:12b:12000 qwen3.6:27b:24000; do
  name=${m%:*}; need=${m##*:}
  wait_gpu "$need" || { say "SKIP $name (GPU busy)"; continue; }
  say "G1 held-out $name (GPU free $(gpu_free_mb) MB)"
  nice -n 10 .venv/bin/python experiments/llm_precompute_g1.py --model "$name" --heldout | tail -12
done
say "=== held-out run finished"
