#!/usr/bin/env bash
# G1 with the chosen reader (Gemma 4 12B, 19 Nov 2026) on the requests of the 9 E3 variants.
# Detached; logs to logs/e3_variants.log. GPU check before each variant (needs 12 GB free; waits up to 4 h), nice 10.
set -uo pipefail
cd "$HOME/smm-hait"
exec >>logs/e3_variants.log 2>&1
export OLLAMA_HOST=127.0.0.1:11500 OLLAMA_MODELS="$HOME/ollama-local/models"
say() { echo "[$(date '+%F %T')] $*"; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc '0-9'; }
wait_gpu() { local w=0; while [ "$(gpu_free_mb)" -lt "$1" ]; do [ $w -ge 14400 ] && return 1; sleep 120; w=$((w+120)); done; }
say "=== E3 variant readings started"
bash llm/start_private_ollama.sh
for d in data/variants/e3_*; do
  if [ -f "$d/llm/g1_gemma4_12b.csv" ]; then say "done already: $d"; continue; fi
  wait_gpu 12000 || { say "SKIP $d (GPU busy)"; continue; }
  say "G1 gemma4:12b on $d (GPU free $(gpu_free_mb) MB)"
  nice -n 10 .venv/bin/python experiments/llm_precompute_g1.py --model gemma4:12b --data-dir "$d" | grep -E '"(n|valid_share|wall_seconds)"'
done
say "=== E3 variant readings finished"
