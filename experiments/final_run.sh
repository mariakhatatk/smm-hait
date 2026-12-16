#!/usr/bin/env bash
# Final runs on the evaluation seeds (1000-1049), from the design-lock commit da638a2 (19 Nov 2026).
# Detached; logs to logs/final_run.log. nice 10; n_jobs from config (8). CPU only.
# Order: E0, E1, E2, E5, E8, E7 (timing, sequential), E4 Morris, then E4 Sobol on the 4 parameters with
# the largest Morris mu* for task success (rule fixed before the run, ODD §8.3). E3 runs separately once
# the variant LLM readings exist.
set -uo pipefail
cd "$HOME/smm-hait"
exec >>logs/final_run.log 2>&1
PY="nice -n 10 .venv/bin/python"
say() { echo "[$(date '+%F %T')] $*"; }
mkdir -p results/final
say "=== final runs started (lock commit da638a2)"
# provenance: checksums of the code actually run
find sim experiments llm configs tests data/generator figures -maxdepth 1 -type f \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" \) | sort | xargs -d "\n" md5sum > results/final/code_manifest.md5
sha256sum data/smm_task_performance_v2.csv data/task_requests.csv llm/outputs/g1_gemma4_12b.csv >> results/final/code_manifest.md5
echo "lock_commit da638a247630b663f1f86d679af312f576d9db2d; started $(date -Is)" > results/final/LOCK.txt
run() { say "START $*"; $PY "$@" | tail -40; say "END $* (exit ${PIPESTATUS[0]})"; }
run experiments/e0_ai_learning.py
for e in E1 E2 E5 E8; do run experiments/final.py --exp $e; done
run experiments/e7_scaling.py
run experiments/e4_sensitivity.py --method morris --r 20 --seeds 3
TOP=$(.venv/bin/python -c "import pandas as pd; t=pd.read_csv('results/final/E4/morris_all_indices.csv'); print(' '.join(t[t.metric=='success'].nlargest(4,'mu_star').parameter))")
say "Sobol parameters (top 4 by Morris mu*, success): $TOP"
run experiments/e4_sensitivity.py --method sobol --params $TOP --N 256 --seeds 3
say "=== final runs finished"
