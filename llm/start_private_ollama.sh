#!/usr/bin/env bash
# Start a private, user-space Ollama (no sudo) for the LLM step, separate from the shared service.
#   - binary:  ~/ollama-local/bin/ollama        (official release v0.40.16, SHA-256 verified)
#   - models:  ~/ollama-local/models            (own model store)
#   - port:    127.0.0.1:11500                  (the shared Ollama stays on 11434)
# Usage:  bash llm/start_private_ollama.sh        (idempotent: does nothing if already running)
set -euo pipefail
BASE="$HOME/ollama-local"
TARBALL="$BASE/dl/ollama-linux-amd64.tar.zst"
export OLLAMA_HOST=127.0.0.1:11500
export OLLAMA_MODELS="$BASE/models"
mkdir -p "$OLLAMA_MODELS" "$BASE/logs"

if curl -s -m 3 "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
  echo "private Ollama already running: $(curl -s http://$OLLAMA_HOST/api/version)"; exit 0
fi
if [ ! -x "$BASE/bin/ollama" ]; then
  cd "$BASE/dl"
  grep -E "[ */]ollama-linux-amd64\.tar\.zst$" sha256sum.txt > want.txt   # the release file lists "./name"
  sha256sum -c want.txt                       # stop here if the download is not exactly the release file
  tar --zstd -xf "$TARBALL" -C "$BASE"
fi
nohup "$BASE/bin/ollama" serve > "$BASE/logs/serve.log" 2>&1 &
for i in $(seq 1 30); do
  sleep 1
  if curl -s -m 2 "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
    echo "private Ollama started: $(curl -s http://$OLLAMA_HOST/api/version) on $OLLAMA_HOST"; exit 0
  fi
done
echo "private Ollama did not start; see $BASE/logs/serve.log"; tail -20 "$BASE/logs/serve.log"; exit 1
