#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LLAMA_BIN="${LLAMA_BIN:-$(command -v llama-server || true)}"
HOST="${LLAMA_HOST:-127.0.0.1}"
PORT="${LLAMA_PORT:-8080}"

if [[ -z "$LLAMA_BIN" || ! -x "$LLAMA_BIN" ]]; then
    echo "llama-server not found in PATH" >&2
    exit 1
fi

MODEL_PATH="$("$HERE/.venv/bin/python" - <<'PY'
from huggingface_hub import hf_hub_download

print(
    hf_hub_download(
        repo_id="saidutta69/LFM2.5-8B-A1B-heretic",
        filename="LFM2.5-8B-A1B-heretic-Q4_K_M.gguf",
    )
)
PY
)"

echo "Starting llama.cpp server with $MODEL_PATH"
echo "Listening on http://$HOST:$PORT"

exec "$LLAMA_BIN" \
    -m "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    -c 8192 \
    -np 1 \
    -ngl 99 \
    --n-cpu-moe 8 \
    -fa on \
    --jinja \
    "$@"
