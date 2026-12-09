#!/usr/bin/env bash
# Start the interactive transcription server (bench/serve.py) on this machine.
#   ./scripts/serve.sh                         # GPU node: CUDA, 127.0.0.1:8765
#   ./scripts/serve.sh --device mps            # Apple Silicon Mac
#   ./scripts/serve.sh --preload nordlyd-1.7b-ro nb-whisper-large
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"  # non-interactive ssh
export PYTHONUNBUFFERED=1
exec uv run --frozen python -m bench.serve "$@"
