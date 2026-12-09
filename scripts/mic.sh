#!/usr/bin/env bash
# Microphone testing from a laptop (macOS or Linux).
#
#   scripts/mic.sh <ssh-host> [mic.py options]   start the server on the GPU node over ssh, tunnel it, record here
#   scripts/mic.sh --local    [mic.py options]   run the server on this machine (Apple Silicon: MPS)
#   scripts/mic.sh            [mic.py options]   just the client, for a server you started yourself
#
# The server's output (uv installs, model downloads with progress bars, model loading, each request) is shown in
# this terminal. Models named with --systems are downloaded and loaded before the prompt appears.
#
# Env: NB_REMOTE_DIR (repo path on the node, default ~/nordlyd-transcription-testing), NB_PORT (8765),
#      NB_SERVE_ARGS (extra args for bench.serve, e.g. "--device cpu" or "--max-loaded 6").
# Examples:
#   scripts/mic.sh --local --systems nordlyd-0.6b-ro,nordlyd-1.7b-ro
#   scripts/mic.sh gpu-box --systems nordlyd-1.7b-ro,nb-whisper-large --lang nno
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${NB_PORT:-8765}
REMOTE_DIR=${NB_REMOTE_DIR:-'~/nordlyd-transcription-testing'}
URL="http://127.0.0.1:$PORT"

mode=client
if [ $# -gt 0 ] && [ "$1" = "--local" ]; then mode=local; shift
elif [ $# -gt 0 ] && [[ "$1" != -* ]]; then mode=remote; host=$1; shift; fi

command -v uv >/dev/null || { echo "uv not found: brew install uv  (or curl -LsSf https://astral.sh/uv/install.sh | sh)" >&2; exit 1; }

if [ "$mode" != client ] && curl -fsS "$URL/systems" >/dev/null 2>&1; then
  echo "== port $PORT already has a server; using it (set NB_PORT to start another)"
  mode=client
fi

# --systems a,b  ->  --preload a b   (so downloads/loading happen now, visibly, not on the first take)
systems="" prev=""
for arg in "$@"; do
  case $arg in --systems=*) systems=${arg#--systems=} ;; esac
  [ "$prev" = "--systems" ] && systems=$arg
  prev=$arg
done
preload=""
[ -n "$systems" ] && preload="--preload ${systems//,/ }"

if [ "$mode" != client ]; then
  # The server reads stdin from a fifo that this script holds open on fd 3. When the script exits, fd 3
  # closes, the server sees EOF (--exit-on-stdin-eof) and stops; over ssh the EOF is forwarded to the node.
  tmp=$(mktemp -d)
  fifo="$tmp/stdin"
  mkfifo "$fifo"
  if [ "$mode" = remote ]; then
    echo "== starting server on $host in $REMOTE_DIR, tunnelled to $URL"
    ssh -o ExitOnForwardFailure=yes -L "$PORT:127.0.0.1:$PORT" "$host" \
      "cd $REMOTE_DIR && NB_PORT=$PORT ./scripts/serve.sh --exit-on-stdin-eof $preload ${NB_SERVE_ARGS:-}" <"$fifo" &
  else
    echo "== starting local server on $URL (first run: uv installs the environment, then models download)"
    # shellcheck disable=SC2086
    NB_PORT=$PORT ./scripts/serve.sh --exit-on-stdin-eof $preload ${NB_SERVE_ARGS:-} <"$fifo" &
  fi
  srv=$!
  exec 3>"$fifo"
  cleanup() { exec 3>&-; echo "== stopping server"; wait "$srv" 2>/dev/null || true; rm -rf "$tmp"; }
  trap cleanup EXIT

  echo "== waiting for the server (installs, downloads and model loading print above; Ctrl-C to abort)"
  until curl -fsS "$URL/systems" >/dev/null 2>&1; do
    kill -0 "$srv" 2>/dev/null || { echo "== server exited before it was ready; see its output above" >&2; exit 1; }
    sleep 1
  done
  echo "== server ready"
fi

uv run mic/mic.py --server "$URL" "$@"
