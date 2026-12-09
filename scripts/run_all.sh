#!/usr/bin/env bash
# Run the benchmark phases. Default: all of them (est. 3-4 h on a 4090, mostly the accuracy matrix).
#   ./scripts/run_all.sh                  # eval throughput vllm speed report
#   ./scripts/run_all.sh smoke            # every code path (batching, vLLM, speed) on a few clips, ~10 min
#   ./scripts/run_all.sh eval report      # just some phases
# Every step skips outputs that already exist, so re-running after a crash resumes.
# Logs: results/logs/<phase>.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
phases=("$@"); [ ${#phases[@]} -eq 0 ] && phases=(eval throughput vllm speed report)
PY="uv run --frozen python"
fail=0

run() {  # run <phase> <cmd...>   (tee to log, keep going on failure)
  local phase=$1; shift
  echo "[$(date +%T)] $phase: $*" | tee -a "results/logs/$phase.log"
  "$@" 2>&1 | tee -a "results/logs/$phase.log"
  local rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { echo "!! $phase step failed (rc=$rc), continuing" | tee -a "results/logs/$phase.log"; fail=1; }
}

for phase in "${phases[@]}"; do
  case $phase in
    smoke)       # every code path on a few clips (~10 min incl. downloads): transformers, batching, vLLM, speed
      run smoke $PY -m bench.run_eval --systems nordlyd-0.6b-ro nb-whisper-medium --limit 5 --tag smoke --overwrite
      run smoke $PY -m bench.run_eval --systems nordlyd-0.6b-ro nb-whisper-medium --datasets fleurs_nb --limit 8 \
        --batch-size 4 --tag smoke --overwrite
      run smoke $PY -m bench.run_eval --backend vllm --systems nordlyd-0.6b-ro --datasets fleurs_nb --limit 8 \
        --tag smoke --overwrite
      run smoke $PY -m bench.speed --systems nordlyd-0.6b-ro nb-whisper-medium --lengths 5 60 --reps 1 \
        --out results/speed.smoke.jsonl
      run smoke $PY -m bench.score --include-tags
      run smoke $PY -m bench.score --compare nordlyd-0.6b-ro nordlyd-0.6b-ro --backend transformers \
        --backend-b vllm --tag smoke ;;
    eval)        # accuracy + per-utterance latency: 13 systems x 3 sets, batch 1
      run eval $PY -m bench.run_eval ;;
    throughput)  # batched throughput on FLEURS
      for bs in 4 8 16 32; do
        run throughput $PY -m bench.run_eval --datasets fleurs_nb --batch-size $bs \
          --systems nordlyd-1.7b-ro nordlyd-0.6b-ro nb-whisper-large nb-whisper-large-distil-turbo-beta nb-whisper-medium \
          whisper-large-v3-turbo
      done ;;
    vllm)        # one process per model: vLLM does not release GPU memory reliably in-process
      for s in nordlyd-1.7b-ro nordlyd-0.6b-ro; do
        run vllm $PY -m bench.run_eval --backend vllm --systems $s
      done ;;
    speed)       # latency / VRAM vs audio length, 5 s ... 9 min
      [ -s results/speed.jsonl ] && mv results/speed.jsonl "results/speed.$(date +%s).bak.jsonl"
      run speed $PY -m bench.speed ;;
    report)
      run report $PY -m bench.score
      run report $PY -m bench.score --normalizer no_fillers
      {
        for pair in "nordlyd-1.7b-ro nb-whisper-large" "nordlyd-1.7b-vb nb-whisper-large-verbatim" \
                    "nordlyd-0.6b-ro nb-whisper-large" "nordlyd-0.6b-ro nb-whisper-medium" \
                    "nordlyd-0.6b-ro nb-whisper-large-distil-turbo-beta" "nordlyd-1.7b-ro nordlyd-0.6b-ro" \
                    "nordlyd-1.7b-ro whisper-large-v3" "nordlyd-0.6b-ro whisper-large-v3-turbo" \
                    "nb-whisper-large whisper-large-v3" "nordlyd-1.7b-vb nordlyd-1.7b-ro"; do
          $PY -m bench.score --compare $pair; echo
        done
        # backend parity: same model, transformers vs vLLM (should be ~0 pp, high % identical)
        $PY -m bench.score --compare nordlyd-1.7b-ro nordlyd-1.7b-ro --backend transformers --backend-b vllm
      } > results/comparisons.txt 2>results/logs/compare.err
      cat results/comparisons.txt
      run report $PY -m bench.plots ;;
    *) echo "unknown phase $phase (smoke eval throughput vllm speed report)"; exit 2 ;;
  esac
done
echo; echo "Done. Commit and push results/ so they can be analysed:  git add results && git commit -m 'results' && git push"
exit $fail
