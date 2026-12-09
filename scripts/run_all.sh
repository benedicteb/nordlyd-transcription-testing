#!/usr/bin/env bash
# Run the benchmark phases. Default: all of them (est. 5-6 h on an RTX 4090; most of it is `eval`).
#   ./scripts/run_all.sh                    # eval ct2 throughput vllm speed report
#   ./scripts/run_all.sh smoke              # every code path on a few clips (~15 min incl. CT2 conversion)
#   ./scripts/run_all.sh eval report        # just some phases
# Every step skips outputs that already exist, so re-running after a crash resumes.
# Logs: results/logs/<phase>.log. Exit code is non-zero if any step failed.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
phases=("$@"); [ ${#phases[@]} -eq 0 ] && phases=(eval ct2 throughput vllm speed report)
PY="uv run --frozen python"
fail=0
WHISPER_FAST=(nb-whisper-large nb-whisper-large-distil-turbo-beta whisper-large-v3-turbo)
WHISPER_CT2=(nb-whisper-large nb-whisper-large-distil-turbo-beta nb-whisper-medium whisper-large-v3 whisper-large-v3-turbo)

run() {  # run <phase> <cmd...>   (output to terminal and log; keep going on failure)
  local phase=$1; shift
  echo "[$(date +%T)] $phase: $*" | tee -a "results/logs/$phase.log"
  "$@" 2>&1 | tee -a "results/logs/$phase.log"
  local rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { echo "!! $phase step failed (rc=$rc), continuing" | tee -a "results/logs/$phase.log"; fail=1; }
}

for phase in "${phases[@]}"; do
  case $phase in
    smoke)
      S="--tag smoke --overwrite"
      run smoke $PY -m bench.run_eval --systems nordlyd-0.6b-ro nb-whisper-medium qwen3-asr-0.6b --limit 5 $S
      run smoke $PY -m bench.run_eval --systems nordlyd-1.7b-ro-beam5 nb-whisper-large-beam5 --datasets fleurs_nb --limit 3 $S
      run smoke $PY -m bench.run_eval --systems nordlyd-0.6b-ro nb-whisper-medium --datasets fleurs_nb --limit 8 --batch-size 8 $S
      run smoke $PY -m bench.run_eval --backend ct2 --systems nb-whisper-medium --datasets fleurs_nb npsc_nn --limit 5 $S
      run smoke $PY -m bench.run_eval --backend ct2 --systems nb-whisper-medium --datasets fleurs_nb --limit 8 --batch-size 8 $S
      run smoke $PY -m bench.run_eval --backend vllm --systems nordlyd-0.6b-ro --datasets fleurs_nb --limit 8 $S
      run smoke $PY -m bench.speed --systems nordlyd-0.6b-ro nb-whisper-medium --lengths 5 60 --reps 1 --variants 1 \
        --out results/speed.smoke.jsonl
      run smoke $PY -m bench.speed --backend ct2 --systems nb-whisper-medium --lengths 5 60 --reps 1 --variants 1 \
        --out results/speed.smoke.jsonl
      run smoke $PY -m bench.score --include-tags --comparisons-tag smoke
      run smoke $PY -m bench.analyze --tag smoke ;;
    eval)        # accuracy, translation, hallucination probe; per-utterance latency. Every system, batch 1
      run eval $PY -m bench.run_eval ;;
    ct2)         # Whisper on the CTranslate2 engine (faster-whisper): parity + latency, batch 1
      run ct2 $PY -m bench.run_eval --backend ct2 --systems "${WHISPER_CT2[@]}" --datasets fleurs_nb npsc_nb npsc_nn ;;
    throughput)  # batched throughput on FLEURS, both engines
      for bs in 4 8 16 32; do
        run throughput $PY -m bench.run_eval --datasets fleurs_nb --batch-size $bs \
          --systems nordlyd-1.7b-ro nordlyd-0.6b-ro nb-whisper-medium "${WHISPER_FAST[@]}"
        run throughput $PY -m bench.run_eval --backend ct2 --datasets fleurs_nb --batch-size $bs \
          --systems nb-whisper-medium "${WHISPER_FAST[@]}"
      done ;;
    vllm)        # one process per model: vLLM does not release GPU memory reliably in-process
      for s in nordlyd-1.7b-ro nordlyd-0.6b-ro; do
        run vllm $PY -m bench.run_eval --backend vllm --systems $s --datasets fleurs_nb npsc_nb npsc_nn
      done ;;
    speed)       # latency / VRAM / long-form WER vs audio length (resumable)
      run speed $PY -m bench.speed
      run speed $PY -m bench.speed --backend ct2 --systems "${WHISPER_FAST[@]}" ;;
    report)
      run report $PY -m bench.score
      run report $PY -m bench.analyze
      run report $PY -m bench.plots ;;
    *) echo "unknown phase $phase (smoke eval ct2 throughput vllm speed report)"; exit 2 ;;
  esac
done
echo
[ $fail -ne 0 ] && echo "Some steps FAILED: see results/logs/. Re-run the phase to resume."
echo "To share results: git add results && git commit -m 'results' && git push"
exit $fail
