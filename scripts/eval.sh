#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:?model}"; TASK="${2:?task}"; BUDGET="${3:-full}"; ALPHA="${4:-}"

case "$MODEL" in
  qwen3vl-8b) HF_ID=Qwen/Qwen3-VL-8B-Instruct ;;
  qwen3vl-4b) HF_ID=Qwen/Qwen3-VL-4B-Instruct ;;
  *) echo "unknown model: $MODEL" >&2; exit 2 ;;
esac

ARGS="pretrained=$HF_ID"
if [ "$BUDGET" = full ]; then
  TAG=baseline
else
  ARGS="$ARGS,budget=$BUDGET"; TAG="recap_t$BUDGET"
  if [ -n "$ALPHA" ]; then ARGS="$ARGS,alpha=$ALPHA"; TAG="${TAG}_a$ALPHA"; fi
fi

OUT="${RESULTS_ROOT:-$ROOT/results}/$MODEL/${TASK}__$TAG"
if compgen -G "$OUT/*/*_results.json" > /dev/null; then
  echo "[skip] $OUT exists"; exit 0
fi
mkdir -p "$OUT"
echo "[run] $MODEL $TASK $TAG -> $OUT"

export LMMS_EVAL_PLUGINS=recap_lmms TOKENIZERS_PARALLELISM=false
python -m accelerate.commands.launch --num_processes "${NUM_GPUS:-1}" --main_process_port $((20000 + RANDOM % 8000)) \
  -m lmms_eval --model qwen3_vl_recap --model_args "$ARGS" \
  --tasks "$TASK" --include_path "$ROOT/recap_lmms/tasks" \
  --batch_size 1 --log_samples --output_path "$OUT" 2>&1 | tee "$OUT/run.log"

SAMPLES="$(compgen -G "$OUT/*/*samples_${TASK}*.jsonl" | head -1 || true)"
if [ -z "$SAMPLES" ]; then
  echo "[error] lmms-eval wrote no samples; see $OUT/run.log" >&2; exit 1
fi
if [ "$TASK" = pope ]; then
  python "$ROOT/scripts/score_pope.py" "$SAMPLES" | tee "$OUT/pope_f1.txt"
fi
