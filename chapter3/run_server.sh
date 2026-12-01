#!/usr/bin/env bash
set -euo pipefail

CHAPTER3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$CHAPTER3_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT}"
DEVICE="${DEVICE:-cuda:0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESUME="${RESUME:-0}"
SMOKE="${SMOKE:-0}"
RUN_ID="${RUN_ID:-c3_pair_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="$CHAPTER3_DIR/artifacts/server_logs"
LOG_FILE="$LOG_DIR/${RUN_ID}.log"

mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "[chapter3] RESUME must be 0 or 1" >&2
  exit 2
fi
if [[ "$SMOKE" != "0" && "$SMOKE" != "1" ]]; then
  echo "[chapter3] SMOKE must be 0 or 1" >&2
  exit 2
fi

if [[ "$RESUME" == "1" && -f "$LOG_FILE" ]]; then
  echo "[chapter3] resume invocation" | tee -a "$LOG_FILE"
  echo "[chapter3] project_root=$PROJECT_ROOT" | tee -a "$LOG_FILE"
else
  echo "[chapter3] project_root=$PROJECT_ROOT" | tee "$LOG_FILE"
fi
echo "[chapter3] data_root=$DATA_ROOT device=$DEVICE num_workers=$NUM_WORKERS" | tee -a "$LOG_FILE"
echo "[chapter3] run_id=$RUN_ID resume=$RESUME smoke=$SMOKE" | tee -a "$LOG_FILE"

"$PYTHON_BIN" -m chapter3.preflight \
  --data-root "$DATA_ROOT" \
  --device "$DEVICE" 2>&1 | tee -a "$LOG_FILE"

"$PYTHON_BIN" -m unittest discover -s chapter3/tests -v 2>&1 | tee -a "$LOG_FILE"

PAIR_ARGS=(
  -m chapter3.run_pair
  --run-id "$RUN_ID"
  --data-root "$DATA_ROOT"
  --device "$DEVICE"
  --num-workers "$NUM_WORKERS"
  --generation-jobs 1
)
if [[ "$RESUME" == "1" ]]; then
  PAIR_ARGS+=(--resume)
fi
if [[ "$SMOKE" == "1" ]]; then
  PAIR_ARGS+=(--smoke)
fi

"$PYTHON_BIN" "${PAIR_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "[chapter3] completed pair_report=$CHAPTER3_DIR/artifacts/runs/$RUN_ID/pair_report.json" | tee -a "$LOG_FILE"
