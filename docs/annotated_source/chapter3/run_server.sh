#!/usr/bin/env bash
# ============================================================================
# 注释副本：chapter3/run_server.sh
# 模块定位：Chapter 3 服务器一键入口
# 状态标记：服务器主入口
# 核心职责：preflight → 全测试 → run_pair，支持 smoke/resume 和日志追加
# 技术路径：预检 -> baseline/block-MS 配对运行 -> 汇总与产物核验
# 输入/输出：smoke 只验证链路；正式论文证据必须来自非 smoke 运行。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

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

# 【关键阶段】启动 Python 子流程；其参数共同构成实验配置。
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
