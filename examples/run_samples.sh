#!/usr/bin/env bash
# 依次把 examples/ 下的样例提交给预检服务并打印结果。
# 01~04 提交到 /precheck；05（带 modifications）提交到 /precheck/batch。
# 用法: ./examples/run_samples.sh [BASE_URL]   （默认 http://localhost:8000）
set -euo pipefail

BASE="${1:-http://localhost:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for f in "$HERE"/*.json; do
  echo "=== $(basename "$f") ==="
  if grep -q '"modifications"' "$f"; then
    ENDPOINT="/precheck/batch"
  else
    ENDPOINT="/precheck"
  fi
  curl -sS -X POST "$BASE$ENDPOINT" \
    -H 'Content-Type: application/json' \
    --data @"$f" | python3 -m json.tool --no-ensure-ascii
  echo
done
