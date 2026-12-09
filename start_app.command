#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_SCRIPT="$SCRIPT_DIR/application/backend/app.py"

choose_python() {
  for candidate in \
    "/opt/anaconda3/bin/python" \
    "$(command -v python 2>/dev/null || true)" \
    "$(command -v python3 2>/dev/null || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      if "$candidate" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

PYTHON_BIN="$(choose_python || true)"
if [ -z "$PYTHON_BIN" ]; then
  echo "[Error] 未找到已安装 fastapi 和 uvicorn 的 Python 环境。"
  echo "请先运行: pip install -r \"$SCRIPT_DIR/application/requirements.txt\""
  exit 1
fi

export MPLCONFIGDIR="/tmp/mpl_iems5726"
cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" "$APP_SCRIPT" "$@"
