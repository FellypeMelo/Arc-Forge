#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -x "$ROOT_DIR/venv/bin/python" ]; then
  PYTHON_BIN="$ROOT_DIR/venv/bin/python"
elif [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON:-python3}"
fi

BIN="$ROOT_DIR/rust-ui/target/release/arc-forge-ui"
if [ ! -x "$BIN" ]; then
  echo "[Arc-Forge] Building Rust Web Gateway..."
  (cd "$ROOT_DIR/rust-ui" && cargo build --release --offline || cargo build --release)
fi

exec "$BIN" \
  --python-bin "$PYTHON_BIN" \
  --server-script "$ROOT_DIR/server.py" \
  --models-dir "$ROOT_DIR/models" \
  --outputs-dir "$ROOT_DIR/outputs" \
  "$@"
