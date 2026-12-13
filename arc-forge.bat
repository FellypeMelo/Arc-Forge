@echo off
setlocal
set ROOT_DIR=%~dp0
cd /d "%ROOT_DIR%"

if exist "%ROOT_DIR%venv\Scripts\python.exe" (
  set PYTHON_BIN=%ROOT_DIR%venv\Scripts\python.exe
) else if exist "%ROOT_DIR%.venv\Scripts\python.exe" (
  set PYTHON_BIN=%ROOT_DIR%.venv\Scripts\python.exe
) else (
  set PYTHON_BIN=python
)

set BIN=%ROOT_DIR%rust-ui\target\release\arc-forge-ui.exe
if not exist "%BIN%" (
  echo [Arc-Forge] Building Rust Web Gateway...
  pushd "%ROOT_DIR%rust-ui"
  cargo build --release --offline || cargo build --release
  popd
)

"%BIN%" --python-bin "%PYTHON_BIN%" --server-script "%ROOT_DIR%server.py" --models-dir "%ROOT_DIR%models" --outputs-dir "%ROOT_DIR%outputs" %*
