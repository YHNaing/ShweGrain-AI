@echo off
title ShweGrain-AI Local Inspection Server
cd /d "%~dp0"

set "PY_EXE=python"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

if not exist "weights\best_shwegrain_convnext_small.pt" (
    echo [Setup] Downloading trained AI ensemble weights from GitHub Release v1.0.0...
    "%PY_EXE%" download_weights.py
)

echo ====================================================================
echo   ShweGrain-AI - Offline Myanmar Rice Quality Inspection Server
echo   Opening http://127.0.0.1:8000 in your browser...
echo ====================================================================
start "" "http://127.0.0.1:8000"
"%PY_EXE%" -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
