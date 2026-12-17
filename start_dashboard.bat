@echo off
title ShweGrain-AI Local Inspection Server
cd /d "%~dp0"

set "PY_EXE=python"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

"%PY_EXE%" run_local_server.py --open-browser
pause
