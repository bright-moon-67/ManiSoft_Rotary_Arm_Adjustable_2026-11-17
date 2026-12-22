@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Set up the Python 3.12 virtual environment first. See README.md.
    pause
    exit /b 1
)
if not defined NUMBA_NUM_THREADS set "NUMBA_NUM_THREADS=2"
if not defined OPENBLAS_NUM_THREADS set "OPENBLAS_NUM_THREADS=1"
".venv\Scripts\python.exe" -B web_server.py --open-browser %*
if errorlevel 1 pause
