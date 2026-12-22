@echo off
setlocal
cd /d "%~dp0"
set NUMBA_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=1
".venv\Scripts\python.exe" -B reach_server.py --mpc --open-browser %*
if errorlevel 1 pause
