@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Install Python 3.11 and follow README.md to set up .venv first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py --open %*
if errorlevel 1 pause
