@echo off
cd /d "%~dp0"
if exist "..\.venv310gpu\Scripts\python.exe" (
  "..\.venv310gpu\Scripts\python.exe" -B local_demo.py
) else (
  python -B local_demo.py
)
if errorlevel 1 pause
