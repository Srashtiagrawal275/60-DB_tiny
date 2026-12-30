@echo off
cd /d "%~dp0"
".venv310gpu\Scripts\python.exe" scripts\live_v5.py --backend cpu
if errorlevel 1 pause
