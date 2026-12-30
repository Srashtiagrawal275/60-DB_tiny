@echo off
cd /d "%~dp0"
".venv310gpu\Scripts\python.exe" scripts\review_live_v5.py
if errorlevel 1 pause
