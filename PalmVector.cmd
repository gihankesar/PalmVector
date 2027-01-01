@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m scripts.desktop
if errorlevel 1 pause
