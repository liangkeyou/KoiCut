@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m inkcut
if errorlevel 1 pause
