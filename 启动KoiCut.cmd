@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m koicut
if errorlevel 1 pause
