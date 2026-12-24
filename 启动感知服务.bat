@echo off
chcp 65001 >nul
title Cyber Guide Dog - PC service (close this window to stop)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found in this folder.
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"

echo.
echo service stopped.
pause
