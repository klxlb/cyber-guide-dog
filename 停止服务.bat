@echo off
chcp 65001 >nul
title Stop Guide Vision Service
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\stop-service.ps1"
echo.
timeout /t 3 >nul
