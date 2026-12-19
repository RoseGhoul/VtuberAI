@echo off
title Sai Local VTuber Studio
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
if errorlevel 1 (
    echo.
    echo Server exited with an error. Press any key to close...
    pause >nul
)
