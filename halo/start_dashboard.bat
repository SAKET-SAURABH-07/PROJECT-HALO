@echo off
setlocal
title PROJECT HALO - Hydrological Observatory Dashboard
cd /d "%~dp0"
set "MPLCONFIGDIR=%~dp0.cache"
set "PYTHONUTF8=1"

echo.
echo  ======================================================
echo   PROJECT HALO - Telemetry Observatory Dashboard
echo  ======================================================
echo.

REM 1. Locate Python (.venv first, then python in PATH, then py -3)
set "PY_CMD="
if exist "%~dp0.venv\Scripts\python.exe" (
    set PY_CMD="%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if not errorlevel 1 (
        set PY_CMD=python
    ) else (
        where py >nul 2>&1
        if not errorlevel 1 (
            set PY_CMD=py -3
        )
    )
)

if not defined PY_CMD (
    echo  [ERROR] Python 3 was not found on this device.
    echo  Please install Python 3.10+ from https://www.python.org/downloads/
    echo  Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo  Using Python: %PY_CMD%

REM 2. Check if required packages are installed
%PY_CMD% -c "import fastapi, uvicorn, jinja2, websockets, torch, numpy, pandas, sklearn" >nul 2>&1
if not errorlevel 1 goto :launch

echo.
echo  [INFO] First-time setup: installing required Python libraries...
echo  This only runs once and requires an internet connection.
echo.

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo  Creating local virtual environment ^(.venv^)...
    %PY_CMD% -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo  [ERROR] Failed to create .venv. Check Python installation.
        pause
        exit /b 1
    )
    set PY_CMD="%~dp0.venv\Scripts\python.exe"
)

%PY_CMD% -m pip install --upgrade pip
%PY_CMD% -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo  [ERROR] Dependency installation failed. Check internet connection.
    pause
    exit /b 1
)

:launch
echo.
echo  Starting FastAPI + WebSocket Server...
echo  Dashboard URL: http://127.0.0.1:8000
echo  Press Ctrl+C to stop the server.
echo.

REM Open browser automatically after 2 seconds
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"

%PY_CMD% -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level info
if errorlevel 1 (
    echo.
    echo  [ERROR] Server stopped unexpectedly ^(port 8000 may already be in use^).
    pause
)
endlocal
