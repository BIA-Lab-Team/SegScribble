@echo off
REM SegScribble launcher for Windows.
REM   First run: creates a private Python environment in .venv and installs the requirements.
REM   Usage:     run_segscribble.bat [path\to\dataset_folder]
REM   With no argument it opens the data folder next to this file (created if missing).
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto launch

echo Setting up SegScribble (first run only)...
set "PY="
for %%V in (3.12 3.11 3.10) do (
    if not defined PY (
        py -%%V -c "import tkinter" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys, tkinter; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo ERROR: Could not find Python 3.10, 3.11 or 3.12 with Tkinter.
    echo Install Python 3.12 from https://www.python.org/downloads/ ^(not the Microsoft Store version^),
    echo then run this file again.
    pause
    exit /b 1
)
echo Using: %PY%
%PY% -m venv .venv || goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
echo Setup complete.

:launch
set "DATA=%~1"
if "%DATA%"=="" set "DATA=%~dp0data"
if not exist "%DATA%" mkdir "%DATA%"
".venv\Scripts\python.exe" -m SegScribble "%DATA%"
if errorlevel 1 pause
exit /b 0

:fail
echo.
echo Setup failed. Delete the .venv folder and try again, or see README.md.
if exist ".venv" rmdir /s /q ".venv"
pause
exit /b 1
