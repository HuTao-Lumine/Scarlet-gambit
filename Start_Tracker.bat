@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   Silver Palace - Scarlet Gambit Deck Tracker
echo ==================================================
echo.

REM 1. Prefer local virtual environment if already created
if exist ".venv\Scripts\pythonw.exe" (
    echo Starting Tracker ^(using .venv^)...
    start "" ".venv\Scripts\pythonw.exe" main.py %*
    exit /b 0
)

REM 2. Check if Python is available in PATH
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10+ was not found in PATH!
    echo Please download Python from: https://www.python.org/downloads/
    echo Remember to check "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

REM 3. Fast check (~50ms) whether required packages are already installed globally
python -c "import importlib.util, sys; mods=('cv2','numpy','mss','easyocr','pynput','win32gui'); sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)" >nul 2>&1
if not errorlevel 1 (
    echo Starting Tracker...
    start "" pythonw main.py %*
    exit /b 0
)

REM 4. First-time setup: create .venv and install dependencies from requirements.txt
echo Required libraries were not found. Setting up virtual environment ^(.venv^)...
echo This only runs once and may take a few minutes ^(downloading PyTorch ^& EasyOCR^).
echo.
python -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

echo.
echo Setup complete! Starting Tracker...
start "" ".venv\Scripts\pythonw.exe" main.py %*
exit /b 0
