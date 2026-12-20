@echo off
setlocal
cd /d "%~dp0"
title Local GPT-2 Chatbot [CPU]

echo ==============================================================================
echo                 LOCAL GPT-2 INTERACTIVE CHATBOT LAUNCHER
echo ==============================================================================
echo.

if not exist "%~dp0venv\Scripts\python.exe" (
    echo [!] Local virtual environment not found in %~dp0venv
    echo [*] Creating isolated venv now...
    python -m venv "%~dp0venv"
    if errorlevel 1 (
        echo [*] Retrying venv creation with py launcher...
        py -m venv "%~dp0venv"
    )
    if not exist "%~dp0venv\Scripts\python.exe" (
        echo.
        echo [ERROR] Failed to create virtual environment.
        echo Please ensure Python 3.10+ is installed and on your PATH.
        echo.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created.
    echo [*] Installing required packages from requirements.txt...
    "%~dp0venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to install requirements.
        echo.
        pause
        exit /b 1
    )
    echo [OK] Installation complete.
    echo.
)

if not exist "%~dp0chat.py" (
    echo [ERROR] Could not find "chat.py" in %~dp0!
    echo.
    pause
    exit /b 1
)

echo [*] Activating virtual environment...
call "%~dp0venv\Scripts\activate.bat"

echo [*] Launching chat session...
echo.

python "%~dp0chat.py"

if errorlevel 1 (
    echo.
    echo ==============================================================================
    echo [ERROR] The chatbot exited with an error code: %errorlevel%
    echo ==============================================================================
    pause
    exit /b %errorlevel%
)

echo.
echo ==============================================================================
echo Chat session closed cleanly.
echo ==============================================================================
echo Press any key to exit...
pause >nul