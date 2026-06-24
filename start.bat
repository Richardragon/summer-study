@echo off
setlocal
set "PROJECT_DIR=%~dp0"
set "PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"

if not exist "%PYTHON%" set "PYTHON=%PROJECT_DIR%..\.venv-translate\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Python environment not found.
  echo See README.md for environment setup instructions.
  pause
  exit /b 1
)

cd /d "%PROJECT_DIR%"
echo Starting concrete damage recognition system...
echo Open http://127.0.0.1:7860/ in your browser.
"%PYTHON%" app.py
pause

