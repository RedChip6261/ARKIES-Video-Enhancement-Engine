@echo off
REM ARKIES AVEE V1 desktop launcher for Windows.
REM Double-click this file to start the server, open the web UI and show the phone address.
setlocal
cd /d "%~dp0..\.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "app\desktop\avee_launcher.py" %*
) else (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 "app\desktop\avee_launcher.py" %*
  ) else (
    python "app\desktop\avee_launcher.py" %*
  )
)
if errorlevel 1 pause
