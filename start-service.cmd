@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\AppData\Local\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=python"
if exist ".venv-service\Scripts\python.exe" (
  ".venv-service\Scripts\python.exe" -c "import service.app,uvicorn" >nul 2>&1
  if not errorlevel 1 set "PY=.venv-service\Scripts\python.exe"
)
"%PY%" -c "import service.app,uvicorn" >nul 2>&1
if not errorlevel 1 goto run
if not exist ".venv-service\Scripts\python.exe" (
  "%PY%" -m venv .venv-service
  if errorlevel 1 goto failed
)
set "PY=.venv-service\Scripts\python.exe"
"%PY%" -m pip install -r requirements-service.txt
if errorlevel 1 goto failed
:run
echo MARINER AI - Open http://127.0.0.1:8000/docs after startup. Press Ctrl+C to stop.
"%PY%" -m service
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start the service. See SERVICE.md for setup and troubleshooting.
pause
exit /b 1
