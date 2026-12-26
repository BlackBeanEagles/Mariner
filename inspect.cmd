@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\AppData\Local\Programs\Python\Python312\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m src.fetch
if errorlevel 1 goto failed
"%PY%" -m src.sample
if errorlevel 1 goto failed
"%PY%" -m src.audit
if errorlevel 1 goto failed
echo Review reports\annotation_samples before conversion.
pause
exit /b 0
:failed
echo Inspection stopped. Review the errors above.
pause
exit /b 1

