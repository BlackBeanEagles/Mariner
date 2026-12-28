@echo off
setlocal
cd /d "%~dp0"
set "LOG=%CD%\mariner-docker.log"
echo Mariner Docker verification %DATE% %TIME% > "%LOG%"
echo Checking Docker Desktop...
docker version --format "{{.Server.Version}}" >> "%LOG%" 2>&1
if not errorlevel 1 goto build
echo Waiting for the Linux engine...
docker desktop start --timeout 120 >> "%LOG%" 2>&1
docker version --format "{{.Server.Version}}" >> "%LOG%" 2>&1
if errorlevel 1 goto failed
:build
echo Building Mariner. First run may take several minutes.
echo Progress is logged to "%LOG%"
docker compose --progress plain build mariner >> "%LOG%" 2>&1
if errorlevel 1 goto failed
docker compose up --no-build --pull never -d --wait --wait-timeout 120 >> "%LOG%" 2>&1
if errorlevel 1 goto failed
docker compose ps >> "%LOG%" 2>&1
docker compose exec -T mariner python smoke.py >> "%LOG%" 2>&1
if errorlevel 1 goto failed
for /f "tokens=2 delims=:" %%P in ('docker compose port mariner 8000') do set "PORT=%%P"
if not defined PORT goto failed
curl.exe --fail --max-time 10 --silent --show-error "http://127.0.0.1:%PORT%/health" >> "%LOG%" 2>&1
if errorlevel 1 goto failed
echo.>> "%LOG%"
echo Published port verified on %PORT% >> "%LOG%"
echo Checks passed. Open http://127.0.0.1:%PORT%/
echo Run docker compose down in this folder to stop.
pause
exit /b 0
:failed
echo Docker startup or verification failed. See "%LOG%"
docker compose logs --tail 30 mariner >> "%LOG%" 2>&1
powershell.exe -NoProfile -Command "Get-Content -LiteralPath $env:LOG -Tail 20"
pause
exit /b 1
