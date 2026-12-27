@echo off
setlocal
cd /d "%~dp0"
if not defined MARINER_PORT set "MARINER_PORT=8000"
docker compose up --build --detach --wait --wait-timeout 120
if errorlevel 1 goto failed
docker compose exec -T mariner python smoke.py
if errorlevel 1 goto failed
echo Open http://127.0.0.1:%MARINER_PORT%/
echo Run docker compose down in this folder to stop.
pause
exit /b 0
:failed
echo Check Docker Desktop and see DEPLOYMENT.md for troubleshooting.
docker compose logs --tail 30 mariner
pause
exit /b 1
