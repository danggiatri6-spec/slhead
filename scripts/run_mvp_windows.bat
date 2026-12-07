@echo off
setlocal
cd /d "%~dp0.."
where python >nul 2>nul || (echo Python 3.11+ is required.& pause & exit /b 1)
where npm >nul 2>nul || (echo Node.js 20+ with npm is required.& pause & exit /b 1)
python -m pip install -e ".[api]" || (echo Python dependency installation failed.& pause & exit /b 1)
if not exist "apps\web\node_modules" (
  pushd apps\web
  call npm install || (popd & echo Web dependency installation failed.& pause & exit /b 1)
  popd
)
start "SLHead API" cmd /k "cd /d ""%CD%"" && python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000"
start "SLHead Editor" cmd /k "cd /d ""%CD%\apps\web"" && npm run dev"
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:5173
endlocal
