@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run.py %*
    goto :done
)

where python >nul 2>nul
if %errorlevel%==0 (
    python run.py %*
    goto :done
)

py -3 run.py %*

:done
echo.
pause
