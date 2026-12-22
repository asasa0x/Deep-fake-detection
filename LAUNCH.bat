@echo off
setlocal enabledelayedexpansion
title Deepfake Detection System - Launch
color 0B
chcp 65001 > nul

echo.
echo =========================================================
echo      DEEPFAKE DETECTION SYSTEM  --  AUTO LAUNCHER
echo =========================================================
echo.
echo  [1/2]  Checking local HTTPS trust and starting AI Server on port 5000...
echo.

pushd "%~dp0backend"
py tls_cert.py --check-trust >nul 2>&1
if !errorlevel! equ 2 (
    echo  [TLS] First-time HTTPS setup -- click YES on the Windows security popup...
    certutil -user -addstore Root "certs\local_dev_ca.crt"
    echo.
)
popd

:: Start HTTPS Flask server in a separate window
start "AI Backend Flask HTTPS :5000" cmd /k "cd /d "%~dp0backend" && py run.py"

:: Wait 4 seconds for Flask to bind to port 5000
timeout /t 4 /nobreak > nul

echo  [2/2]  Opening Web App via HTTPS in Chrome...
echo.

:: Try Chrome paths one by one
set "URL=https://localhost:5000/index.html"
set "CHROME_EXE="

if exist "C:\Program Files\Google\Chrome\Application\chrome.exe" (
    set "CHROME_EXE=C:\Program Files\Google\Chrome\Application\chrome.exe"
    goto :open_chrome
)
if exist "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe" (
    set "CHROME_EXE=C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"
    goto :open_chrome
)
if exist "%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe" (
    set "CHROME_EXE=%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
    goto :open_chrome
)

:: Chrome not found — open default browser
echo  [OK]  Chrome not found. Opening in default browser...
start "" "%URL%"
goto :done

:open_chrome
echo  [OK]  Web App opened in Chrome!
start "" "!CHROME_EXE!" "!URL!"

:done
echo.
echo =========================================================
echo   System Online (HTTPS Encrypted)!
echo.
echo   Web App   --^>  https://localhost:5000/index.html
echo   Health    --^>  https://localhost:5000/health
echo.
echo   Note: Run backend\trust_local_ca.bat once to trust Local Dev CA in Chrome.
echo   To stop: close the AI Backend Flask HTTPS server window.
echo =========================================================
echo.
pause
endlocal
