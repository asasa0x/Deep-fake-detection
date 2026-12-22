@echo off
title Deepfake Detection - AI Backend Server
color 0B

echo =======================================================
echo      Deepfake Detection AI Backend Server
echo =======================================================
echo.

cd /d "%~dp0"
py tls_cert.py --check-trust >nul 2>&1
if not %ERRORLEVEL%==2 goto :run_server
echo.
echo [TLS] First-time HTTPS setup: trusting Local Dev CA in Windows...
echo [TLS] Click YES on the Windows security popup to remove Chrome's warning permanently.
certutil -user -addstore Root "certs\local_dev_ca.crt"
echo.
:run_server
py run.py

echo.
pause
