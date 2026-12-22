@echo off
title Trust Local Dev HTTPS CA (DeepFake Detection FYP)
color 0A

cd /d "%~dp0"
py tls_cert.py
echo.
echo Adding local_dev_ca.crt to Windows Current User Trusted Root Store...
echo (Accept the Windows confirmation prompt to remove Chrome's "Not secure" warning.)
certutil -user -addstore Root "certs\local_dev_ca.crt"
echo.
pause
