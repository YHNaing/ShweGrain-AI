@echo off
title ShweGrain-AI Mobile HTTPS Tunnel
cd /d "%~dp0"

echo ====================================================================
echo   ShweGrain-AI — Mobile Phone HTTPS Link (Cloudflare Quick Tunnel)
echo   Works on any iPhone / Android (Wi-Fi or 4G/5G Mobile Data)
echo   Look for the "https://....trycloudflare.com" link below!
echo ====================================================================

if not exist ".tools\cloudflared.exe" (
    echo Downloading official Cloudflare Tunnel binary...
    if not exist ".tools" mkdir ".tools"
    curl.exe -L -o ".tools\cloudflared.exe" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
)

".tools\cloudflared.exe" tunnel --no-autoupdate --url http://127.0.0.1:8001
pause
