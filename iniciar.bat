@echo off
chcp 65001 > nul
title UKEREC - Reconocedor de Acordes de Ukelele
echo ======================================================
echo    Iniciando Reconocedor de Acordes de Ukelele...
echo ======================================================
.venv\Scripts\python.exe main.py %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Ocurrio un error al ejecutar la aplicacion.
    pause
)
