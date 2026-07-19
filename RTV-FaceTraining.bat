@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    call "%~dp0Install-RTV-FaceTraining-Windows.bat"
    exit /b %errorlevel%
)

if not exist "data" mkdir "data"
if not exist "models" mkdir "models"
start "RTV-FaceTraining" ".venv\Scripts\pythonw.exe" "app\rtv_app.py"
exit /b 0
