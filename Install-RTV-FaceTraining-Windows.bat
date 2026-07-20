@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "PYW=.venv\Scripts\pythonw.exe"

echo ============================================================
echo RTV-FaceTraining - Windows automatic installer
echo ============================================================
echo.

if not exist "%PY%" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv ".venv"
    ) else (
        where python >nul 2>nul
        if errorlevel 1 (
            echo ERROR: Python 3.10 or newer is required.
            echo Install Python from https://www.python.org/downloads/windows/
            pause
            exit /b 1
        )
        python -m venv ".venv"
    )
    if errorlevel 1 goto failed
)

call "%PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto failed
call "%PY%" -m pip install -r "requirements.txt"
if errorlevel 1 goto failed

call "%PY%" -c "from PyQt6.QtWidgets import QApplication; print('PyQt6 interface ready')"
if errorlevel 1 goto failed

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    echo NVIDIA GPU detected. Installing CUDA PyTorch...
    call "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
) else (
    echo No NVIDIA GPU detected. Installing CPU PyTorch...
    call "%PY%" -m pip install torch
)
if errorlevel 1 (
    echo Preferred PyTorch package failed; trying the default PyPI build...
    call "%PY%" -m pip install torch
)
if errorlevel 1 goto failed

if not exist "data" mkdir "data"
if not exist "models" mkdir "models"

if not exist "models\face_landmarker.task" (
    echo Downloading the MediaPipe face landmarker model...
    call "%PY%" -c "from urllib.request import urlretrieve; urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task', r'models\face_landmarker.task')"
    if errorlevel 1 goto failed
)

echo Checking trainer files...
call "%PY%" -m py_compile ^
 "app\rtv_app.py" ^
 "engine\align.py" "engine\anatomy.py" "engine\build_passes.py" ^
 "engine\cluster.py" "engine\colour.py" "engine\compose.py" ^
 "engine\dataset.py" "engine\detect.py" "engine\harvest.py" ^
 "engine\model.py" "engine\preview.py" "engine\quiet.py" ^
 "engine\train.py" "engine\train_char.py" "engine\train_char_passes.py"
if errorlevel 1 goto failed

echo.
echo Installation complete. Starting RTV-FaceTraining...
start "RTV-FaceTraining" "%PYW%" "app\rtv_app.py"
exit /b 0

:failed
echo.
echo INSTALLATION FAILED. Read the error above, then run this installer again.
pause
exit /b 1
