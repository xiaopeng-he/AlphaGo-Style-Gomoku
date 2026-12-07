@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE="
set "CLASSICAL_PYTHON="
for %%P in (
    "%~dp0.venv\Scripts\python.exe"
    "E:\Anaconda\python.exe"
    "%USERPROFILE%\anaconda3\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "python"
) do (
    if not defined PYTHON_EXE (
        "%%~P" -c "import numpy, pygame, onnxruntime" >nul 2>nul
        if not errorlevel 1 (
            set "PYTHON_EXE=%%~P"
        ) else if not defined CLASSICAL_PYTHON (
            "%%~P" -c "import numpy, pygame" >nul 2>nul
            if not errorlevel 1 set "CLASSICAL_PYTHON=%%~P"
        )
    )
)

if not defined PYTHON_EXE if defined CLASSICAL_PYTHON (
    echo [INFO] ONNX Runtime is unavailable. Using classical search.
    set "PYTHON_EXE=%CLASSICAL_PYTHON%"
)
if not defined PYTHON_EXE (
    echo [ERROR] No Python runtime with numpy and pygame was found.
    echo Tried: E:\Anaconda\python.exe, %%USERPROFILE%%\anaconda3, %%USERPROFILE%%\miniconda3, and python from PATH.
    echo Install the source dependencies: python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo [INFO] Using "%PYTHON_EXE%"
"%PYTHON_EXE%" main.py %*
if errorlevel 1 pause
