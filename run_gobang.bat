@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE="
for %%P in (
    "%~dp0.venv\Scripts\python.exe"
    "E:\Anaconda\python.exe"
    "%USERPROFILE%\anaconda3\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "python"
) do (
    if not defined PYTHON_EXE (
        "%%~P" -c "import numpy, pygame" >nul 2>nul
        if not errorlevel 1 set "PYTHON_EXE=%%~P"
    )
)

if not defined PYTHON_EXE (
    echo [ERROR] No Python runtime with numpy and pygame was found.
    echo Tried: E:\Anaconda\python.exe, %%USERPROFILE%%\anaconda3, %%USERPROFILE%%\miniconda3, and python from PATH.
    echo Install or enable the dependencies first: pip install pygame numpy
    pause
    exit /b 1
)

echo [INFO] Using "%PYTHON_EXE%"
"%PYTHON_EXE%" main.py %*
if errorlevel 1 pause
