@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%" || exit /b 1

set "HF_HOME=%ROOT%\cache\hf"
set "TORCH_HOME=%ROOT%\cache\torch"
set "UV_CACHE_DIR=%ROOT%\cache\uv"
set "PIP_CACHE_DIR=%ROOT%\cache\pip"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "VENV_PY=%ROOT%\venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo.
    echo LunarTrain is not installed yet: %VENV_PY% is missing.
    echo Run install.bat first.
    echo.
    exit /b 1
)

if not exist "%ROOT%\cache\hf"    mkdir "%ROOT%\cache\hf"
if not exist "%ROOT%\cache\torch" mkdir "%ROOT%\cache\torch"
if not exist "%ROOT%\runs"        mkdir "%ROOT%\runs"

"%VENV_PY%" -m app.server --open-browser %*
exit /b %ERRORLEVEL%
