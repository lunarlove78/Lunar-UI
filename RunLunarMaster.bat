@echo off
setlocal
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

rem Starts Lunar. Installing and updating is Install-Update.bat's job, which
rem writes this marker last and starts Lunar itself once it is done.
if not exist "%ROOT%\.venv\.lunar-ready" (
    echo [Lunar] Not installed yet. Installing first...
    call "%ROOT%\Install-Update.bat" %*
    exit /b
)

rem ---------------------------------------------------------------------
rem Everything Lunar creates lives inside this folder. Nothing is written
rem to %USERPROFILE%, %LOCALAPPDATA% or the system temp directory.
rem ---------------------------------------------------------------------
set "UV_CACHE_DIR=%ROOT%\.runtime\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\.runtime\python"
set "UV_PROJECT_ENVIRONMENT=%ROOT%\.venv"
set "UV_PYTHON_PREFERENCE=only-managed"
set "TMP=%ROOT%\tmp"
set "TEMP=%ROOT%\tmp"
set "HF_HOME=%ROOT%\cache\huggingface"
set "TORCH_HOME=%ROOT%\cache\torch"
set "XDG_CACHE_HOME=%ROOT%\cache"

if not exist "%ROOT%\tmp" mkdir "%ROOT%\tmp"
if not exist "%ROOT%\cache" mkdir "%ROOT%\cache"

echo [Lunar] Starting...
"%ROOT%\.runtime\uv\uv.exe" run --no-sync python launch.py %*
if errorlevel 1 goto :fail_run

endlocal
exit /b 0

:fail_run
echo.
echo [Lunar] Lunar exited with an error. See the messages above.
echo         If something is missing, Install-Update.bat repairs the install.
echo.
pause
endlocal
exit /b 1
