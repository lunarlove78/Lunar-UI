@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

rem ---------------------------------------------------------------------
rem Installs everything, or updates it, then starts Lunar. Safe to run again
rem at any time. Three steps:
rem   1. the latest version from GitHub
rem   2. generation and tagging: uv, Python 3.12 and PyTorch, in .venv
rem   3. training: Python 3.11, PyTorch and sd-scripts, in trainer\
rem Your models, outputs, config\user.yaml and saved training presets are
rem never part of it, and nothing is written outside this folder.
rem ---------------------------------------------------------------------

rem Set when the updated copy of this file is taking over from the old one.
if defined LUNAR_PULLED goto :install

echo.
echo [Lunar] 1/3 Checking for updates...
if not exist ".git" (
    echo [Lunar] This folder did not come from "git clone", so it cannot update
    echo         itself. Installing the version that is here.
    goto :install
)
where git >nul 2>nul
if errorlevel 1 (
    echo [Lunar] Git is not installed, so there is no update and no training.
    echo         Get it from https://git-scm.com/download/win and run this again.
    goto :install
)
for /f "delims=" %%b in ('git rev-parse --abbrev-ref HEAD') do set "BRANCH=%%b"
for /f "delims=" %%h in ('git rev-parse --short HEAD') do set "BEFORE=%%h"
git fetch --quiet origin
if errorlevel 1 (
    echo [Lunar] Could not reach GitHub. Keeping the version that is here.
    goto :install
)

rem The update may replace this very file, and cmd reads a batch file as it
rem goes. This is one block, which is read whole before it runs, and it ends
rem in exit: the new copy does the installing.
(
    rem fast-forward only: an update never rewrites or merges over local edits
    git merge --ff-only "origin/%BRANCH%"
    if errorlevel 1 (
        echo.
        echo [Lunar] ERROR: the update could not be applied cleanly. Nothing was changed.
        echo         This folder has edits to Lunar's own files, or commits GitHub
        echo         does not have. The files in question:
        git status --short --untracked-files=no
        echo.
        pause
        exit /b 1
    )
    for /f "delims=" %%h in ('git rev-parse --short HEAD') do set "AFTER=%%h"
    if not "%BEFORE%"=="!AFTER!" (
        echo [Lunar] Updated %BEFORE% to !AFTER!. What changed:
        git --no-pager log --oneline "%BEFORE%..!AFTER!"
    )
    set "LUNAR_PULLED=1"
    call "%~f0" %*
    exit /b
)

:install
set "LUNAR_PULLED="

echo.
echo [Lunar] 2/3 Generation and tagging ^(the first time downloads about 3 GB^)...
rem Windows' own curl and tar by path: Git's tar, if it comes first on PATH,
rem takes the D: in a path for a server name.
rem Scoped, so that the training installer below does not inherit any of it.
setlocal
set "UV_CACHE_DIR=%ROOT%\.runtime\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\.runtime\python"
set "UV_PROJECT_ENVIRONMENT=%ROOT%\.venv"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_NO_MODIFY_PATH=1"
set "TMP=%ROOT%\tmp"
set "TEMP=%ROOT%\tmp"
set "UV=%ROOT%\.runtime\uv\uv.exe"

if not exist "%ROOT%\.runtime\uv" mkdir "%ROOT%\.runtime\uv"
if not exist "%ROOT%\tmp" mkdir "%ROOT%\tmp"

if not exist "%UV%" (
    "%SystemRoot%\System32\curl.exe" -L --fail --retry 3 -o "%ROOT%\tmp\uv.zip" "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
    if errorlevel 1 goto :fail_download
    "%SystemRoot%\System32\tar.exe" -xf "%ROOT%\tmp\uv.zip" -C "%ROOT%\.runtime\uv"
    if errorlevel 1 goto :fail_extract
    del /q "%ROOT%\tmp\uv.zip"
)
if not exist "%UV%" goto :fail_extract

"%UV%" sync
if errorlevel 1 goto :fail_sync
echo ready> "%ROOT%\.venv\.lunar-ready"
endlocal

echo.
echo [Lunar] 3/3 Training ^(the first time downloads about 3 GB more^)...
rem Generation must still start when this fails. The marker is written last,
rem and a failed update leaves the working install in use.
call "%ROOT%\trainer\install.bat" --dependencies
if errorlevel 1 (
    echo.
    echo [Lunar] The training side did not install or update. See the messages above.
    echo         Everything else works. Run Install-Update.bat to try again.
) else (
    echo ready> "%ROOT%\trainer\venv\.lunar-ready"
)

echo.
echo [Lunar] Done. From now on, start Lunar with RunLunarMaster.bat.
call "%ROOT%\RunLunarMaster.bat" %*
exit /b

:fail_download
echo.
echo [Lunar] ERROR: could not download uv. Check your internet connection.
goto :halt

:fail_extract
echo.
echo [Lunar] ERROR: could not extract uv into .runtime\uv
goto :halt

:fail_sync
echo.
echo [Lunar] ERROR: "uv sync" failed. See the messages above. If Lunar is
echo         running, close it first.
goto :halt

:halt
echo.
pause
exit /b 1
