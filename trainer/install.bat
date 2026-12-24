@echo off
setlocal EnableDelayedExpansion
rem ============================================================
rem  LunarTrain installer / updater  (idempotent, re-runnable)
rem  Everything stays inside this folder. Nothing is written to
rem  the user profile.
rem ============================================================

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%" || exit /b 1

if /I "%~1"=="--dependencies" goto :dependencies

where git.exe >nul 2>&1
if errorlevel 1 (
    echo FAIL: Git for Windows is required. Install it, then re-run install.bat.
    exit /b 1
)

rem This entire block is parsed before pull can replace install.bat.
rem Re-enter the updated file so its new dependency steps run this time too.
if exist "%ROOT%\.git" (
    echo Updating LunarTrain ^(git pull --ff-only^)
    git -C "%ROOT%" pull --ff-only
    if errorlevel 1 (
        echo FAIL: LunarTrain update failed. Check the remote, local changes,
        echo       and branch history, then re-run install.bat.
        goto :fail
    )
    call "%ROOT%\install.bat" --dependencies
    exit /b !ERRORLEVEL!
)

echo No LunarTrain Git checkout found; skipping app update ^(ZIP install^).

:dependencies
set "UV_EXE=%ROOT%\bin\uv.exe"
set "UV_CACHE_DIR=%ROOT%\cache\uv"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\bin\python"
set "UV_TOOL_DIR=%ROOT%\cache\uv-tools"
set "UV_TOOL_BIN_DIR=%ROOT%\bin\uv-tool-bin"
set "UV_NO_MODIFY_PATH=1"
set "VENV=%ROOT%\venv"
set "VENV_PY=%VENV%\Scripts\python.exe"
set "PIP_CACHE_DIR=%ROOT%\cache\pip"
set "HF_HOME=%ROOT%\cache\hf"
set "TORCH_HOME=%ROOT%\cache\torch"
set "PYTHONUTF8=1"

set "UV_URL=https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"

if not exist "%ROOT%\bin"   mkdir "%ROOT%\bin"
if not exist "%ROOT%\cache" mkdir "%ROOT%\cache"
if not exist "%UV_CACHE_DIR%" mkdir "%UV_CACHE_DIR%"
if not exist "%UV_PYTHON_INSTALL_DIR%" mkdir "%UV_PYTHON_INSTALL_DIR%"

echo.
echo === LunarTrain install/update ===
echo Root: %ROOT%
echo.

rem ---------- 1. uv ----------
if exist "%UV_EXE%" (
    echo [1/7] uv already present, skipping download.
) else (
    echo [1/7] Downloading uv from %UV_URL%
    where curl.exe >nul 2>&1
    if errorlevel 1 (
        echo    FAIL: curl.exe not found. Windows 10 1803+ ships curl; install it or place uv.exe in bin\.
        goto :fail
    )
    "%SystemRoot%\System32\curl.exe" -L --fail --retry 3 -o "%ROOT%\bin\uv.zip" "%UV_URL%"
    if errorlevel 1 (
        echo    FAIL: could not download uv.
        goto :fail
    )
    echo    Extracting uv.zip
    "%SystemRoot%\System32\tar.exe" -xf "%ROOT%\bin\uv.zip" -C "%ROOT%\bin"
    if errorlevel 1 (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Force -Path '%ROOT%\bin\uv.zip' -DestinationPath '%ROOT%\bin'"
        if errorlevel 1 (
            echo    FAIL: could not extract uv.zip.
            goto :fail
        )
    )
    del /q "%ROOT%\bin\uv.zip" >nul 2>&1
    if not exist "%UV_EXE%" (
        echo    FAIL: uv.exe not found after extraction.
        goto :fail
    )
)
"%UV_EXE%" --version
if errorlevel 1 ( echo    FAIL: uv.exe is not runnable. & goto :fail )

rem ---------- 2. venv ----------
rem The venv runs Python 3.11 (Pillow 13 and the patched filelock need it).
rem A venv from an older install on another Python is rebuilt; it holds only
rem installed packages, so nothing of the user's is lost.
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [2/7] venv is not on Python 3.11; rebuilding it.
        rmdir /s /q "%VENV%"
        if exist "%VENV%" ( echo    FAIL: could not remove the old venv. Close LunarTrain and re-run. & goto :fail )
    )
)
if exist "%VENV_PY%" (
    echo [2/7] venv already present on Python 3.11, skipping creation.
) else (
    echo [2/7] Creating venv with Python 3.11
    "%UV_EXE%" venv "%VENV%" --python 3.11
    if errorlevel 1 ( echo    FAIL: uv venv failed. & goto :fail )
)
if not exist "%VENV_PY%" ( echo    FAIL: %VENV_PY% missing. & goto :fail )

rem ---------- 3. sd-scripts ----------
where git.exe >nul 2>&1
if errorlevel 1 (
    echo [3/7] FAIL: git is not installed or not on PATH.
    echo        Install Git for Windows from https://git-scm.com/download/win
    echo        then re-run install.bat.
    goto :fail
)
if exist "%ROOT%\sd-scripts\.git" (
    echo [3/7] Updating sd-scripts ^(git pull --ff-only^)
    git -C "%ROOT%\sd-scripts" pull --ff-only
    if errorlevel 1 (
        echo    FAIL: git pull --ff-only failed. The sd-scripts checkout may have
        echo          local changes or diverged. Resolve it or delete sd-scripts\ and re-run.
        goto :fail
    )
) else (
    if exist "%ROOT%\sd-scripts" (
        echo    FAIL: sd-scripts\ exists but is not a git checkout. Remove it and re-run.
        goto :fail
    )
    echo [3/7] Cloning kohya-ss/sd-scripts ^(branch main^)
    git clone --branch main https://github.com/kohya-ss/sd-scripts "%ROOT%\sd-scripts"
    if errorlevel 1 ( echo    FAIL: git clone failed. & goto :fail )
)

rem ---------- 4. torch ----------
rem CUDA 13.0 wheels need an NVIDIA driver from 580 or later.
echo [4/7] Installing torch 2.14.1 + torchvision 0.29.1 ^(cu130^)
"%UV_EXE%" pip install --python "%VENV_PY%" torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
if errorlevel 1 ( echo    FAIL: torch install failed. & goto :fail )

rem ---------- 5. sd-scripts requirements ----------
echo [5/7] Installing sd-scripts requirements
pushd "%ROOT%\sd-scripts"
"%UV_EXE%" pip install --python "%VENV_PY%" -r requirements.txt
if errorlevel 1 ( popd & echo    FAIL: sd-scripts requirements install failed. & goto :fail )
popd

rem ---------- 6. app requirements ----------
echo [6/7] Installing LunarTrain app requirements
"%UV_EXE%" pip install --python "%VENV_PY%" -r "%ROOT%\app\requirements.txt"
if errorlevel 1 ( echo    FAIL: app requirements install failed. & goto :fail )

rem ---------- 7. verify ----------
echo [7/7] Verifying torch / CUDA
"%VENV_PY%" -c "import torch;print('torch',torch.__version__);print('cuda_available',torch.cuda.is_available());print('cuda_build',torch.version.cuda);print('device',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
if errorlevel 1 ( echo    FAIL: torch import/verification failed. & goto :fail )

for /f "delims=" %%a in ('git -C "%ROOT%\sd-scripts" rev-parse --short HEAD') do set "SDREV=%%a"

echo.
echo ================= OK =================
echo LunarTrain install/update completed.
echo sd-scripts commit: %SDREV%
echo venv: %VENV%
echo ======================================
exit /b 0

:fail
echo.
echo ================ FAIL ================
echo LunarTrain install/update did NOT complete. See the error above.
echo ======================================
exit /b 1
