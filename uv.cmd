@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

set "UV_CACHE_DIR=%CD%\.tools\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\.tools\python"
set "UV_PYTHON_BIN_DIR=%CD%\.tools\python-bin"
set "UV_PYTHON_NO_REGISTRY=1"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_MANAGED_PYTHON=1"
set "UV_SYSTEM_CERTS=1"
set "UV_PROJECT_ENVIRONMENT=%CD%\.venv"
set "IPYTHONDIR=%CD%\.tools\ipython"
set "JUPYTER_CONFIG_DIR=%CD%\.tools\jupyter\config"
set "JUPYTER_DATA_DIR=%CD%\.tools\jupyter\data"
set "JUPYTER_RUNTIME_DIR=%CD%\.tools\jupyter\runtime"
set "MPLCONFIGDIR=%CD%\.tools\matplotlib"

if exist "%CD%\.tools\uv\uv.exe" (
    "%CD%\.tools\uv\uv.exe" %*
) else (
    where.exe uv.exe >nul 2>nul
    if errorlevel 1 (
        echo uv.exe was not found. See README.md for setup instructions. 1>&2
        popd
        exit /b 1
    )
    uv.exe %*
)

set "UV_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %UV_EXIT_CODE%
