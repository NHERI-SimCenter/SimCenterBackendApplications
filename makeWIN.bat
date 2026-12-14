@echo off
setlocal enabledelayedexpansion

:: makeWIN.bat -- Build the SimCenter backend applications on Windows (MSVC + Ninja + Conan 2)
::                and install them into .\applications
::
:: Prerequisites:
::   - Visual Studio 2022 with the C++ workload (vcvars64.bat), ninja on PATH
::   - Conan 2 on PATH (optionally from a python venv, see PYTHON_VENV)
::   - Intel MKL for LAPACK (nataf_gsa), either:
::       a) Intel oneAPI installed -> ONEAPI_SETVARS is called, or
::       b) MKLROOT already set, e.g. CI:  pip install mkl-devel
::            set MKLROOT=<python prefix>\Library
::            set BLA_VENDOR=Intel10_64_dyn
::
:: Usage:
::   makeWIN.bat            -- build (keeps build dir)
::   makeWIN.bat --wipe     -- delete build dir first

:: =====================================================================
:: CONFIG -- adjust for your machine; each can be overridden by setting the
::           env variable before calling (as CI does)
:: =====================================================================
if not defined VCVARS          set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined ONEAPI_SETVARS  set "ONEAPI_SETVARS=C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
if not defined PYTHON_VENV     set "PYTHON_VENV=%USERPROFILE%\python_env\python3.12-conan"
if not defined DAKOTA_VERSION  set "DAKOTA_VERSION=624"
:: =====================================================================

set "CONAN_PROFILE=default"
set "BUILD_DIR=build"
set "OUTPUT_DIR=applications"
set "WIPE=FALSE"

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--wipe" goto :arg_wipe
if /i "%~1"=="-w"     goto :arg_wipe
echo Unknown argument: %~1
echo Usage: %~nx0 [--wipe^|-w]
exit /b 1
:arg_wipe
set "WIPE=TRUE"
shift
goto :parse_args
:args_done

:: ---- Python venv with conan (optional) ----

if exist "%PYTHON_VENV%\Scripts\activate.bat" (
    call "%PYTHON_VENV%\Scripts\activate.bat"
    echo Python virtual environment activated: %PYTHON_VENV%
)

where conan >nul 2>&1
if errorlevel 1 (
    echo FAIL: 'conan' not found on PATH. Please install Conan 2.
    exit /b 1
)

:: ---- MKL (LAPACK for nataf_gsa) ----

if defined MKLROOT (
    echo Using MKLROOT=!MKLROOT!
) else if exist "%ONEAPI_SETVARS%" (
    call "%ONEAPI_SETVARS%"
    echo Intel oneAPI environment set.
) else (
    echo FAIL: no MKL. Install Intel oneAPI ^(ONEAPI_SETVARS^) or set MKLROOT, e.g. pip install mkl-devel
    exit /b 1
)

:: ---- MSVC environment (oneAPI setvars may already have done this) ----

where cl >nul 2>&1
if errorlevel 1 (
    if not exist "%VCVARS%" (
        echo FAIL: vcvars64.bat not found at !VCVARS!
        exit /b 1
    )
    call "%VCVARS%"
)

where ninja >nul 2>&1
if errorlevel 1 (
    echo FAIL: ninja not found on PATH. Install it, e.g. choco install ninja, or add the VS CMake tools component.
    exit /b 1
)

:: ---- Wipe ----

if "%WIPE%"=="TRUE" if exist "%BUILD_DIR%" (
    echo Cleaning up old build directory...
    rmdir /s /q "%BUILD_DIR%"
)

:: ---- Conan install ----

echo.
echo Running conan install...
echo.
conan install . --output-folder="%BUILD_DIR%" --build missing -s build_type=Release -pr "%CONAN_PROFILE%" -c tools.cmake.cmaketoolchain:generator=Ninja -c tools.cmake.cmaketoolchain:user_presets=""
if errorlevel 1 (
    echo FAIL: Conan install failed.
    exit /b 1
)

:: ---- CMake configure ----

echo.
echo Configuring CMake...
echo.

:: Hide preset files: Conan-generated Ninja presets carry an architecture field CMake rejects.
if exist CMakePresets.json     ren CMakePresets.json     CMakePresets.json.bak
if exist CMakeUserPresets.json ren CMakeUserPresets.json CMakeUserPresets.json.bak

cmake -B "%BUILD_DIR%" -S . ^
    -G Ninja ^
    -DCMAKE_TOOLCHAIN_FILE="%BUILD_DIR%\conan_toolchain.cmake" ^
    -DDAKOTA_VERSION=%DAKOTA_VERSION% ^
    -DCMAKE_BUILD_TYPE=Release
set "CMAKE_STATUS=%ERRORLEVEL%"

if exist CMakePresets.json.bak     ren CMakePresets.json.bak     CMakePresets.json
if exist CMakeUserPresets.json.bak ren CMakeUserPresets.json.bak CMakeUserPresets.json

if not "%CMAKE_STATUS%"=="0" (
    echo FAIL: CMake configure failed.
    exit /b 1
)

:: ---- Build and install ----

echo.
echo Building...
echo.
cmake --build "%BUILD_DIR%"
if errorlevel 1 (
    echo FAIL: CMake build failed.
    exit /b 1
)

cmake --install "%BUILD_DIR%" --prefix "%OUTPUT_DIR%"
if errorlevel 1 (
    echo FAIL: CMake install failed.
    exit /b 1
)

echo.
echo Backend installed in %CD%\%OUTPUT_DIR%
echo.
exit /b 0
