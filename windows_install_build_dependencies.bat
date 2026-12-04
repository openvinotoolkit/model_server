::
:: Copyright (c) 2024 Intel Corporation
::
:: Licensed under the Apache License, Version 2.0 (the "License");
:: you may not use this file except in compliance with the License.
:: You may obtain a copy of the License at
::
::      http:::www.apache.org/licenses/LICENSE-2.0
::
:: Unless required by applicable law or agreed to in writing, software
:: distributed under the License is distributed on an "AS IS" BASIS,
:: WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
:: See the License for the specific language governing permissions and
:: limitations under the License.
::

:: %1 First parameter is the --output_user_root value on c:\ drive - bazel uses this, we want to install dependencies per build there
:: %2 Second parameter is the --expunge flag - when set to 1 we will force reinstall c:\opt dependencies - default 0
@echo off
setlocal EnableExtensions EnableDelayedExpansion
:: Need to set shorter build paths for bazel cache for too long commands in mediapipe compilation
:: We expect a first script argument to be "PR-XXXX" number passed here from jenkins so that a tmp directory will be created
IF "%~1"=="" (
    echo No argument provided. Using default opt path
    set "output_user_root=opt"
) ELSE (
    echo Argument provided: Using install path %1
    set "output_user_root=%1"
)
IF "%2"=="1" (
    echo Argument provided: Using expunge = %2
    set "expunge=1"
) ELSE (
    echo No argument provided. Using default expunge = 0
    set "expunge=0"
)

IF "%3"=="1" (
    echo Argument provided: Enable ENABLE_INTEGRITYCHECK = 1
    set "ENABLE_INTEGRITYCHECK=1"
) ELSE (
    echo No argument provided. Using default ENABLE_INTEGRITYCHECK = 0
    set "ENABLE_INTEGRITYCHECK=0"
)

set "BAZEL_SHORT_PATH=C:\%output_user_root%"
set "opt_install_dir=C:\opt"

:: Python 314 needs to be first in the windows path, as well as MSYS tools
set "CMAKE_BIN_DIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
set "CMAKE_BIN=%CMAKE_BIN_DIR%\cmake.exe"
set "setPath=C:\opt;C:\opt\Python314\;C:\opt\Python314\Scripts\;%CMAKE_BIN_DIR%;%SystemRoot%\System32;C:\opt\msys64\usr\bin\;%PATH%;"
set "PYTHONHOME=C:\opt\Python314"
set "PYTHONPATH="
:: Ensure the Windows Python interpreter wins over any MSYS/shim Python during CMake configure steps.
set "PATH=%setPath%"

if defined GITHUB_TOKEN (
    if not defined GIT_CONFIG_COUNT set "GIT_CONFIG_COUNT=0"
    set "GIT_CONFIG_KEY_!GIT_CONFIG_COUNT!=url.https://x-access-token:!GITHUB_TOKEN!@github.com/.insteadOf"
    set "GIT_CONFIG_VALUE_!GIT_CONFIG_COUNT!=https://github.com/"
    set /a GIT_CONFIG_COUNT+=1 >nul
)

:: Bazel compilation settings
set "VS_2022_BT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
IF /I EXIST "%VS_2022_BT%" goto :msvc_bt ELSE goto :msvc_error

:msvc_error
echo [ERROR] Required MSVC compiler not installed
goto :exit_build_error
:msvc_bt
echo [INFO] Using MSVC %VS_2022_BT%
set "BAZEL_VS=%VS_2022_BT%"

:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: Check directories
IF /I EXIST %BAZEL_SHORT_PATH% (
    echo [INFO] directory exists %BAZEL_SHORT_PATH%
) ELSE (
    mkdir %BAZEL_SHORT_PATH%
    if !errorlevel! neq 0 exit /b !errorlevel!
)

IF /I EXIST %opt_install_dir% (
    echo [INFO] directory exists %opt_install_dir%
) ELSE (
    mkdir %opt_install_dir%
    if !errorlevel! neq 0 exit /b !errorlevel!
)

::::::::::::::::::::::: Msys bash
echo Installing msys ...
set "bash_path=%opt_install_dir%\msys64\usr\bin\bash.exe"
set "msys_path=%opt_install_dir%\msys64\"
set "msys_url=https://github.com/msys2/msys2-installer/releases/download/2024-07-27/msys2-x86_64-20240727.exe"
set "msys_exe=msys2-x86_64-20240727.exe"
set "msys_install=%opt_install_dir%\%msys_exe%"
IF /I EXIST %bash_path% (
    if %expunge% EQU 1 (goto :install_msys) else (
        echo [INFO] Msys bash already installed in: %bash_path%
    )
) ELSE (
    :install_msys
    IF /I EXIST %msys_path% (
        rmdir /S /Q %msys_path%
        if !errorlevel! neq 0 exit /b !errorlevel!
    )
    IF /I NOT EXIST %msys_install% (
        curl -L -o "%msys_install%" "%msys_url%"
        if !errorlevel! neq 0 exit /b !errorlevel!
    )

    start "Installing_msys" %msys_install% in --confirm-command --accept-messages --root %msys_path%
    for /l %%i in (1,1,200) do (
        echo Timeout iteration: %%i
        tasklist /NH | c:\Windows\SysWOW64\find.exe /i "%msys_exe%" > nul
        if !errorlevel! neq 0 (
            echo Process "%msys_exe%" finished
            goto msys_install_finished
        ) else (
            echo Process "%msys_exe%" in progress ...
            ping 1.1.1.1 -n 3 > nul
        )
    )

    taskkill /f /t /im %msys_exe%
    if !errorlevel! neq 0 exit /b !errorlevel!
    :msys_install_finished
    echo [INFO] Msys installed in: %msys_path%
)

:: GNU Make is required to run Linux-style Makefile targets (for example: make style, make sdl-check)
:: on the Windows developer machine when using the MSYS2 toolchain that this script installs.
set "msys_make=%msys_path%\usr\bin\make.exe"
IF /I EXIST %msys_make% (
    echo [INFO] GNU Make already installed in: %msys_make%
) ELSE (
    echo [INFO] Installing GNU Make and required POSIX utilities in MSYS2...
    "%msys_path%\usr\bin\pacman.exe" --noconfirm --sync --refresh --needed make python util-linux
    if !errorlevel! neq 0 exit /b !errorlevel!
    echo [INFO] GNU Make and required MSYS utilities installed in: %msys_make%
)

:: Always refresh the MSYS2 package database before further tooling use to avoid stale package metadata
:: and the interactive Y/N pacman prompts that occur when the repo snapshot is out-of-date.
"%msys_path%\usr\bin\pacman.exe" --noconfirm --sync --refresh --sysupgrade
if !errorlevel! neq 0 (
    echo [ERROR] MSYS2 package refresh failed. This usually means the bundled MSYS2 snapshot is stale or the network/proxy cannot reach the repository mirrors.
    exit /b !errorlevel!
)

:: NASM is required for optimized OpenCV assembly builds on Windows.
"%msys_path%\usr\bin\pacman.exe" --noconfirm --sync --needed nasm
if !errorlevel! neq 0 (
    echo [ERROR] NASM installation failed.
    exit /b !errorlevel!
)

:: Set default OV_USE_BINARY if not set
if "%OV_USE_BINARY%"=="" (
    set "OV_USE_BINARY=1"
)

set "genai_workspace=C:\\\\opt\\\\openvino\\\\runtime"
set "genai_new_workspace=C:\\%output_user_root%\\openvino\\runtime"
:: Replace path to GenAi in ovms WORKSPACE file
if "!output_user_root!" neq "opt" (
    powershell -Command "(gc -Path WORKSPACE) -replace '%genai_workspace%', '%genai_new_workspace%' | Set-Content -Path WORKSPACE"
    if !errorlevel! neq 0 exit /b !errorlevel!
)


:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: Install in c:\PR-XXXX\ section started - once per build, reinstalled only with expunge clean :::::::::::::::::::::::::::::::::: 
:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

:: Load dependency version defaults from shared versions.mk (only sets variables not already in environment).
:: Each line is "VAR ?= VALUE": token 1 = name, token 2 = ?= (skipped), token 3 = value.
for /f "usebackq eol=# tokens=1,3" %%A in ("%~dp0versions.mk") do (
    call :setifempty "%%A" "%%B"
)
echo [INFO]   OV_USE_BINARY=%OV_USE_BINARY%
echo [INFO]   OV_BRANCH=%OV_BRANCH%
echo [INFO]   OV_TOKENIZERS_BRANCH=%OV_TOKENIZERS_BRANCH%
echo [INFO]   OV_GENAI_BRANCH=%OV_GENAI_BRANCH%
echo [INFO]   OV_REPO=%OV_REPO%
echo [INFO]   OV_GENAI_REPO=%OV_GENAI_REPO%
echo [INFO]   OV_TOKENIZERS_REPO=%OV_TOKENIZERS_REPO%
echo [INFO]   GENAI_PACKAGE_URL_WINDOWS=%GENAI_PACKAGE_URL_WINDOWS%
echo [INFO]   GENAI_PACKAGE_SHA256_WINDOWS=%GENAI_PACKAGE_SHA256_WINDOWS%

echo [INFO] OV_USE_BINARY=%OV_USE_BINARY%
IF "%OV_USE_BINARY%"=="0" (
    goto :install_openvino_from_src
)


::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: GENAI/OPENVINO install from ZIP - reinstalled per build trigger
:: Set GENAI_PACKAGE_URL from versions.mk value (loaded above) if not already set by the environment
if "%GENAI_PACKAGE_URL%"=="" (
    set "GENAI_PACKAGE_URL=%GENAI_PACKAGE_URL_WINDOWS%"
)
if "%GENAI_PACKAGE_URL%"=="" (
    echo [ERROR] GENAI_PACKAGE_URL is not set. Ensure versions.mk was loaded or set GENAI_PACKAGE_URL/GENAI_PACKAGE_URL_WINDOWS in the environment.
    exit /b 1
)
if "%GENAI_PACKAGE_SHA256%"=="" (
    set "GENAI_PACKAGE_SHA256=%GENAI_PACKAGE_SHA256_WINDOWS%"
)
if "%GENAI_PACKAGE_SHA256%"=="" (
    echo [ERROR] GENAI_PACKAGE_SHA256 is not set.
    exit /b 1
)

:: Extract genai_ver from GENAI_PACKAGE_URL (filename)
for %%F in ("%GENAI_PACKAGE_URL%") do set "genai_ver=%%~nxF"

:: Extract genai_dir from genai_ver (filename without extension)
for %%F in ("%genai_ver%") do set "genai_dir=%%~nF"

set "genai_zip=%BAZEL_SHORT_PATH%\%genai_ver%"

echo [INFO] Installing GenAI: %genai_dir% ...
:: Download GenAi
IF /I EXIST %genai_zip% (
    if %expunge% EQU 1 (
        del /S /Q "%genai_zip%"
        if !errorlevel! neq 0 exit /b !errorlevel!
        curl -L -o "%genai_zip%" "%GENAI_PACKAGE_URL%"
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else ( echo [INFO] file exists %genai_zip% )
    
) ELSE (
    curl -L -o "%genai_zip%" "%GENAI_PACKAGE_URL%"
    if !errorlevel! neq 0 exit /b !errorlevel!
)
set "actual_hash="
for /f "skip=1 tokens=*" %%H in ('certutil -hashfile "%genai_zip%" SHA256') do if not defined actual_hash set "actual_hash=%%H"
if /I not "!actual_hash!"=="%GENAI_PACKAGE_SHA256%" (
    echo [ERROR] SHA-256 mismatch for %genai_zip%: expected %GENAI_PACKAGE_SHA256%, got !actual_hash!
    exit /b 1
)
:: Extract GenAi
IF /I EXIST %BAZEL_SHORT_PATH%\%genai_dir% (
     if %expunge% EQU 1 (
        rmdir /S /Q %BAZEL_SHORT_PATH%\%genai_dir%
        if !errorlevel! neq 0 exit /b !errorlevel!
        C:\Windows\System32\tar.exe -xf "%genai_zip%" -C %BAZEL_SHORT_PATH%
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else ( echo [INFO] directory exists %BAZEL_SHORT_PATH%\%genai_dir% )
    
) ELSE (
    C:\Windows\System32\tar.exe -xf "%genai_zip%" -C %BAZEL_SHORT_PATH%
    if !errorlevel! neq 0 exit /b !errorlevel!
)
:: Create GenAi link - always to make sure it points to latest version
IF /I EXIST %BAZEL_SHORT_PATH%\openvino (
    rmdir /S /Q %BAZEL_SHORT_PATH%\openvino
)
mklink /d %BAZEL_SHORT_PATH%\openvino %BAZEL_SHORT_PATH%\%genai_dir%
if !errorlevel! neq 0 exit /b !errorlevel!

echo [INFO] GenAI installed: %BAZEL_SHORT_PATH%\%genai_dir%
goto :finished_openvino

:install_openvino_from_src
IF /I EXIST %BAZEL_SHORT_PATH%\openvino (
    rmdir /S /Q %BAZEL_SHORT_PATH%\openvino
)

echo [INFO] Using OpenVINO source from %OV_REPO%
IF /I EXIST %BAZEL_SHORT_PATH%\openvino_src (
    rmdir /S /Q %BAZEL_SHORT_PATH%\openvino_src
)

git clone https://github.com/%OV_REPO%.git %BAZEL_SHORT_PATH%\openvino_src

set "BACK_CWD=%cd%"
cd %BAZEL_SHORT_PATH%\openvino_src
git fetch origin
git checkout %OV_BRANCH%
if !errorlevel! neq 0 exit /b !errorlevel!
git submodule update --init --recursive
if !errorlevel! neq 0 exit /b !errorlevel!
git pull --recurse-submodules
IF /I NOT EXIST build (
    mkdir build
)
cd build
set "TBB_DIR="
"%CMAKE_BIN%" -G "Visual Studio 17 2022" -DENABLE_SAMPLES=OFF -DENABLE_INTEL_NPU_PROTOPIPE=OFF ..
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --build . --config Release --verbose -j
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --install . --config Release --prefix %BAZEL_SHORT_PATH%\openvino
if !errorlevel! neq 0 exit /b !errorlevel!
call %BAZEL_SHORT_PATH%\openvino\setupvars.bat

:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: OpenVINO Tokenizers

IF /I EXIST %BAZEL_SHORT_PATH%\openvino_tokenizers_src (
    rmdir /S /Q %BAZEL_SHORT_PATH%\openvino_tokenizers_src
)

git clone https://github.com/%OV_TOKENIZERS_REPO%.git %BAZEL_SHORT_PATH%\openvino_tokenizers_src
cd %BAZEL_SHORT_PATH%\openvino_tokenizers_src
git fetch origin
git checkout %OV_TOKENIZERS_BRANCH%
if !errorlevel! neq 0 exit /b !errorlevel!
git pull --recurse-submodules
IF /I NOT EXIST build (
    mkdir build
)
cd build
"%CMAKE_BIN%" -G "Visual Studio 17 2022" -A x64 -T v143 -DCMAKE_BUILD_TYPE=Release ..
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --build . --config Release --verbose -j
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --install . --config Release --prefix %BAZEL_SHORT_PATH%\openvino
if !errorlevel! neq 0 exit /b !errorlevel!

:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: OpenVINO GenAI

IF /I EXIST %BAZEL_SHORT_PATH%\openvino_genai_src (
    rmdir /S /Q %BAZEL_SHORT_PATH%\openvino_genai_src
)

git clone https://github.com/%OV_GENAI_REPO%.git %BAZEL_SHORT_PATH%\openvino_genai_src
cd %BAZEL_SHORT_PATH%\openvino_genai_src
git fetch origin
git checkout %OV_GENAI_BRANCH%
if !errorlevel! neq 0 exit /b !errorlevel!
git pull --recurse-submodules
IF /I NOT EXIST build (
    mkdir build
)
cd build
"%CMAKE_BIN%" -G "Visual Studio 17 2022" -A x64 -T v143 -DCMAKE_BUILD_TYPE=Release -DBUILD_TOKENIZERS=OFF -DENABLE_SAMPLES=OFF -DENABLE_TOOLS=OFF -DENABLE_TESTS=OFF -DENABLE_XGRAMMAR=ON ..
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --build . --config Release --verbose -j
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --install . --config Release --prefix %BAZEL_SHORT_PATH%\openvino
if !errorlevel! neq 0 exit /b !errorlevel!
copy src\cpp\openvino\genai\version.hpp %BAZEL_SHORT_PATH%\openvino\runtime\include\openvino\genai\
if !errorlevel! neq 0 exit /b !errorlevel!

echo [INFO] OpenVINO from source installed: %BAZEL_SHORT_PATH%\openvino
cd !BACK_CWD!
:finished_openvino
:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: OpenCL headers
echo [INFO] Installing OpenCL headers ...
set "opencl_git=https://github.com/KhronosGroup/OpenCL-SDK"
set "opencl_ver=v2024.10.24"
set "opencl_dir=%opt_install_dir%\opencl"

:: Clone OpenCL
IF /I EXIST %opencl_dir% (
    if %expunge% EQU 1 (
        rmdir /S /Q %opencl_dir%
        if !errorlevel! neq 0 exit /b !errorlevel!
        git clone --depth 1 --branch %opencl_ver% %opencl_git% %opencl_dir%
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else (
        echo [INFO] ::::::::::::::::::::::: OpenCL is already installed in: %opencl_dir%
    )
) ELSE (
    git clone --depth 1 --branch %opencl_ver% %opencl_git% %opencl_dir%
    if !errorlevel! neq 0 exit /b !errorlevel!
)
echo [INFO] OpenCL headers installed: %opencl_dir%
:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: Inno Setup 6
set "inno_setup_version=7.1.0"
set "inno_setup_exe=innosetup-%inno_setup_version%.exe"
set "inno_setup_exe=innosetup-%inno_setup_version%-x64.exe"
set "inno_setup_url=https://github.com/jrsoftware/issrc/releases/download/is-7_1_0/%inno_setup_exe%"
set "inno_setup_dir=%opt_install_dir%\Inno Setup 7"
set "inno_setup_path=%inno_setup_dir%\ISCC.exe"
if "%INNO_SETUP_ALLUSERS%"=="" set "INNO_SETUP_ALLUSERS=0"
if "%INNO_SETUP_ALLUSERS%"=="1" (
    set "inno_setup_install_mode=/ALLUSERS"
) else (
    set "inno_setup_install_mode=/CURRENTUSER"
)

echo [INFO] Installing Inno Setup 7 ...
set "inno_setup_skip_install=0"
IF /I EXIST "%inno_setup_path%" (
    if %expunge% EQU 1 (
        rmdir /S /Q "%inno_setup_dir%"
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else (
        echo [INFO] ::::::::::::::::::::::: Inno Setup 7 already installed in: %inno_setup_dir%
        set "inno_setup_skip_install=1"
    )
)

if "!inno_setup_skip_install!"=="1" (
    echo [INFO] Inno Setup 7 already installed. Continuing.
) else (
    IF /I NOT EXIST "%opt_install_dir%\%inno_setup_exe%" (
        echo [INFO] Downloading Inno Setup installer: %inno_setup_url%
        curl -L --fail --show-error -o "%opt_install_dir%\%inno_setup_exe%" "%inno_setup_url%"
        if !errorlevel! neq 0 exit /b !errorlevel!
    )

    IF /I EXIST "%opt_install_dir%\%inno_setup_exe%" (
        echo [INFO] Running Inno Setup installer: "%opt_install_dir%\%inno_setup_exe%"
        start "" "%opt_install_dir%\%inno_setup_exe%" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART %inno_setup_install_mode% /DIR="%inno_setup_dir%"
        set "inno_setup_finished=0"
        for /l %%i in (1,1,200) do (
            echo Timeout iteration: %%i
            tasklist /NH | c:\Windows\SysWOW64\find.exe /i "%inno_setup_exe%" > nul
            if !errorlevel! neq 0 (
                echo Process "%inno_setup_exe%" finished
                set "inno_setup_finished=1"
                goto :inno_setup_process_finished
            ) else (
                echo Process "%inno_setup_exe%" in progress ...
                ping 1.1.1.1 -n 3 > nul
            )
        )

:inno_setup_process_finished
        if "!inno_setup_finished!"=="0" (
            echo [ERROR] Inno Setup installer timed out
            taskkill /f /t /im %inno_setup_exe% > nul 2>&1
            exit /b 1
        )
    )
)

IF /I NOT EXIST "%inno_setup_path%" (
    IF /I EXIST "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" (
        set "inno_setup_path=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
    ) ELSE IF /I EXIST "%ProgramFiles%\Inno Setup 6\ISCC.exe" (
        set "inno_setup_path=%ProgramFiles%\Inno Setup 6\ISCC.exe"
    )
)

IF /I NOT EXIST "%inno_setup_path%" (
    echo [ERROR] Inno Setup compiler ISCC.exe not found in %inno_setup_dir%
    exit /b 1
)

echo [INFO] Inno Setup 6 installed: %inno_setup_path%
:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: Install in c:\opt\ section started - ONE per system, not per BUILD, reinstalled only with expunge clean :::::::::::::::::::::::
:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: BoringSSL 
:: defined in .bazelrc build:windows --override_repository="boringssl=C:\\opt\\boringSSL-SwiftPM"
set "bringssl_git=https://github.com/firebase/boringSSL-SwiftPM/"
set "bringssl_ver=0.32.1"
set "boringssl_dir=%opt_install_dir%\boringSSL-SwiftPM"
echo [INFO] Installing BoringSSL ...
echo "[INFO] BoringSSL: "%bringssl_ver%
:: Clone BoringSSL
IF /I EXIST %boringssl_dir% (
    if %expunge% EQU 1 (
        rmdir /S /Q %boringssl_dir%
        if !errorlevel! neq 0 exit /b !errorlevel!
        git clone --depth 1 --branch %bringssl_ver% %bringssl_git% %boringssl_dir%
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else ( echo [INFO] ::::::::::::::::::::::: BoringSSL already installed in %boringssl_dir% )
) ELSE (
    git clone --depth 1 --branch %bringssl_ver% %bringssl_git% %boringssl_dir%
    if !errorlevel! neq 0 exit /b !errorlevel!
)
echo [INFO] BoringSSL installed: %boringssl_dir%
:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: Install bazel
echo [INFO] Installing bazel ...
set /p bazel_version=<"%~dp0.bazelversion"
set "bazel_file=bazel-%bazel_version%-windows-x86_64.exe"
set "bazel_path=%opt_install_dir%\%bazel_file%"
set "bazel_url=https://github.com/bazelbuild/bazel/releases/download/%bazel_version%/%bazel_file%"
IF /I EXIST %bazel_path% (
    if %expunge% EQU 1 (
        del /S /Q %bazel_path%
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else (
        echo [INFO] ::::::::::::::::::::::: Bazel %bazel_version% already installed
    )
)
IF /I NOT EXIST %bazel_path% (
    curl -L -o "%bazel_path%" "%bazel_url%"
    if !errorlevel! neq 0 exit /b !errorlevel!
)
echo [INFO] Bazel installed: %bazel_file%

:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: Python
set "python_version=!WINDOWS_PYTHON314_VERSION!"
if not defined python_version set "python_version=3.14.10"
echo [INFO] Installing python %python_version% ...
for /f "tokens=1,2 delims=." %%a in ("%python_version%") do (
        set MAJOR_VER=%%a
        set MINOR_VER=%%b
    )
set "python_dir=python%MAJOR_VER%%MINOR_VER%"
set "python_path=%opt_install_dir%\%python_dir%"
set "python_full_name=python-%python_version%-amd64"
::https://www.python.org/ftp/python/3.14.10/python-3.14.10-amd64.exe
set "python_url=https://www.python.org/ftp/python/%python_version%/%python_full_name%.exe"

IF /I EXIST %python_path%\python.exe (
    IF %expunge% EQU 1 (
        if !errorlevel! neq 0 exit /b !errorlevel!
        :: Uninstall Python
        IF /I EXIST "%opt_install_dir%\%python_full_name%.exe" (
            call :UninstallPython
            rm %opt_install_dir%\%python_full_name%.exe
            if !errorlevel! neq 0 exit /b !errorlevel!
        )
        rmdir /S /Q %python_path%
        if !errorlevel! neq 0 exit /b !errorlevel!

        :: Install python
        curl %python_url% -o %opt_install_dir%\%python_full_name%.exe
        if !errorlevel! neq 0 exit /b !errorlevel!
        call :UninstallPython
        if !errorlevel! neq 0 exit /b !errorlevel!
        call :InstallPython
        IF /I not EXIST %python_path%\python.exe (
            echo "Python installation failed. Errorlevel: !errorlevel!"
            echo "Please review the installation log: python/install.log"
            echo "To fix the installation run %opt_install_dir%\%python_full_name%.exe in GUI and press repair."
            echo "Rerun the windows_install_build_dependencies.bat, once the installation is fixed."
            exit /b !errorlevel!
        )
    ) ELSE (
        echo [INFO] ::::::::::::::::::::::: %python_path% already installed
    )
) ELSE (
    :: Uninstall Python
    IF /I EXIST "%opt_install_dir%\%python_full_name%.exe" (
        call :UninstallPython
        rm %opt_install_dir%\%python_full_name%.exe
        if !errorlevel! neq 0 exit /b !errorlevel!
    )
    :: Install python
    curl %python_url% -o %opt_install_dir%\%python_full_name%.exe
    if !errorlevel! neq 0 exit /b !errorlevel!
    call :UninstallPython
    if !errorlevel! neq 0 exit /b !errorlevel!
    call :InstallPython
    IF /I not EXIST %python_path%\python.exe (
        echo "Python installation failed."
        echo "Please review the installation log: python/install.log"
        echo "To fix the installation run %opt_install_dir%\%python_full_name%.exe in GUI and press repair."
        echo "Rerun the windows_install_build_dependencies.bat, once the installation is fixed."
        exit /b !errorlevel!
    )
)
python --version
if !errorlevel! neq 0 exit /b !errorlevel!
%python_path%\python.exe -m ensurepip
if !errorlevel! neq 0 exit /b !errorlevel!
%python_path%\python.exe -m pip install --upgrade pip
if !errorlevel! neq 0 exit /b !errorlevel!
:: setuptools<60.0 required for numpy1.23 on python311 to install
%python_path%\python.exe -m pip install "numpy==2.5.5" "Jinja2==3.1.6" "MarkupSafe==3.0.4" "pytest==9.2.0" "setuptools==84.2.1"
if !errorlevel! neq 0 exit /b !errorlevel!
echo [INFO] Python %python_version% installed: %python_path%

:: Keep Python 3.12 installed for active legacy branches while Python 3.14 migration branches are adopted.
set "python312_version=!WINDOWS_PYTHON312_VERSION!"
if not defined python312_version set "python312_version=3.12.10"
set "python312_dir=python312"
set "python312_path=%opt_install_dir%\%python312_dir%"
set "python312_full_name=python-%python312_version%-amd64"
set "python312_url=https://www.python.org/ftp/python/%python312_version%/%python312_full_name%.exe"

IF /I NOT EXIST %python312_path%\python.exe (
    curl %python312_url% -o %opt_install_dir%\%python312_full_name%.exe
    if !errorlevel! neq 0 exit /b !errorlevel!
    set "python_full_name=%python312_full_name%"
    set "python_path=%python312_path%"
    call :UninstallPython
    if !errorlevel! neq 0 exit /b !errorlevel!
    call :InstallPython
)
if not exist %python312_path%\python.exe (
    echo "Python 3.12 installation failed."
    exit /b 1
)
set "PYTHONHOME=%python312_path%"
set "PYTHONPATH="
%python312_path%\python.exe -m ensurepip
if !errorlevel! neq 0 exit /b !errorlevel!
%python312_path%\python.exe -m pip install --upgrade pip
if !errorlevel! neq 0 exit /b !errorlevel!
%python312_path%\python.exe -m pip install "numpy==2.2.5" "Jinja2==3.1.6" "MarkupSafe==3.0.2" "pytest==8.3.5"
if !errorlevel! neq 0 exit /b !errorlevel!
echo [INFO] Legacy Python %python312_version% installed: %python312_path%
set "PYTHONHOME=C:\opt\Python314"
goto install_curl
:::::::::::::::::::::: Uninstall function
:UninstallPython
start "Unstalling_python" %opt_install_dir%\%python_full_name%.exe /quiet /uninstall /log python/uninstall.log
echo [INFO] Uninstalling python
for /l %%i in (1,1,300) do (
    echo Timeout iteration: %%i
    tasklist /NH | c:\Windows\SysWOW64\find.exe /i "%python_full_name%.exe" > nul
    if !errorlevel! neq 0 (
        echo Process "%python_full_name%.exe" finished
        goto python_uninstall_finished
    ) else (
        echo Process "%python_full_name%.exe" in progress ...
        ping 1.1.1.1 -n 3 > nul
    )
)

:python_uninstall_finished
exit /b 0
:::::::::::::::::::::: Uninstall python function end
:::::::::::::::::::::: Install python function
:InstallPython
echo [INFO] Running python installer
start "Installing_python" %opt_install_dir%\%python_full_name%.exe /passive /quiet /simple /InstallAllUsers TargetDir=%python_path% /log python/install.log
if !errorlevel! neq 0 exit /b !errorlevel!

for /l %%i in (1,1,300) do (
    echo Timeout iteration: %%i
    tasklist /NH | c:\Windows\SysWOW64\find.exe /i "%python_full_name%.exe" > nul
    if !errorlevel! neq 0 (
        echo Process "%python_full_name%.exe" finished
        goto python_install_finished
    ) else (
        echo Process "%python_full_name%.exe" in progress ...
        ping 1.1.1.1 -n 3 > nul
    )
)
:python_install_finished
exit /b 0
:::::::::::::::::::::: Uninstall function end

:::::::::::::::::::::::
::::::::::::::::::::::: Install curl ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
:install_curl
echo [INFO] Installing curl ...

set "curl_dir=curl-%CURL_VERSION%-win64-mingw"
set "curl_ver=%curl_dir%.zip"
set "curl_http=https://curl.se/windows/dl-%CURL_VERSION%/"

set "curl_zip=%opt_install_dir%\%curl_ver%"
set "curl_path=%opt_install_dir%\%curl_dir%"

:: Download curl
IF /I EXIST %curl_zip% (
    if %expunge% EQU 1 (
        del /S /Q %curl_zip%
        if !errorlevel! neq 0 exit /b !errorlevel!
        curl -L -o "%curl_zip%" "%curl_http%%curl_ver%"
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else ( echo [INFO] file exists %curl_zip% )
    
) ELSE (
    curl -L -o "%curl_zip%" "%curl_http%%curl_ver%"
    if !errorlevel! neq 0 exit /b !errorlevel!
)
:: Extract curl
IF /I EXIST %curl_path% (
     if %expunge% EQU 1 (
        rmdir /S /Q %curl_path%
        if !errorlevel! neq 0 exit /b !errorlevel!
        C:\Windows\System32\tar.exe -xf "%curl_zip%" -C %opt_install_dir%
        if !errorlevel! neq 0 exit /b !errorlevel!
    ) else ( echo [INFO] directory exists %curl_path% )
    
) ELSE (
    C:\Windows\System32\tar.exe -xf "%curl_zip%" -C %opt_install_dir%
    if !errorlevel! neq 0 exit /b !errorlevel!
)

:: Create lib file for libgit2 linking
set "curl_lib=%curl_path%\bin\libcurl-x64.lib"
IF /I EXIST %curl_lib% (
    echo [INFO] file exists %curl_lib% 
) ELSE (
    set "CURL_LIB_PATH=%BAZEL_VS:"="%\VC\Tools\MSVC\*"
    echo !CURL_LIB_PATH!
    for /d %%F in ("!CURL_LIB_PATH!") do (
        echo Matched directory: %%F
        set "LIB_EXE=%%F\bin\Hostx64\x64\lib.exe"
        goto :create_lib
    )
    echo [ERROR] Required \bin\Hostx64\x64\lib.exe not found
    exit /b
    :create_lib
	IF /I EXIST !LIB_EXE! (
		set "curl_def=%curl_path%\bin\libcurl-x64.def"
		"!LIB_EXE!" /def:!curl_def! /out:%curl_lib% /MACHINE:x64
		if !errorlevel! neq 0 exit /b !errorlevel!
        echo [INFO] !LIB_EXE! created.
	) else (
		echo [ERROR] Required \bin\Hostx64\x64\lib.exe not found
	)
)

:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
::::::::::::::::::::::: OpenCV
:install_opencv
set "opencv_git=https://github.com/opencv/opencv.git"
set "opencv_contrib=https://github.com/opencv/opencv_contrib.git"
set "opencv_ver=%OPENCV_VERSION%"
set "opencv_dir=%opt_install_dir%\opencv_git_%opencv_ver%"
set "opencv_contrib_dir=%opt_install_dir%\opencv_contrib_git_%opencv_ver%"
set "opencv_install=%opt_install_dir%\opencv_%opencv_ver%"
set "opencv_flags=-D BUILD_LIST=core,improc,imgcodecs,calib3d,features2d,highgui,imgproc,video,videoio,optflow -D CMAKE_BUILD_TYPE=Release -D BUILD_TESTS=OFF -D BUILD_PERF_TESTS=OFF -D BUILD_opencv_ts=OFF -D BUILD_opencv_aruco=OFF -D BUILD_opencv_bgsegm=OFF -D BUILD_opencv_bioinspired=OFF -D BUILD_opencv_ccalib=OFF -D BUILD_opencv_datasets=OFF -D BUILD_opencv_dnn=OFF -D BUILD_opencv_dnn_objdetect=OFF -D BUILD_opencv_dpm=OFF -D BUILD_opencv_face=OFF -D BUILD_opencv_fuzzy=OFF -D BUILD_opencv_hfs=OFF -D BUILD_opencv_img_hash=OFF -D BUILD_opencv_js=OFF -D BUILD_opencv_line_descriptor=OFF -D BUILD_opencv_phase_unwrapping=OFF -D BUILD_opencv_plot=OFF -D BUILD_opencv_quality=OFF -D BUILD_opencv_reg=OFF -D BUILD_opencv_rgbd=OFF -D BUILD_opencv_saliency=OFF -D BUILD_opencv_shape=OFF -D BUILD_opencv_structured_light=OFF -D BUILD_opencv_surface_matching=OFF -D BUILD_opencv_world=ON -D BUILD_opencv_xobjdetect=OFF -D BUILD_opencv_xphoto=OFF -D BUILD_opencv_python=OFF -D BUILD_opencv_python3=OFF -D BUILD_opencv_python_bindings_generator=OFF -D CV_ENABLE_INTRINSICS=ON -D WITH_EIGEN=ON -D WITH_PTHREADS=ON -D WITH_JPEG=ON -D WITH_PNG=ON -D WITH_TIFF=OFF -D WITH_OPENEXR=OFF -D WITH_NASM=ON -D CMAKE_ASM_NASM_COMPILER=%msys_path%\usr\bin\nasm.exe -D PYTHON_EXECUTABLE=C:/opt/Python314/python.exe -D PYTHON3_EXECUTABLE=C:/opt/Python314/python.exe -D Python3_EXECUTABLE=C:/opt/Python314/python.exe"

echo [INFO] Installing OpenCV %opencv_ver% ...
set "opencv_binary_ver=%opencv_ver:.=%"
set "opencv_bin=%opencv_install%\x64\vc17\bin\opencv_world%opencv_binary_ver%.dll"
set "opencv_lib=%opencv_install%\x64\vc17\lib\opencv_world%opencv_binary_ver%.lib"
set "opencv_wrong_toolset=%opencv_install%\x64\vc16"
set "opencv_wrong_toolset_legacy=%opencv_install%\x64\vc15"
set "opencv_patch_stamp=%opencv_install%\openjpeg_read_sod_tp_index_bound.stamp"

IF /I EXIST %opencv_bin% IF /I EXIST %opencv_lib% IF /I EXIST %opencv_patch_stamp% (
    echo [INFO] OpenCV layout verified in %opencv_install%
    goto :exit_dependencies
)

IF /I EXIST %opencv_wrong_toolset% (
    echo [WARN] OpenCV was built with the wrong toolset layout [%opencv_wrong_toolset%] - reinstalling: %opencv_install%
    rmdir /S /Q %opencv_install%
    if !errorlevel! neq 0 exit /b !errorlevel!
) ELSE IF /I EXIST %opencv_wrong_toolset_legacy% (
    echo [WARN] OpenCV was built with a legacy toolset layout [%opencv_wrong_toolset_legacy%] - reinstalling: %opencv_install%
    rmdir /S /Q %opencv_install%
    if !errorlevel! neq 0 exit /b !errorlevel!
)

IF /I EXIST %opencv_install% (
    echo [WARN] OpenCV directory exists but is incomplete or stale - reinstalling: %opencv_install%
    rmdir /S /Q %opencv_install%
    if !errorlevel! neq 0 exit /b !errorlevel!
)

:: Clone OpenCL
IF /I EXIST %opencv_dir% (
    rmdir /S /Q %opencv_dir%
    if !errorlevel! neq 0 exit /b !errorlevel!
)
IF /I EXIST %opencv_contrib_dir% (
    rmdir /S /Q %opencv_contrib_dir%
    if !errorlevel! neq 0 exit /b !errorlevel!
)

git clone --depth 1 --branch %opencv_ver% %opencv_git% %opencv_dir%
if !errorlevel! neq 0 exit /b !errorlevel!
git clone --depth 1 --branch %opencv_ver% %opencv_contrib% %opencv_contrib_dir%
if !errorlevel! neq 0 exit /b !errorlevel!

cd %opencv_dir%
if !errorlevel! neq 0 exit /b !errorlevel!
git apply -p1 "%~dp0third_party\opencv\openjpeg_read_sod_tp_index_bound.patch"
if !errorlevel! neq 0 exit /b !errorlevel!
if not exist build (
    echo [INFO] Creating missing OpenCV build directory: %opencv_dir%\build
    mkdir build
    if !errorlevel! neq 0 exit /b !errorlevel!
) else (
    echo [INFO] Reusing existing OpenCV build directory: %opencv_dir%\build
)
cd build
if !errorlevel! neq 0 exit /b !errorlevel!
if "%ENABLE_INTEGRITYCHECK%"=="1" (
    set "SDL_OPS=/GS /sdl /guard:cf /DYNAMICBASE /NXCOMPAT /W4 /WX /LTCG /INTEGRITYCHECK /Qspectre"
) else (
    set "SDL_OPS=/GS /sdl /guard:cf /DYNAMICBASE /NXCOMPAT /W4 /WX /LTCG"
)

:: OpenCV must be built with the Visual Studio 2022 toolset so the generated layout matches
:: the Bazel import rule used in third_party/opencv/opencv_windows.BUILD (x64/vc17).
"%CMAKE_BIN%" -G "Visual Studio 17 2022" -A x64 -T v143 .. -D CMAKE_INSTALL_PREFIX=%opencv_install% -D OPENCV_EXTRA_MODULES_PATH=%opencv_contrib_dir%\modules %opencv_flags% %SDL_OPS%
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --build . --config Release -j %NUMBER_OF_PROCESSORS%
if !errorlevel! neq 0 exit /b !errorlevel!
"%CMAKE_BIN%" --install .
if !errorlevel! neq 0 exit /b !errorlevel!
if not exist "%opencv_install%\setup_vars_opencv4.cmd" (
    echo [ERROR] OpenCV install did not create %opencv_install%\setup_vars_opencv4.cmd. Check the CMake configure/build output above.
    exit /b 1
)
echo patched> "%opencv_patch_stamp%"
if !errorlevel! neq 0 exit /b !errorlevel!

echo [INFO] OpenCV %opencv_ver% installed: %opencv_install%
:exit_dependencies
echo [INFO] Dependencies installed 
exit /b 0
:exit_dependencies_error
echo [ERROR] Some dependencies not installed
exit /b 1

:exit_build_error
echo [ERROR] Build dependencies setup failed.
endlocal
exit /b 1

endlocal

:: Set VAR to VALUE only if VAR is not already defined in the environment.
:setifempty
if "!%~1!"=="" set "%~1=%~2"
exit /b 0
