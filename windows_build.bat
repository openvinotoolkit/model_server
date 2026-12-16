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
@echo on
setlocal EnableExtensions EnableDelayedExpansion
:: Need to set shorter build paths for bazel cache for too long commands in mediapipe compilation
:: We expect a first script argument to be "PR-1234" number passed here from jenkins so that a tmp directory will be created
IF "%~1"=="" (
    echo No argument provided. Using default opt path
    set "BAZEL_SHORT_PATH=C:\opt"
) ELSE (
    echo Argument provided: Using install path %1
    set "BAZEL_SHORT_PATH=C:\%1"
)

echo Building model server with Python
set "bazelBuildArgs=--config=win_mp_on"
set "pythonRuntimeTargets=//src/python:libpython_calculators //src/python:libovmspython"
set "buildTests=false"
set "buildIntegrity=false"

for %%A in ("%~2" "%~3") do (
    if /I "%%~A"=="--with_tests" set "buildTests=true"
    if /I "%%~A"=="--integrity" set "buildIntegrity=true"
)

IF "!buildTests!"=="true" (
    echo Building model server with tests
    set "buildTargets=//src:ovms //src:ovms_test //third_party:espeak_ng //third_party:espeak_ng_data !pythonRuntimeTargets!"
) ELSE (
    echo Building model server without tests
    set "buildTargets=//src:ovms //third_party:espeak_ng //third_party:espeak_ng_data !pythonRuntimeTargets!"
)

IF "!buildIntegrity!"=="true" (
    echo Building model server with integrity checks
    set "buildWithIntegrity=--config=win_integritycheck"
) ELSE (
    echo Building model server without integrity checks
    set "buildWithIntegrity="
)

set "bazelStartupCmd=--output_user_root=!BAZEL_SHORT_PATH!"
set "openvino_dir=!BAZEL_SHORT_PATH!/openvino/runtime/cmake"
set /p bazelVersion=<"%~dp0.bazelversion"
set "bazelPath=C:\opt\bazel-%bazelVersion%-windows-x86_64.exe"

set "buildCommand=%bazelPath% %bazelStartupCmd% build --keep_going %buildWithIntegrity% %bazelBuildArgs% --action_env OpenVINO_DIR=%openvino_dir% --jobs=%NUMBER_OF_PROCESSORS% --verbose_failures %buildTargets% 2>&1 | tee win_build.log"
set "setOvmsVersionCmd=python windows_set_ovms_version.py"

:: Setting PATH environment variable based on default windows node settings: Added ovms_windows specific python settings and c:/opt and removed unused Nvidia and OCL specific tools.
:: When changing the values here you can print the node default PATH value and base your changes on it.
set "setPath=C:\opt;C:\opt\Python314\;C:\opt\Python314\Scripts\;C:\opt\msys64\usr\bin\;%PATH%;"
set "PYTHONHOME=C:\opt\Python314"
set "PYTHONPATH=C:\opt\Python314"
set "envPath=win_environment.log"
set "setPythonPath=%cd%\bazel-out\x64_windows-opt\bin\src\python\binding"
set "basePythonPath=C:\opt\Python314;%setPythonPath%"
set "BAZEL_SH=C:\opt\msys64\usr\bin\bash.exe"

:: Load chosen dependency versions from versions.mk
for /f "usebackq eol=# tokens=1,3" %%A in ("%cd%\versions.mk") do (
    if "%%A"=="OPENCV_VERSION" if "!opencv_version!"=="" set "opencv_version=%%B"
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

:: Bazel compilation settings end
:msvc_end
set "BAZEL_VC=%BAZEL_VS%\VC"
set "BAZEL_VC_FULL_VERSION=14.44.35207"

:: Set proper PATH environment variable: Remove other python paths and add c:\opt with bazel to PATH
set "PATH=%setPath%"

:: Set paths with libs for execution - affects PATH
set "openvinoBatch=call !BAZEL_SHORT_PATH!\openvino\setupvars.bat"
set "opencvBatch=call C:\opt\opencv_!opencv_version!\setup_vars_opencv4.cmd"


dir C:\WINDOWS-SRC\openvino\setupvars.bat
dir C:\WINDOWS-SRC\openvino_genai_rzl_ax_windows_2612_python313_build

mkdir "C:\WINDOWS-SRC\openvino_genai_rzl_ax_windows_2612_python313_build"
C:\Windows\System32\tar.exe -xf "C:\WINDOWS-SRC\openvino_genai_rzl_ax_windows_2612_python313_build.zip" -C "C:\WINDOWS-SRC\openvino_genai_rzl_ax_windows_2612_python313_build"


:: OpenVINO and OpenCV setup scripts are used only for dependency DLLs and library paths.
:: Their Python environment is not the repo runtime; pin the canonical Python 3.14 once.
%openvinoBatch%
if !errorlevel! neq 0 exit /b !errorlevel!
%opencvBatch%
if !errorlevel! neq 0 exit /b !errorlevel!

set "PYTHONHOME=C:\opt\Python314"
set "PYTHONPATH=%basePythonPath%"

:: Log all environment variables
set > %envPath%
if !errorlevel! neq 0 exit /b !errorlevel!

:: Set ovms.exe --version parameters
%setOvmsVersionCmd% "%bazelBuildArgs%" !BAZEL_SHORT_PATH!
:: Start bazel build
%buildCommand%
if !errorlevel! neq 0 exit /b !errorlevel!

endlocal
exit /b 0

:exit_build_error
echo Build failed.
endlocal
exit /b 1
