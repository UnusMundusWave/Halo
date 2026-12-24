@echo off
rem Author: UnusMundusWave
rem Configures and builds with Visual Studio 2022 and Ninja into build\win. Arguments go to cmake --build.
rem build.local.bat, if there is one, can set HALO_WEBFRONT, HALO_CMAKE, VULKAN_SDK or PATH for this machine.
setlocal
cd /d "%~dp0"
if exist build.local.bat call build.local.bat
if not defined VULKAN_SDK echo The Vulkan SDK was not found: install it, or set VULKAN_SDK. & exit /b 1
set "WHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%WHERE%" echo Visual Studio 2022 was not found. & exit /b 1
for /f "usebackq delims=" %%i in (`"%WHERE%" -latest -version [17^,18^) -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS echo Visual Studio 2022 with the C++ tools was not found. & exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 >nul || exit /b 1
set "CC=" & set "CXX=" & set "VSLANG=1033"
if not exist build\win\build.ninja cmake -S . -B build\win -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl "-DHALO_WEBFRONT_DIR=%HALO_WEBFRONT%" %HALO_CMAKE% || exit /b 1
cmake --build build\win -j 16 %*
