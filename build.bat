@echo off
rem Builds PetMaker:
rem   1. runs the tests
rem   2. gathers the third-party licence texts
rem   3. makes the app with PyInstaller (a folder for the installer + a portable .exe)
rem   4. starts each built app in self-test mode (no window) to prove it works
rem   5. makes Setup.exe with Inno Setup 6
rem Double-click it, or run it from any folder.
setlocal EnableExtensions
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [setup] Creating the build environment in .venv ...
    py -3.12 -m venv .venv || py -3 -m venv .venv || goto :fail
    %PY% -m pip install --upgrade pip || goto :fail
    %PY% -m pip install -r requirements-dev.txt || goto :fail
)
if not exist "assets\models\u2netp.onnx" (
    echo The background-removal model assets\models\u2netp.onnx is missing - see DEVELOPER.md.
    goto :fail
)
for /f "usebackq delims=" %%v in (`%PY% -c "import appinfo; print(appinfo.VERSION)"`) do set "VERSION=%%v"
if not defined VERSION goto :fail
echo Building PetMaker %VERSION%
echo.

echo [1/5] Running the tests ...
%PY% -m unittest discover -s tests || goto :fail

echo [2/5] Gathering licence texts ...
%PY% packaging\collect_licenses.py build\licenses || goto :fail

echo [3/5] Building the app with PyInstaller ...
%PY% -m PyInstaller --noconfirm --clean --log-level WARN --distpath dist --workpath build\pyinstaller packaging\petmaker.spec || goto :fail

echo [4/5] Self-testing the built apps ...
call :selftest "dist\PetMaker\PetMaker.exe" || goto :fail
call :selftest "dist\PetMaker-Portable.exe" || goto :fail

echo [5/5] Building the installer with Inno Setup ...
set "ISCC="
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not defined ISCC for /f "delims=" %%p in ('where iscc 2^>nul') do set "ISCC=%%p"
if not defined ISCC (
    echo Inno Setup 6 was not found. Install it with: winget install JRSoftware.InnoSetup
    echo The portable app is ready in dist\PetMaker-Portable.exe
    goto :fail
)
"%ISCC%" /Q /DAppVersion=%VERSION% packaging\installer.iss || goto :fail

echo.
echo Done:
echo   dist\PetMaker-Setup-%VERSION%.exe   - the installer
echo   dist\PetMaker-Portable.exe        - the portable app, no install needed
exit /b 0

:selftest
set "REPORT=%CD%\build\selftest-%~n1.json"
if exist "%REPORT%" del /q "%REPORT%"
rem A windowed app returns at once from cmd; "start /wait" waits for it and keeps its exit code.
start "" /wait "%~1" --selftest "%REPORT%"
if errorlevel 1 (
    echo   Self-test FAILED for %~1
    if exist "%REPORT%" type "%REPORT%"
    exit /b 1
)
if not exist "%REPORT%" (
    echo   Self-test wrote no report for %~1
    exit /b 1
)
echo   ok: %~1
exit /b 0

:fail
echo.
echo BUILD FAILED - see the messages above.
exit /b 1
