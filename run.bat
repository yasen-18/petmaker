@echo off
rem Starts PetMaker from the source folder (for development). Users get PetMaker.exe instead.
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" main.py %*
) else (
    echo The development environment is missing. Run build.bat once to create it.
    pause
)
