@echo off
rem Build NuemecAcquisition.exe (Windows 10/11). Needs Python 3.11+ from python.org.
rem Run from this folder: build_windows.bat
rem Output: dist\NuemecAcquisition\NuemecAcquisition.exe (zip the whole NuemecAcquisition folder to share)
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv || python -m venv .venv
  .venv\Scripts\pip install -r requirements.txt pyinstaller
)
.venv\Scripts\pyinstaller --noconfirm --clean --windowed --name NuemecAcquisition ^
  --exclude-module tkinter --exclude-module matplotlib run.py
powershell -Command "Compress-Archive -Force dist\NuemecAcquisition dist\NuemecAcquisition-Windows.zip"
echo Built dist\NuemecAcquisition\NuemecAcquisition.exe
