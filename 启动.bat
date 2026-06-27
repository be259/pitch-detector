@echo off
cd /d "%~dp0"

:: --- Find Python 3.12 ---
set PY=
py -3.12 --version >nul 2>&1 && set PY=py -3.12 && goto :run
python3.12 --version >nul 2>&1 && set PY=python3.12 && goto :run
python --version 2>&1 | find "3.12" >nul && set PY=python && goto :run
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe" && goto :run
if exist "C:\Python312\python.exe" set PY="C:\Python312\python.exe" && goto :run

echo Python 3.12 not found.
echo Install from: https://www.python.org/downloads/release/python-31212/
pause
exit /b 1

:run
%PY% setup_win.py
pause
