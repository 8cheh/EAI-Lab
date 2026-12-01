@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

set PYTHONPATH=%CD%\PythonBackend
set PYTHONIOENCODING=utf-8
"PythonBackend\.venv\Scripts\python.exe" -m pytest PythonBackend\tests -q %*
pause
