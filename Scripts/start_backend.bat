@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

if not exist "PythonBackend\.venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境。请先运行 Scripts\setup.bat
    pause
    exit /b 1
)

echo 启动具身智能实验室后端（127.0.0.1:8765）...
set PYTHONIOENCODING=utf-8
"PythonBackend\.venv\Scripts\python.exe" PythonBackend\main.py %*
pause
