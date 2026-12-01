@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

echo ============================================================
echo  具身智能实验室 · 环境安装
echo ============================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有找到 python。请先安装 Python 3.12（勾选 Add to PATH）。
    pause
    exit /b 1
)

for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo 检测到 Python %PYVER%
echo 建议使用 Python 3.12.x（本项目在 3.12.13 上实测通过）

if not exist "PythonBackend\.venv\Scripts\python.exe" (
    echo [1/3] 创建虚拟环境 PythonBackend\.venv ...
    python -m venv PythonBackend\.venv
    if errorlevel 1 (
        echo [错误] 虚拟环境创建失败
        pause
        exit /b 1
    )
) else (
    echo [1/3] 虚拟环境已存在，跳过创建
)

echo [2/3] 安装后端依赖（可能需要几分钟）...
"PythonBackend\.venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul
"PythonBackend\.venv\Scripts\python.exe" -m pip install -r PythonBackend\requirements.txt
if errorlevel 1 (
    echo [提示] 直连 PyPI 失败，改用清华镜像重试...
    "PythonBackend\.venv\Scripts\python.exe" -m pip install -r PythonBackend\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络或手动安装。
        pause
        exit /b 1
    )
)

echo [3/3] 检查 Godot 客户端...
if not exist "tools\godot\Godot_v4.7.2-stable_win64.exe" (
    echo [提示] 未找到 Godot。请下载 Godot 4.7.2 标准版（非 .NET）解压到 tools\godot\：
    echo        https://github.com/godotengine/godot/releases/download/4.7.2-stable/Godot_v4.7.2-stable_win64.exe.zip
) else (
    echo Godot 客户端已就绪。
)

echo.
echo 安装完成。运行 Scripts\start_project.bat 启动应用。
pause
