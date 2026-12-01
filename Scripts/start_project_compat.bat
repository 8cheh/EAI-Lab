@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

if not exist "PythonBackend\.venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境。请先运行 Scripts\setup.bat
    pause
    exit /b 1
)

echo 启动具身智能实验室（兼容渲染模式：gl_compatibility）...
echo 该模式关闭 SSAO/Glow，适合 Vulkan 不可用的机器或远程桌面。

powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri http://127.0.0.1:8765/api/health -TimeoutSec 2; if ($r.status -eq 'running') { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>nul
if errorlevel 1 (
    start "EAI-Lab 后端" cmd /k ""%~dp0start_backend.bat""
    echo 等待后端就绪...
    timeout /t 8 /nobreak >nul
)

set GODOT_EXE=tools\godot\Godot_v4.7.2-stable_win64.exe
if not exist "%GODOT_EXE%" (
    echo [错误] 未找到 %GODOT_EXE%
    pause
    exit /b 1
)
"%GODOT_EXE%" --path GodotClient --resolution 1600x900 --rendering-method gl_compatibility
