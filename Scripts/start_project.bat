@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

if not exist "PythonBackend\.venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境。请先运行 Scripts\setup.bat
    pause
    exit /b 1
)

echo ============================================================
echo  具身智能实验室 · 启动
echo ============================================================

echo [1/3] 检查 MuJoCo 后端...
powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri http://127.0.0.1:8765/api/health -TimeoutSec 2; if ($r.status -eq 'running') { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>nul
if %errorlevel%==0 (
    echo     后端已在运行，直接复用（不会重复启动）。
    goto ready
)
start "EAI-Lab 后端" cmd /k ""%~dp0start_backend.bat""

echo [2/3] 等待后端就绪（最多 60 秒）...
set /a TRIES=0
:waitloop
set /a TRIES+=1
powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri http://127.0.0.1:8765/api/health -TimeoutSec 2; if ($r.status -eq 'running') { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>nul
if %errorlevel%==0 goto ready
if %TRIES% GEQ 30 (
    echo [错误] 后端 60 秒内未就绪，请查看「EAI-Lab 后端」窗口里的报错。
    pause
    exit /b 1
)
timeout /t 2 /nobreak >nul
goto waitloop

:ready
echo 后端已就绪。

echo [3/3] 启动 Godot 客户端...
set GODOT_EXE=tools\godot\Godot_v4.7.2-stable_win64.exe
if not exist "%GODOT_EXE%" (
    echo [错误] 未找到 %GODOT_EXE%
    echo 请把 Godot 4.7.2 解压到 tools\godot\ 目录，详见 Docs\Installation.md
    pause
    exit /b 1
)
if not exist "%APPDATA%\EAI-Lab" mkdir "%APPDATA%\EAI-Lab" >nul 2>nul
"%GODOT_EXE%" --path GodotClient --resolution 1600x900
