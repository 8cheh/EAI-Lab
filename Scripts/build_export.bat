@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

echo ============================================================
echo  具身智能实验室 · 导出 Windows 构建
echo ============================================================
echo.
echo 前置条件：Godot 4.7.2 的「导出模板」必须与编辑器版本完全一致。
echo   下载地址（约 1.2 GB）：
echo   https://github.com/godotengine/godot/releases/download/4.7.2-stable/Godot_v4.7.2-stable_export_templates.tpz
echo   放置到：%%APPDATA%%\Godot\export_templates\4.7.2.stable\  （解压后 templates 目录内容）
echo.
echo 本机网络实测带宽约 110-250 KB/s，1.2 GB 模板未能下载完成，
echo 因此该导出步骤在本机「未验证」，详见 Docs\Installation.md。
echo.

set GODOT=tools\godot\Godot_v4.7.2-stable_win64_console.exe
if not exist "%GODOT%" (
    echo [错误] 未找到 %GODOT%
    pause
    exit /b 1
)

if not exist build mkdir build

echo 开始导出（如果缺少导出模板，这里会明确报错）...
"%GODOT%" --headless --path GodotClient --export-release "Windows Desktop" build\EAI-Lab.exe
if errorlevel 1 (
    echo.
    echo [失败] 导出未完成：最常见原因是缺少匹配版本的导出模板。
    echo 请先安装导出模板，然后重新运行本脚本。
    pause
    exit /b 1
)

echo.
echo 导出完成：build\EAI-Lab.exe
pause
