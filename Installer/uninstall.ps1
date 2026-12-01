# 具身智能实验室 · 卸载脚本（由 uninstall.bat 调用）
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host '正在关闭具身智能实验室...'
Get-Process -Name 'Godot_v4.7.2-stable_win64' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*PythonBackend\main.py*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

Write-Host '正在删除快捷方式...'
$desktop = [Environment]::GetFolderPath('Desktop')
$menu = Join-Path ([Environment]::GetFolderPath('Programs')) '具身智能实验室'
Remove-Item (Join-Path $desktop '具身智能实验室.lnk') -Force -ErrorAction SilentlyContinue
Remove-Item $menu -Recurse -Force -ErrorAction SilentlyContinue

Write-Host '正在删除安装目录（Data 数据会一并删除）...'
Start-Sleep -Seconds 2
$rootQuoted = '"' + $root + '"'
Start-Process cmd -ArgumentList @('/c', "timeout /t 2 >nul & rmdir /s /q $rootQuoted") -WindowStyle Hidden
Write-Host '卸载完成。'
exit 0
