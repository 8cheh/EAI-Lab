# 具身智能实验室 · 安装脚本（由 安装.bat 调用）
param(
    [string]$InstallDir = '',
    [switch]$Silent
)
$ErrorActionPreference = 'Stop'
$src = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host '============================================================'
Write-Host '  具身智能实验室 · 安装程序'
Write-Host '============================================================'
Write-Host ''

$default = Join-Path $env:LOCALAPPDATA 'Programs\EAI-Lab'
$install = $InstallDir
if ([string]::IsNullOrWhiteSpace($install)) {
    Write-Host "默认安装目录：$default"
    $input = Read-Host '按回车使用默认目录，或粘贴其他安装路径后回车'
    $install = if ([string]::IsNullOrWhiteSpace($input)) { $default } else { $input.Trim('"') }
}

New-Item -ItemType Directory -Force -Path $install | Out-Null
if (-not (Test-Path $install)) { Write-Host "[错误] 无法创建安装目录：$install"; exit 1 }
Write-Host "安装目录：$install"
Write-Host '正在解压运行文件（约 1 GB，需要 3-8 分钟，请勿关闭窗口）...'

$payload = Join-Path $src 'payload.zip'
if (-not (Test-Path $payload)) { Write-Host '[错误] 安装包缺少 payload.zip'; exit 1 }
Push-Location $install
& tar.exe -xf $payload
$tarCode = $LASTEXITCODE
Pop-Location
if ($tarCode -ne 0) { Write-Host '[错误] 解压失败，请确认磁盘空间充足并解压到可写目录。'; exit 1 }

Write-Host '正在配置 Python 环境...'
$appRoot = Join-Path $install 'EAI-Lab'
$cfg = Join-Path $appRoot 'PythonBackend\.venv\pyvenv.cfg'
$py = Join-Path $appRoot 'PythonRuntime'
if (Test-Path $cfg) {
    $content = Get-Content -Raw -LiteralPath $cfg
    $content = [regex]::Replace($content, '(?m)^home = .*$', ('home = ' + $py))
    $content = [regex]::Replace($content, '(?m)^executable = .*$', ('executable = ' + (Join-Path $py 'python.exe')))
    Set-Content -LiteralPath $cfg -Value $content -Encoding ASCII
}

Write-Host '正在创建桌面与开始菜单快捷方式...'
$ws = New-Object -ComObject WScript.Shell
$target = Join-Path $appRoot 'start-lab.bat'
$desktop = [Environment]::GetFolderPath('Desktop')
$sc = $ws.CreateShortcut((Join-Path $desktop '具身智能实验室.lnk'))
$sc.TargetPath = $target
$sc.WorkingDirectory = $appRoot
$sc.Description = '具身智能实验室'
$sc.Save()

$menuDir = Join-Path ([Environment]::GetFolderPath('Programs')) '具身智能实验室'
New-Item -ItemType Directory -Force -Path $menuDir | Out-Null
$sc2 = $ws.CreateShortcut((Join-Path $menuDir '具身智能实验室.lnk'))
$sc2.TargetPath = $target
$sc2.WorkingDirectory = $appRoot
$sc2.Save()

Write-Host ''
Write-Host '============================================================'
Write-Host '  安装完成！'
Write-Host "  安装目录：$appRoot"
Write-Host '  桌面快捷方式：具身智能实验室'
Write-Host '  卸载：运行安装目录下的 uninstall.bat'
Write-Host '============================================================'
Write-Host ''
$run = ''
if (-not $Silent) {
    $run = Read-Host '现在启动实验室？(Y/N)'
}
if (([string]::IsNullOrWhiteSpace($run) -eq $false) -and $run -match '^[Yy]') {
    Start-Process -FilePath $target -WorkingDirectory $appRoot
}
exit 0
