# 具身智能实验室 · 安装包构建脚本
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File Scripts\build_installer.ps1
# 产物：build\EAI-Lab-Setup-v1.0\（安装目录）与 build\EAI-Lab-Setup-v1.0.zip（分发包）
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$build = Join-Path $root '.build'
$stage = Join-Path $build 'stage\EAI-Lab'
$pkgOut = Join-Path $root 'build\EAI-Lab-Setup-v1.0'
$pyRuntime = Join-Path $env:APPDATA 'uv\python\cpython-3.12.13-windows-x86_64-none'
$godotExe = Join-Path $root 'tools\godot\Godot_v4.7.2-stable_win64.exe'
$venv = Join-Path $root 'PythonBackend\.venv'
$installerDir = Join-Path $root 'Installer'

if (-not (Test-Path $pyRuntime)) { throw "找不到 Python 运行时：$pyRuntime（先运行 Scripts\setup.bat）" }
if (-not (Test-Path $godotExe)) { throw "找不到 Godot 运行时：$godotExe" }

Write-Host '[1/6] 清理并复制运行文件到临时目录...'
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

function Copy-Tree([string]$src, [string]$dst, [string[]]$exclude = @()) {
    $extra = @('/E', '/NFL', '/NDL', '/NJH', '/NJS', '/NP', '/R:1', '/W:1')
    if ($exclude.Count -gt 0) { $extra += @('/XD') + $exclude }
    robocopy $src $dst @extra | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy 失败（$LASTEXITCODE）：$src -> $dst" }
}

Copy-Tree (Join-Path $root 'GodotClient') (Join-Path $stage 'GodotClient')
Copy-Tree (Join-Path $root 'PythonBackend') (Join-Path $stage 'PythonBackend') @((Join-Path $root 'PythonBackend\.venv'), '__pycache__')
Copy-Tree $venv (Join-Path $stage 'PythonBackend\.venv') @('__pycache__')
Copy-Tree $pyRuntime (Join-Path $stage 'PythonRuntime')
Copy-Tree (Join-Path $root 'tools\godot') (Join-Path $stage 'tools\godot')
Copy-Tree (Join-Path $root 'Docs') (Join-Path $stage 'Docs')
Copy-Tree (Join-Path $root 'Scripts') (Join-Path $stage 'Scripts')
Copy-Item (Join-Path $root 'README.md') (Join-Path $stage 'README.md') -Force

# 安装包自带启动/卸载脚本（Installer 目录是唯一来源，避免每次重打包时漏文件）
foreach ($name in @('start-lab.bat', 'launch.ps1', 'uninstall.bat', 'uninstall.ps1', 'README-启动说明.txt')) {
    Copy-Item (Join-Path $installerDir $name) (Join-Path $stage $name) -Force
}
foreach ($f in Get-ChildItem $stage -Filter *.ps1) {
    $txt = [System.IO.File]::ReadAllText($f.FullName, [System.Text.Encoding]::UTF8)
    $enc = New-Object System.Text.UTF8Encoding($true)
    [System.IO.File]::WriteAllText($f.FullName, $txt, $enc)
}

# 去掉开发期多余文件，建立空的 Data 目录
Get-ChildItem (Join-Path $stage 'PythonBackend\tests') -Filter 'it_*.py' -ErrorAction SilentlyContinue | Remove-Item -Force
Remove-Item (Join-Path $stage 'PythonBackend\.venv\Lib\site-packages\torch\include') -Recurse -Force -ErrorAction SilentlyContinue
foreach ($d in @('Data','Data\database','Data\demonstrations','Data\models','Data\runs','Data\scripts',
                 'Data\flows','Data\experiments','Data\exports','Data\logs')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage $d) | Out-Null
}

Write-Host '[2/6] 打包 payload.zip（约 340 MB）...'
if (Test-Path $pkgOut) { Remove-Item $pkgOut -Recurse -Force }
New-Item -ItemType Directory -Force -Path $pkgOut | Out-Null
$payload = Join-Path $pkgOut 'payload.zip'
tar.exe -a -c -f $payload -C (Split-Path -Parent $stage) 'EAI-Lab'
if ($LASTEXITCODE -ne 0) { throw 'payload.zip 打包失败' }

Write-Host '[3/6] 复制安装器脚本...'
foreach ($name in @('install.bat', 'install.ps1', 'README-install.txt')) {
    Copy-Item (Join-Path $installerDir $name) (Join-Path $pkgOut $name) -Force
}

Write-Host '[4/6] 生成分发包 zip（store，不再压缩 payload）...'
$finalZip = Join-Path $root 'build\EAI-Lab-Setup-v1.0.zip'
if (Test-Path $finalZip) { Remove-Item $finalZip -Force }
tar.exe -a -c -f $finalZip --options zip:compression=store -C (Join-Path $root 'build') 'EAI-Lab-Setup-v1.0'
if ($LASTEXITCODE -ne 0) { throw '分发包打包失败' }

Write-Host '[5/6] 计算校验值...'
$file = Get-Item $finalZip
$hash = (Get-FileHash $finalZip -Algorithm SHA256).Hash
$sizeMb = [math]::Round($file.Length / 1MB, 1)
$report = "EAI-Lab-Setup-v1.0.zip`nSize: $sizeMb MB`nSHA256: $hash`nBuilt: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`n"
$report | Set-Content (Join-Path $root 'build\INSTALLER-SHA256.txt') -Encoding UTF8

Write-Host '[6/6] 完成'
Write-Host "  安装包：$finalZip"
Write-Host "  大小：$sizeMb MB"
Write-Host "  SHA256：$hash"
