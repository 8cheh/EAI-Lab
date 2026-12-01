# 具身智能实验室 · 构建原生 setup.exe 安装包
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File Scripts\build_setup_exe.ps1
# 产物：
#   build\EAI-Lab-Setup-v1.1\setup.exe      ← 原生安装向导（双击即用）
#   build\EAI-Lab-Setup-v1.1\payload.zip    ← 运行负载
#   build\EAI-Lab-Setup-v1.1\README.txt     ← 安装说明
#   build\EAI-Lab-Setup-v1.1.zip            ← 分发压缩包
#   build\SETUP-SHA256.txt                  ← 校验值
#
# 依赖：先运行 Scripts\build_installer.ps1 生成 v1.0 的 payload.zip（复用同一份负载）。
# setup.exe 由 .NET Framework csc 编译（Windows 自带），无需 VS / Inno Setup / NSIS。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$build = Join-Path $root 'build'
$installerDir = Join-Path $root 'Installer'
$outDir = Join-Path $build 'EAI-Lab-Setup-v1.1'
$finalZip = Join-Path $build 'EAI-Lab-Setup-v1.1.zip'
$csc = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$srcCs = Join-Path $installerDir 'Setup.cs'
$payloadSrc = Join-Path $build 'EAI-Lab-Setup-v1.0\payload.zip'

if (-not (Test-Path $csc)) { throw "找不到 .NET 编译器：$csc" }
if (-not (Test-Path $srcCs)) { throw "找不到安装器源码：$srcCs" }
if (-not (Test-Path $payloadSrc)) {
    throw "找不到 payload.zip：$payloadSrc`n请先运行 Scripts\build_installer.ps1 生成负载。"
}

Write-Host '[1/6] 编译 setup.exe ...'
$exe = Join-Path $outDir 'setup.exe'
if (Test-Path $outDir) { Remove-Item $outDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
& $csc /nologo /target:winexe /out:$exe `
    /r:System.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll `
    /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll `
    /r:System.Core.dll $srcCs 2>&1
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $exe)) { throw 'setup.exe 编译失败' }
Write-Host "  setup.exe: $((Get-Item $exe).Length) bytes"

Write-Host '[2/6] 复制 payload.zip ...'
Copy-Item $payloadSrc (Join-Path $outDir 'payload.zip') -Force
Write-Host "  payload.zip: $([math]::Round((Get-Item (Join-Path $outDir 'payload.zip')).Length/1MB,1)) MB"
# build 根目录还有一份独立 setup.exe（早期手动 csc 编译产物）：Setup.cs 按 exe 同目录找负载，
# 因此这里也放一份 payload，避免双击独立 exe 时报"缺少安装负载"。
Copy-Item $payloadSrc (Join-Path $build 'payload.zip') -Force

Write-Host '[3/6] 写入安装说明 ...'
$readme = @'
具身智能实验室 · Windows 安装程序 v1.1
========================================

一、安装
  1. 双击 setup.exe（无需管理员权限）。
  2. 选择安装目录（默认 %LOCALAPPDATA%\Programs\EAI-Lab）。
  3. 点击「安装」，等待解压完成（约 1 GB，1-8 分钟）。
  4. 完成后可选择立即启动。
  5. 不创建桌面 / 开始菜单快捷方式，直接从安装目录启动。

二、运行
  双击安装目录下的 start-lab.bat：后台启动 MuJoCo + FastAPI 后端，然后打开 Godot 3D 客户端。
  后端日志：安装目录\EAI-Lab\Data\logs\backend.log

三、卸载
  运行安装目录\EAI-Lab\uninstall.bat（会删除 Data 目录，请先备份实验数据）。

四、说明
  - 完全本地运行，不上传数据；未做代码签名，SmartScreen 提示时选「更多信息→仍要运行」。
  - 自带 Godot 4.7.2 与 Python 3.12 运行时，无需另行安装。
  - 光影画质：客户端 3D 工具栏「光影·关/均衡/高」可切换 SDFGI 实时全局光照。
'@
$readme | Set-Content (Join-Path $outDir 'README.txt') -Encoding UTF8

Write-Host '[4/6] 生成分发 zip（store）...'
if (Test-Path $finalZip) { Remove-Item $finalZip -Force }
tar.exe -a -c -f $finalZip --options zip:compression=store -C $build 'EAI-Lab-Setup-v1.1'
if ($LASTEXITCODE -ne 0) { throw '分发 zip 打包失败' }

Write-Host '[5/6] 计算校验值 ...'
$hash = (Get-FileHash $finalZip -Algorithm SHA256).Hash
$sizeMb = [math]::Round((Get-Item $finalZip).Length / 1MB, 1)
"EAI-Lab-Setup-v1.1.zip`nSize: $sizeMb MB`nSHA256: $hash`nBuilt: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`n" |
    Set-Content (Join-Path $build 'SETUP-SHA256.txt') -Encoding UTF8

Write-Host '[6/6] 完成'
Write-Host "  安装目录：$outDir"
Write-Host "  分发包：$finalZip ($sizeMb MB)"
Write-Host "  SHA256：$hash"
