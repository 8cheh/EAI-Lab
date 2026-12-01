# 具身智能实验室 · 整理干净的可提交源码 zip
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File Scripts\build_source_zip.ps1
# 产物：build\EAI-Lab-Source-v1.1.zip
# 规则：按 .gitignore 排除依赖/缓存/运行时数据/构建产物，并额外剔除开发期临时文件。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$build = Join-Path $root 'build'
$stage = Join-Path (Join-Path $root '.build') 'src_stage\EAI-Lab'
$finalZip = Join-Path $build 'EAI-Lab-Source-v1.1.zip'

function Copy-Tree([string]$src, [string]$dst, [string[]]$exclude = @()) {
    $extra = @('/E', '/NFL', '/NDL', '/NJH', '/NJS', '/NP', '/R:1', '/W:1')
    if ($exclude.Count -gt 0) { $extra += @('/XD') + $exclude }
    robocopy $src $dst @extra | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy 失败（$LASTEXITCODE）：$src -> $dst" }
}

Write-Host '[1/5] 清理暂存目录 ...'
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

Write-Host '[2/5] 复制源码与文档（排除依赖/缓存/数据）...'
# 顶层源码目录
foreach ($d in @('GodotClient','PythonBackend','Docs','Installer','Scripts','SimulationModels','Data')) {
    if (Test-Path (Join-Path $root $d)) {
        $ex = @('__pycache__','.venv','.godot','.pytest_cache','logs','database',
                'demonstrations','models','runs','exports','scripts')
        Copy-Tree (Join-Path $root $d) (Join-Path $stage $d) $ex
    }
}
# 顶层文件（保留 .gitignore / README）
foreach ($f in @('README.md','.gitignore')) {
    if (Test-Path (Join-Path $root $f)) { Copy-Item (Join-Path $root $f) (Join-Path $stage $f) -Force }
}

Write-Host '[3/5] 删除开发期临时文件 ...'
Get-ChildItem $stage -Recurse -Force -Include '*.log','*.tmp','*.pyc','*.pyo','probe_*.gd' -ErrorAction SilentlyContinue |
    Remove-Item -Force -ErrorAction SilentlyContinue
# 空 Data 子目录保留为结构占位
foreach ($d in @('Data\database','Data\demonstrations','Data\models','Data\runs','Data\exports','Data\logs')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage $d) | Out-Null
}

Write-Host '[4/5] 生成源码 zip ...'
if (Test-Path $finalZip) { Remove-Item $finalZip -Force }
tar.exe -a -c -f $finalZip -C (Split-Path -Parent $stage) 'EAI-Lab'
if ($LASTEXITCODE -ne 0) { throw '源码 zip 打包失败' }

Write-Host '[5/5] 校验 ...'
$hash = (Get-FileHash $finalZip -Algorithm SHA256).Hash
$sizeMb = [math]::Round((Get-Item $finalZip).Length / 1MB, 2)
"EAI-Lab-Source-v1.1.zip`nSize: $sizeMb MB`nSHA256: $hash`nBuilt: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`n" |
    Set-Content (Join-Path $build 'SOURCE-SHA256.txt') -Encoding UTF8
Write-Host "  源码包：$finalZip ($sizeMb MB)"
Write-Host "  SHA256：$hash"
