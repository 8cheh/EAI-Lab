# 具身智能实验室 · 启动脚本（由 start-lab.bat 调用）
param(
    [switch]$TestOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root 'PythonBackend\.venv\Scripts\python.exe'
$mainPy = Join-Path $root 'PythonBackend\main.py'
$godot = Join-Path $root 'tools\godot\Godot_v4.7.2-stable_win64.exe'
$project = Join-Path $root 'GodotClient'
$dataDir = Join-Path $root 'Data'
$logDir = Join-Path $dataDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
foreach ($d in @('database','demonstrations','models','runs','scripts','flows','experiments','exports')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $dataDir $d) | Out-Null
}

if (-not (Test-Path $python)) { Write-Host "[错误] 缺少 Python 环境：$python"; Start-Sleep 5; exit 1 }
if (-not (Test-Path $mainPy)) { Write-Host "[错误] 缺少后端：$mainPy"; Start-Sleep 5; exit 1 }
if (-not (Test-Path $godot)) { Write-Host "[错误] 缺少 Godot 运行时：$godot"; Start-Sleep 5; exit 1 }

function Test-Backend {
    try {
        $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2
        return ($r.status -eq 'running')
    } catch { return $false }
}

$started = $false
if (-not (Test-Backend)) {
    Write-Host '正在启动 MuJoCo 后端（首次启动约 5-15 秒）...'
    $log = Join-Path $logDir 'backend.log'
    $errLog = Join-Path $logDir 'backend.err.log'
    $args = '"' + $mainPy + '" --log-level warning'
    Start-Process -FilePath $python -ArgumentList $args -WorkingDirectory $root `
        -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $errLog | Out-Null
    $started = $true
    $ok = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Backend) { $ok = $true; break }
    }
    if (-not $ok) {
        Write-Host '[错误] 后端 90 秒内未就绪。日志：Data\logs\backend.log / backend.err.log'
        Write-Host '常见原因：端口 8765 被占用、Python 环境不完整、杀毒软件拦截。'
        exit 1
    }
}

if ($TestOnly) {
    $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 5
    Write-Host ("测试通过：后端状态=" + $h.status + "，场景=" + $h.sim.scene)
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like '*PythonBackend\main.py*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    exit 0
}

Write-Host '启动 3D 实验室客户端...'
$client = Start-Process -FilePath $godot -ArgumentList @('--path', $project, '--resolution', '1600x900', '--position', '60,40') -WorkingDirectory $root -PassThru
$client.WaitForExit()

if ($started) {
    Write-Host '客户端已退出，正在关闭后端...'
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like '*PythonBackend\main.py*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
exit 0
