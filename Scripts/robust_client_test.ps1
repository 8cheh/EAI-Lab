$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$env:APPDATA = "$root\.godot_appdata"
$env:EAI_TAB_CYCLE = '1'
$env:EAI_DRAG_TEST = '1'
$env:EAI_NO_WELCOME = '1'
$godot = "$root\tools\godot\Godot_v4.7.2-stable_win64_console.exe"
$project = "$root\GodotClient"
$log = "$root\Data\logs\client_longrun.log"
Remove-Item $log, "$log.err" -ErrorAction SilentlyContinue

function Start-Backend {
    Start-Process -FilePath "$root\PythonBackend\.venv\Scripts\python.exe" `
        -ArgumentList @("$root\PythonBackend\main.py", '--log-level', 'warning') `
        -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput "$root\Data\logs\backend_longrun.log" `
        -RedirectStandardError "$root\Data\logs\backend_longrun.err.log" | Out-Null
}

function Wait-Health([int]$seconds = 40) {
    for ($i = 0; $i -lt $seconds; $i++) {
        try {
            $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2
            if ($r.status -eq 'running') { return $true }
        } catch { }
        Start-Sleep -Seconds 1
    }
    return $false
}

Write-Host '[1] start client (tab cycle + drag diag)'
$client = Start-Process -FilePath $godot `
    -ArgumentList @('--headless', '--path', $project, '--fixed-fps', '60', '--quit-after', '3000') `
    -WorkingDirectory $project -WindowStyle Hidden `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru

Start-Sleep -Seconds 6

Write-Host '[2] scene churn while client runs'
foreach ($p in @('vision', 'pick_place', 'stacking', 'basic', 'random_7', 'basic')) {
    try {
        $body = @{ name = $p } | ConvertTo-Json
        Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/scene/preset' -Method Post `
            -ContentType 'application/json' -Body $body -TimeoutSec 20 | Out-Null
        Write-Host "  preset -> $p"
    } catch { Write-Host "  preset $p failed: $($_.Exception.Message)" }
    Start-Sleep -Seconds 2
}

Write-Host '[3] kill backend, then restart to test client reconnect'
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'main\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 5
Start-Backend | Out-Null
if (Wait-Health 45) { Write-Host '  backend restarted OK' } else { Write-Host '  backend restart FAILED' }

Write-Host '[4] exercise HTTP endpoints concurrently'
$paths = @('/api/state', '/api/scene', '/api/progress', '/api/models', '/api/medals', '/api/perf')
for ($i = 0; $i -lt 3; $i++) {
    foreach ($p in $paths) {
        try { Invoke-RestMethod -Uri ('http://127.0.0.1:8765' + $p) -TimeoutSec 5 | Out-Null } catch { }
    }
}

Write-Host '[5] wait for client exit'
$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline -and -not $client.HasExited) { Start-Sleep -Milliseconds 500 }
if (-not $client.HasExited) { Stop-Process -Id $client.Id -Force -ErrorAction SilentlyContinue; Write-Host '  client force-killed after timeout' }
else { Write-Host "  client exited code $($client.ExitCode)" }

Start-Sleep -Seconds 2
Write-Host '[6] analyze client log'
$errs = Select-String -Path $log -Pattern 'SCRIPT ERROR|Parse Error' -ErrorAction SilentlyContinue
$cycles = Select-String -Path $log -Pattern 'TAB_CYCLE' -ErrorAction SilentlyContinue
$drag = Select-String -Path $log -Pattern 'DRAG mode=1' -ErrorAction SilentlyContinue
Write-Host ("  tab cycles: " + $cycles.Count + ", drag lines: " + $drag.Count + ", script errors: " + $errs.Count)
if ($errs.Count -gt 0) { $errs | Select-Object -First 10 | ForEach-Object { Write-Host ("  ERR: " + $_.Line) } }
$connFalse = Select-String -Path $log -Pattern 'DRAG conn=false' -ErrorAction SilentlyContinue
Write-Host ("  reconnect events (conn=false): " + $connFalse.Count)
Write-Host '[7] final health'
try {
    $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 5
    Write-Host ("  backend: " + $h.status + ' scene=' + $h.sim.scene)
} catch { Write-Host '  backend DOWN' }
