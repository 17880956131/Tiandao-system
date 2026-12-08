# -*- coding: utf-8 -*-
# 天道服务端独立进程控制（2026-08-21）
# ------------------------------------------------------------------
# 目的：服务端常驻"单独进程"，不依赖任何终端/会话；一键"拉新+热更"。
#   start    启动独立后台进程（pythonw，无窗口），日志落 data/logs/chat_server.log
#   stop     停止服务端进程（按 5050 监听端口定位，不误杀其他进程）
#   restart  stop + start（= 代码改动后热更）
#   pull      git pull 拉取最新代码 → restart（= 拉新 + 热更）
#   status   查询进程/端口/最近日志
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts/server_ctl.ps1 start
#   powershell -ExecutionPolicy Bypass -File scripts/server_ctl.ps1 pull
# ------------------------------------------------------------------
param(
    [ValidateSet('start', 'stop', 'restart', 'status', 'pull')]
    [string]$Action = 'status'
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$SrcDir = Join-Path $Root 'src'
$LogDir = Join-Path $Root 'data\logs'
$LogFile = Join-Path $LogDir 'chat_server.log'
$Module = 'common.L5_2_services.api.servers.chat'
$HttpPort = 5050

# ── Python 解释器自动探测：pyvenv.cfg home（裸基础解释器）→ .venv shim → 系统 SDK → PATH ──
# [2026-11-12] 优先裸基础解释器：venv 上下文（sys.prefix 指向 .venv）下 cv2 CAP_DSHOW
# 恒 isOpened=False（实测 3 个 venv 全 False / 2 个裸解释器全 True），详见 pyvenv.cfg home。
function Find-Python {
    $cfgPath = Join-Path $Root '.venv\pyvenv.cfg'
    if (Test-Path -LiteralPath $cfgPath) {
        $homeLine = Get-Content -LiteralPath $cfgPath | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
        if ($homeLine) {
            $baseHome = ($homeLine -split '=', 2)[1].Trim()
            $basePy = Join-Path $baseHome 'python.exe'
            if (Test-Path -LiteralPath $basePy) { return @{ exe = $basePy; name = 'pyvenv.cfg home' } }
        }
    }
    $venvPy = Join-Path $Root '.venv\Scripts\python.exe'
    if (Test-Path $venvPy) { return @{ exe = $venvPy; name = '.venv' } }
    foreach ($base in @("$env:USERPROFILE\python-sdk", 'C:\python-sdk', 'C:\Python310')) {
        $cand = Join-Path $base 'python.exe'
        if (Test-Path $cand) { return @{ exe = $cand; name = $base } }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return @{ exe = $cmd.Source; name = 'PATH' } }
    throw '未找到 Python 解释器（.venv / python-sdk / PATH 均无）'
}

# ── 定位 5050 监听进程 ──
function Get-ServerPid {
    $conn = Get-NetTCPConnection -State Listen -LocalPort $HttpPort -ErrorAction SilentlyContinue
    if ($conn) { return $conn[0].OwningProcess }
    return $null
}

# ── 启动独立后台进程（pythonw 无窗口，日志重定向，进程脱离调用方）──
function Start-Server {
    if (Get-ServerPid) {
        Write-Host "[server_ctl] 服务端已在运行 (PID $(Get-ServerPid))，无需重复启动" -ForegroundColor Yellow
        return
    }
    $py = Find-Python
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
    # [2026-11-12] 裸基础解释器不自带 venv 依赖，注入 src + site-packages（Start-Process 继承此环境）
    if ($py.name -ne '.venv') {
        $env:PYTHONPATH = "$SrcDir;$(Join-Path $Root '.venv\Lib\site-packages')"
    }

    $pyw = $py.exe -replace 'python\.exe$', 'pythonw.exe'
    if (-not (Test-Path $pyw)) { $pyw = $py.exe }  # 无 pythonw 时退回前台解释器

    # 后台启动：工作目录 src（模块 import 依赖），日志重定向
    $proc = Start-Process -FilePath $pyw -ArgumentList '-m', $Module -WorkingDirectory $SrcDir `
        -RedirectStandardOutput $LogFile -RedirectStandardError ($LogFile + '.err') `
        -WindowStyle Hidden -PassThru

    # 等待端口就绪（最多 60s）
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        if (Get-ServerPid) { $ready = $true; break }
        if ($proc.HasExited) { break }
    }
    if ($ready) {
        Write-Host "[server_ctl] 服务端已启动（独立进程 PID $($proc.Id)），端口 $HttpPort 就绪" -ForegroundColor Green
        Write-Host "           日志: $LogFile"
    } else {
        Write-Host "[server_ctl] 启动超时或进程退出，请查看日志 $LogFile" -ForegroundColor Red
        if (Test-Path ($LogFile + '.err')) { Get-Content ($LogFile + '.err') -Tail 20 }
    }
}

# ── 停止服务端 ──
function Stop-Server {
    $srvPid = Get-ServerPid
    if (-not $srvPid) {
        Write-Host "[server_ctl] 服务端未在运行" -ForegroundColor Yellow
        return
    }
    Stop-Process -Id $srvPid -Force
    for ($i = 0; $i -lt 10; $i++) {
        Start-Sleep -Milliseconds 500
        if (-not (Get-ServerPid)) { break }
    }
    Write-Host "[server_ctl] 服务端已停止 (PID $srvPid)" -ForegroundColor Green
}

# ── git 拉新（项目根）──
function Pull-Latest {
    if (-not (Test-Path (Join-Path $Root '.git'))) {
        Write-Host "[server_ctl] 项目非 git 仓库，跳过拉新" -ForegroundColor Yellow
        return
    }
    Push-Location $Root
    try {
        Write-Host "[server_ctl] git pull 拉取最新代码..."
        git pull
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[server_ctl] git pull 失败（exit=$LASTEXITCODE），中止热更" -ForegroundColor Red
            return
        }
        Write-Host "[server_ctl] 代码已更新" -ForegroundColor Green
    } finally {
        Pop-Location
    }
}

# ── 状态 ──
function Show-Status {
    $srvPid = Get-ServerPid
    if ($srvPid) {
        Write-Host "[server_ctl] 服务端运行中 (PID $srvPid, 端口 $HttpPort)" -ForegroundColor Green
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$HttpPort/api/discover" -TimeoutSec 5
            Write-Host "           /api/discover: ok=$($r.ok) server=$($r.server)"
        } catch {
            Write-Host "           端口在监听但 /api/discover 未响应: $($_.Exception.Message)" -ForegroundColor Yellow
        }
    } else {
        Write-Host "[server_ctl] 服务端未运行（用 start 启动）" -ForegroundColor Yellow
    }
    if (Test-Path $LogFile) {
        Write-Host "           最近日志:"
        Get-Content $LogFile -Tail 5 | ForEach-Object { Write-Host "             $_" }
    }
}

switch ($Action) {
    'start'   { Start-Server }
    'stop'    { Stop-Server }
    'restart' { Stop-Server; Start-Server }
    'pull'    { Stop-Server; Pull-Latest; Start-Server }
    'status'  { Show-Status }
}
