# -*- coding: utf-8 -*-
# 天道 SAPI TTS 代理（中 IL 常驻）启动/停止/状态脚本（2026-12-07，B1 闭合）
# ------------------------------------------------------------------
# 背景：venv python 带 Low Mandatory Label，派生进程为低 IL，System.Speech SAPI
#       在低 IL 下 SelectVoice/Speak 被拒；本脚本用裸 base python310（中 IL）启动
#       scripts\tts_sapi_broker.py，低 IL 项目进程经 loopback 调 /tts 取真实 wav。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\start_tts_broker.ps1 start
#   powershell -ExecutionPolicy Bypass -File scripts\start_tts_broker.ps1 status
#   powershell -ExecutionPolicy Bypass -File scripts\start_tts_broker.ps1 stop
# ------------------------------------------------------------------
param(
    [ValidateSet('start', 'stop', 'status')]
    [string]$Action = 'start'
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$BrokerScript = Join-Path $Root 'scripts\tts_sapi_broker.py'
$LogDir = Join-Path $Root 'data\logs'
$LogFile = Join-Path $LogDir 'tts_broker.log'
$BrokerPort = [int]$env:TIANDAO_TTS_BROKER_PORT
if (-not $BrokerPort) { $BrokerPort = 18765 }

# ── 裸基础解释器（中 IL，禁止用 venv python shim）──
function Find-BasePython {
    $cfgPath = Join-Path $Root '.venv\pyvenv.cfg'
    if (Test-Path -LiteralPath $cfgPath) {
        $homeLine = Get-Content -LiteralPath $cfgPath |
            Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
        if ($homeLine) {
            $baseHome = ($homeLine -split '=', 2)[1].Trim()
            $basePy = Join-Path $baseHome 'python.exe'
            if (Test-Path -LiteralPath $basePy) { return $basePy }
        }
    }
    $envFallback = $env:TIANDAO_BASE_PYTHON
    if ($envFallback -and (Test-Path -LiteralPath $envFallback)) { return $envFallback }
    throw '未找到裸 base python310（pyvenv.cfg home 缺失，请设置 TIANDAO_BASE_PYTHON 环境变量）'
}

function Get-BrokerPid {
    $conn = Get-NetTCPConnection -State Listen -LocalPort $BrokerPort -ErrorAction SilentlyContinue
    if ($conn) { return $conn[0].OwningProcess }
    return $null
}

function Start-Broker {
    if (Get-BrokerPid) {
        Write-Host "[tts_broker] 已在运行 (PID $(Get-BrokerPid))，端口 $BrokerPort" -ForegroundColor Yellow
        return
    }
    if (-not (Test-Path -LiteralPath $BrokerScript)) {
        throw "代理脚本缺失: $BrokerScript"
    }
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
    $py = Find-BasePython
    $proc = Start-Process -FilePath $py -ArgumentList "`"$BrokerScript`"" `
        -WorkingDirectory $Root -RedirectStandardOutput $LogFile `
        -RedirectStandardError ($LogFile + '.err') -WindowStyle Hidden -PassThru
    # 等待端口就绪（最多 30s）
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        if (Get-BrokerPid) { $ready = $true; break }
        if ($proc.HasExited) { break }
    }
    if ($ready) {
        Write-Host "[tts_broker] 已启动（PID $($proc.Id)，base python 中 IL，端口 $BrokerPort）" -ForegroundColor Green
    } else {
        Write-Host "[tts_broker] 启动超时或进程退出，见日志 $LogFile" -ForegroundColor Red
        if (Test-Path ($LogFile + '.err')) { Get-Content ($LogFile + '.err') -Tail 20 }
    }
}

function Stop-Broker {
    $pid_ = Get-BrokerPid
    if (-not $pid_) {
        Write-Host "[tts_broker] 未在运行" -ForegroundColor Yellow
        return
    }
    Stop-Process -Id $pid_ -Force
    for ($i = 0; $i -lt 10; $i++) {
        Start-Sleep -Milliseconds 500
        if (-not (Get-BrokerPid)) { break }
    }
    Write-Host "[tts_broker] 已停止 (PID $pid_)" -ForegroundColor Green
}

function Show-Status {
    $pid_ = Get-BrokerPid
    if ($pid_) {
        Write-Host "[tts_broker] 运行中 (PID $pid_, 端口 $BrokerPort)" -ForegroundColor Green
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$BrokerPort/ping" -TimeoutSec 5
            Write-Host "           /ping: ok=$($r.ok) msg=$($r.msg)"
        } catch {
            Write-Host "           端口监听但 /ping 无响应: $($_.Exception.Message)" -ForegroundColor Yellow
        }
    } else {
        Write-Host "[tts_broker] 未运行" -ForegroundColor Yellow
    }
}

switch ($Action) {
    'start'  { Start-Broker }
    'stop'   { Stop-Broker }
    'status' { Show-Status }
}
