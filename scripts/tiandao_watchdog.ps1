# -*- coding: utf-8 -*-
# 天道系统 OS 层看门狗（计划任务每 1 分钟调度一次）
# 职责（纯 OS 机制，零模型代码改动）：
#   1. 主进程不存在 → 自动拉起（Start-Process main.py start）
#   2. 主进程僵死（日志 5 分钟无更新）→ 杀 + 拉起
#   3. 系统可用内存 < 1.5GB → 报警写 watchdog.log（应用内守护有 40 秒级响应，
#      此报警是兜底记录）
# 停止方法：schtasks /delete /tn "TiandaoWatchdog" /f
$project = Split-Path -Parent $PSScriptRoot
$watchLog = Join-Path $project "logs\watchdog.log"
$tiandaoLog = Join-Path $project "logs\tiandao.log"
# [P879-9] 规范解释器唯一真源 = pyvenv.cfg home（uv base）。直接拉真实解释器，
# 消除 shim（.venv\Scripts\python.exe）CreateProcessW 转发生成的"监督桩+真身"成对进程
# （shim 父 0.7MB 空壳 + uv 子真身——P865 §13.3 曾把这对计入 PYCOUNT 造成双实例误读）。
$python = Join-Path $project ".venv\Scripts\python.exe"
try {
    $cfgPath = Join-Path $project ".venv\pyvenv.cfg"
    if (Test-Path -LiteralPath $cfgPath) {
        $homeLine = Get-Content -LiteralPath $cfgPath | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
        if ($homeLine) {
            # 注意：变量名不能用 $home——PowerShell 内置只读变量 $HOME（用户主目录），
            # 赋值会抛 SessionStateUnauthorizedAccessException 被 catch 回退 shim（实测 10-25）。
            $baseHome = ($homeLine -split '=', 2)[1].Trim()
            $basePy = Join-Path $baseHome "python.exe"
            if ($baseHome -and (Test-Path -LiteralPath $basePy)) {
                $python = $basePy
            }
        }
    }
} catch {
    Write-WatchLog ("[P879-9] 解析 pyvenv.cfg home 失败，回退 .venv shim: {0}" -f $_.Exception.Message)
}
# [P690-2 2026-11-07] 端口必须与手动启动同构：scripts/start.py 的 --port 默认 7860，
# 原写死 5050 会让看门狗拉起的实例监听错误端口（前端/API 全断）。故不再显式传 --port，
# 交由 main.py start 走同一默认值，保证"看门狗拉起"与"人工启动"完全等价。
$mainArgs = @("main.py", "start", "--no-browser")

# [P993] 层级化关闭协议：主进程与看门狗之间的文件协议目录（与 shutdown_coordinator.py 同构）
$shutdownDir = Join-Path $project "data\state\shutdown"
$reqFile = Join-Path $shutdownDir "request.json"
$ackFile = Join-Path $shutdownDir "ack.json"
$completeFile = Join-Path $shutdownDir "complete.json"
# 天道子进程命令行匹配（仅明确的 worker/mcp/gateway/spawn/chat，排除主进程自身，防误杀）
$childPattern = 'xpu_\w+_worker|audio_worker|p656_perception_worker|perception_gateway|tianwang|multiprocessing\.spawn|spawn_main|servers\.chat'

function Write-WatchLog([string]$msg) {
    Add-Content -Path $watchLog -Value ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8
}

function Write-JsonFile([string]$path, $obj) {
    # 无 BOM UTF-8（Python json 用 utf-8 读取，BOM 会导致解析失败）
    $dir = Split-Path -Parent $path
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $json = $obj | ConvertTo-Json -Depth 6
    [IO.File]::WriteAllText($path, $json, (New-Object Text.UTF8Encoding($false)))
}

function Start-MainProcess {
    # [P690-5 2026-11-08] 上面取的 $python 是 uv base 真身，它不自带 venv 的 site-packages。
    # 不注入 PYTHONPATH 时子进程 scripts/config_sync.py 直接报
    #   ModuleNotFoundError: No module named 'yaml'
    # （2026-11-08 01:06:36 看门狗首次实战拉起即现），导致"看门狗拉起"与"人工启动"
    # 不等价：配置同步整段跳过、启动明显变慢。实测注入后 yaml 6.0.3 / torch 2.14.1+xpu
    # 均可正常导入。只影响本次 Start-Process 派生的子进程。
    $env:PYTHONPATH = (Join-Path $project ".venv\Lib\site-packages")
    Start-Process -FilePath $python -ArgumentList $mainArgs -WorkingDirectory $project -WindowStyle Hidden
    Write-WatchLog "主进程已拉起"
}

function Invoke-CoordinatedShutdown($req) {
    # [P993] 看门狗接管停机：写 ack → 枚举并逐个优雅停止子进程 → 逐个写反馈 → 写 complete
    $nowTs = [double](Get-Date -UFormat %s)
    Write-JsonFile $ackFile @{ ts = $nowTs; watchdog_pid = $PID }
    $grace = [double]$req.child_grace_s
    $mainPid = [int]$req.main_pid
    $procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.ProcessId -ne $mainPid -and $_.CommandLine -match $childPattern })
    $start = Get-Date
    $total = 0; $closed = 0; $forced = 0
    foreach ($p in $procs) {
        $total++
        $cpid = $p.ProcessId
        $needForce = $false
        # 两段式：先 taskkill 不带 /F（对控制台进程发 CTRL 信号，给优雅退出机会），等待 grace
        & taskkill.exe /PID $cpid 2>$null | Out-Null
        $deadline = (Get-Date).AddSeconds($grace)
        while ((Get-Date) -lt $deadline) {
            if (-not (Get-Process -Id $cpid -ErrorAction SilentlyContinue)) { break }
            Start-Sleep -Milliseconds 300
        }
        if (Get-Process -Id $cpid -ErrorAction SilentlyContinue) {
            Stop-Process -Id $cpid -Force -ErrorAction SilentlyContinue
            $needForce = $true
            Start-Sleep -Milliseconds 500
        }
        if (-not (Get-Process -Id $cpid -ErrorAction SilentlyContinue)) { $closed++ }
        if ($needForce) { $forced++ }
        Write-JsonFile (Join-Path $shutdownDir ("child_{0}.json" -f $cpid)) @{
            pid = $cpid; name = $p.Name; cmd = $p.CommandLine
            status = "closed"; forced = $needForce; ts = [double](Get-Date -UFormat %s)
        }
        Write-WatchLog ("协调停机：子进程 PID={0} 已关闭 forced={1}" -f $cpid, $needForce)
    }
    $dur = [Math]::Round(((Get-Date) - $start).TotalSeconds, 2)
    Write-JsonFile $completeFile @{
        ts = [double](Get-Date -UFormat %s); children_total = $total
        children_closed = $closed; children_forced = $forced; duration_s = $dur
    }
    Write-WatchLog ("协调停机完成：子进程 {0}/{1} 关闭，强杀 {2}，耗时 {3}s" -f $closed, $total, $forced, $dur)
}

try {
    # [P993] 层级化关闭协议：优先于拉起逻辑处理停机请求
    if (Test-Path -LiteralPath $completeFile) {
        Write-WatchLog "检测到 complete.json（停机已完成），本次不拉起，直接退出"
        return
    }
    if (Test-Path -LiteralPath $reqFile) {
        try {
            $req = Get-Content -LiteralPath $reqFile -Raw | ConvertFrom-Json
            Write-WatchLog ("检测到关闭指令 request.json main_pid={0}，进入协调停机" -f $req.main_pid)
            Invoke-CoordinatedShutdown $req
        } catch {
            Write-WatchLog ("协调停机异常，回退常规逻辑: {0}" -f $_.Exception.Message)
        }
        return
    }

    # [P723] 主进程识别必须覆盖两条真实入口：
    #   1) scripts\start.py start        —— 人工/start.bat/客户端走的统一入口（当前生产实例即此形态）
    #   2) main.py start --no-browser    —— 本脚本 Start-MainProcess 自己拉起的包装器
    # 旧判据只认 "main.py"+"start"，对 scripts\start.py 一律判"主进程不存在"。
    # 2026-11-10 12:06 启用后实测：每分钟重复拉起一个实例（12:06:14、12:06:33 各一次），
    # 新实例因 7860 端口被占退出，但仍走完整装配吃内存。已补 start.py 分支并排除 worker/gateway。
    $mainProc = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            ($_.CommandLine -match '(?i)main\.py') -or
            ($_.CommandLine -match '(?i)scripts[\\/]+start\.py')
        } |
        Where-Object { $_.CommandLine -notmatch '(?i)start_service|worker|gateway' }

    if (-not $mainProc) {
        # 无主进程 → 自动拉起（持续运行目标）
        Write-WatchLog "检测到主进程不存在 → 自动拉起"
        Start-MainProcess
    }
    else {
        # 僵死检测：[P864] 双通道判定——tiandao.log 与 heartbeat.jsonl 都 5 分钟无更新才算僵死
        # 修复原因：原单日志判定在训练中误杀（light 模式首步编译预热~16分钟日志停写，
        # 10-19 15:25 实锤"日志6分钟无更新→杀+拉起"=训练中实例被杀）。
        # 心跳（P861）run_forever 进入后每 10 秒写——双通道都停=真僵死；
        # boot 阶段心跳未创建但日志在写（组件注册频繁）不触发。
        $logStale = $false
        $hbStale = $false
        if (Test-Path $tiandaoLog) {
            $logLast = (Get-Item $tiandaoLog).LastWriteTime
            if (((Get-Date) - $logLast).TotalMinutes -gt 5) { $logStale = $true }
        }
        $hbPath = Join-Path $project "data\states\heartbeat.jsonl"
        if (Test-Path $hbPath) {
            $hbLast = (Get-Item $hbPath).LastWriteTime
            if (((Get-Date) - $hbLast).TotalMinutes -gt 5) { $hbStale = $true }
        }
        # 心跳存在：双通道都停才判僵死；心跳不存在（boot 早期/无心跳旧实例）：退回单日志判定
        $isStale = if (Test-Path $hbPath) { $logStale -and $hbStale } else { $logStale }
        if ($isStale) {
            $logMin = [Math]::Round(((Get-Date) - (Get-Item $tiandaoLog).LastWriteTime).TotalMinutes, 1)
            $hbMin = if (Test-Path $hbPath) { [Math]::Round(((Get-Date) - (Get-Item $hbPath).LastWriteTime).TotalMinutes, 1) } else { "N/A" }
            Write-WatchLog ("僵死检测：日志 {0} 分钟无更新 + 心跳 {1} 分钟无更新 → 杀+拉起" -f $logMin, $hbMin)
            foreach ($p in $mainProc) {
                Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
            }
            Start-Sleep -Seconds 3
            Start-MainProcess
        }
        # 内存水位兜底报警
        $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
        if ($os) {
            $availGb = [Math]::Round($os.FreePhysicalMemory / 1MB, 1)
            if ($availGb -lt 1.5) {
                Write-WatchLog ("⚠️ 系统可用内存 {0}GB < 1.5GB（应用内守护兜底报警）" -f $availGb)
            }
        }
    }
}
catch {
    Write-WatchLog ("看门狗异常: {0}" -f $_.Exception.Message)
}
