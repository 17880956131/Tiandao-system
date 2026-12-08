<#
.SYNOPSIS
  一键从手机拉取天道移动端模型/数据文件到电脑（2026-08-22）

.DESCRIPTION
  App 私有目录普通 adb pull 无权限（/data/data 受保护），debug 版可用 run-as 读取。
  本脚本通过 adb exec-out + run-as cat 输出字节流，再用 cmd 重定向写文件，
  保证二进制（.bin 模型）字节安全。

.PARAMETER Package
  App 包名，默认 com.tiandao.tiandao_mobile_client

.PARAMETER SubPath
  应用私有目录下要拉取的子目录：
    files/models      whisper.cpp 模型（small.bin 等）
    files/model_hub   模型中枢下载的模型
    files/update_packs  补丁更新资源
    files            全部文件
  默认 files/models

.PARAMETER OutDir
  本地输出目录，默认 <项目根>/data/models（规范模型目录）

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\pull_phone_model.ps1
  powershell -ExecutionPolicy Bypass -File scripts\pull_phone_model.ps1 -SubPath files
#>
param(
  [string]$Package = 'com.tiandao.tiandao_mobile_client',
  [string]$SubPath = 'files/models',
  [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'

# ── 定位 adb（优先环境变量 SDK 路径，回退 PATH）──
$adb = Join-Path $env:LOCALAPPDATA 'Android\sdk\platform-tools\adb.exe'
if (-not (Test-Path $adb) -and $env:ANDROID_HOME) {
  $adb = Join-Path $env:ANDROID_HOME 'platform-tools\adb.exe'
}
if (-not (Test-Path $adb)) {
  $cmdAdb = Get-Command adb -ErrorAction SilentlyContinue
  if (-not $cmdAdb) { Write-Error '未找到 adb（请安装 Android SDK platform-tools）'; exit 1 }
  $adb = $cmdAdb.Source
}

# ── 设备检查 ──
$devices = & $adb devices | Select-String 'device$'
if (-not $devices) {
  Write-Error '未检测到已连接设备（请连接手机并开启 USB 调试）'
  exit 1
}

# ── 输出目录 ──
if (-not $OutDir) {
  $OutDir = Join-Path (Split-Path $PSScriptRoot -Parent) 'data\models'
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$base = "/data/data/$Package"
Write-Host "== 列出 $base/$SubPath 下的文件 =="
$files = & $adb shell "run-as $Package find $base/$SubPath -type f 2>/dev/null" | ForEach-Object { $_.Trim() } | Where-Object { $_ }
if (-not $files) {
  Write-Warning "$base/$SubPath 下没有可拉取的文件（目录可能不存在或未配对运行过）"
  exit 0
}
$files | ForEach-Object { Write-Host "  $_" }

# ── 逐个拉取：exec-out + run-as cat → cmd 重定向（字节安全）──
Write-Host "== 开始拉取到 $OutDir =="
$count = 0
foreach ($f in $files) {
  $name = $f.Replace("$base/$SubPath/", '').Replace("$base/", '')
  $safe = $name -replace '[\\/:*?"<>|]', '_'
  $local = Join-Path $OutDir $safe
  # 注意：PowerShell 原生重定向会按文本编码处理，损坏二进制；
  # 用 cmd.exe /c 重定向保证字节原样落盘。
  & cmd.exe /c "`"$adb`" exec-out run-as $Package cat `"$f`" > `"$local`""
  if (Test-Path $local) {
    $size = (Get-Item $local).Length
    Write-Host ("  [{0,10:N1} KB] {1}" -f ($size / 1KB), $name)
    $count++
  } else {
    Write-Warning "  拉取失败: $name"
  }
}
Write-Host "== 完成：共 $count 个文件 → $OutDir =="
