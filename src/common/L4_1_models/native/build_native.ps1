# build_native.ps1 — 构建 native 加速层共享库
#
# 参考 Colibri/Scritty 架构设计：C/C++ 核心计算 + Python 业务逻辑
#
# 用法:
#   .\build_native.ps1           # 构建所有可编译的模块
#   .\build_native.ps1 -Clean    # 清理构建产物
#
# 编译器要求:
#   - g++ (mingw-w64)  for .cc → .dll
#   - nvcc            for .cu → .dll  (可选，CUDA 加速)
#
# 当前环境:
#   - g++ 15.2.0 (mingw-w64)  ✅ 可用
#   - nvcc                    ❌ 不可用 → lif_neuron.cu 跳过

param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$nativeDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $nativeDir

# 输出目录（与源码同目录，方便 ctypes 加载）
$outDir = $nativeDir

if ($Clean) {
    Write-Host "=== 清理构建产物 ===" -ForegroundColor Cyan
    Get-ChildItem -Path $nativeDir -Recurse -Include "*.dll","*.o","*.so" | Remove-Item -Force
    Write-Host "清理完成" -ForegroundColor Green
    return
}

Write-Host "=== Tiandao Native 加速层构建 ===" -ForegroundColor Cyan
Write-Host "输出目录: $outDir"
Write-Host ""

# ── 检测编译器 ──
$gpp = Get-Command g++ -ErrorAction SilentlyContinue
$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue

if (-not $gpp) {
    Write-Host "❌ g++ 不可用，无法构建 C++ 模块" -ForegroundColor Red
    Write-Host "   请安装 mingw-w64 或 MSYS2 工具链" -ForegroundColor Yellow
    exit 1
}

Write-Host "✅ g++: $($gpp.Source)" -ForegroundColor Green
if ($nvcc) {
    Write-Host "✅ nvcc: $($nvcc.Source)" -ForegroundColor Green
} else {
    Write-Host "⚠️  nvcc 不可用，CUDA 模块 (lif_neuron.cu) 将跳过" -ForegroundColor Yellow
}
Write-Host ""

# ── 编译 frame_encoder.cc ──
Write-Host "[1/3] 编译 frame_encoder.cc (视觉帧编码)..." -ForegroundColor Cyan
$frameSrc = Join-Path $nativeDir "vision\frame_encoder.cc"
$frameOut = Join-Path $outDir "frame_encoder.dll"
& g++ -shared -static -O2 -o $frameOut $frameSrc 2>&1
if ($LASTEXITCODE -eq 0) {
    $size = (Get-Item $frameOut).Length / 1KB
    Write-Host "   ✅ frame_encoder.dll ($([math]::Round($size, 1)) KB)" -ForegroundColor Green
} else {
    Write-Host "   ❌ frame_encoder.cc 编译失败" -ForegroundColor Red
    exit 1
}

# ── 编译 vector_search.cc ──
Write-Host "[2/3] 编译 vector_search.cc (向量检索)..." -ForegroundColor Cyan
$vecSrc = Join-Path $nativeDir "memory\vector_search.cc"
$vecOut = Join-Path $outDir "vector_search.dll"
& g++ -shared -static -O2 -o $vecOut $vecSrc 2>&1
if ($LASTEXITCODE -eq 0) {
    $size = (Get-Item $vecOut).Length / 1KB
    Write-Host "   ✅ vector_search.dll ($([math]::Round($size, 1)) KB)" -ForegroundColor Green
} else {
    Write-Host "   ❌ vector_search.cc 编译失败" -ForegroundColor Red
    exit 1
}

# ── 尝试编译 lif_neuron.cu ──
Write-Host "[3/3] 编译 lif_neuron.cu (SNN LIF 神经元)..." -ForegroundColor Cyan
$lifSrc = Join-Path $nativeDir "snn\lif_neuron.cu"
if ($nvcc) {
    $lifOut = Join-Path $outDir "lif_neuron.dll"
    & nvcc -shared -O2 -o $lifOut $lifSrc 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "   ✅ lif_neuron.dll" -ForegroundColor Green
    } else {
        Write-Host "   ⚠️  lif_neuron.cu 编译失败（保留 Python 实现）" -ForegroundColor Yellow
    }
} else {
    Write-Host "   ⏭️  跳过（nvcc 不可用，保留 Python SNN 实现）" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== 构建完成 ===" -ForegroundColor Green
Write-Host "DLL 文件位于: $outDir"
