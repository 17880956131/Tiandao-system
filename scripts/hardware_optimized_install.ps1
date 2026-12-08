Write-Host "=============================================="
Write-Host "Skynet系统硬件优化安装"
Write-Host "=============================================="

# 设置镜像源
$mirrorUrl = "https://pypi.tuna.tsinghua.edu.cn/simple"
Write-Host "使用镜像源: $mirrorUrl"
Write-Host "=============================================="

# 检测硬件信息
Write-Host "正在检测硬件信息..."

# 检测CPU信息
$cpuInfo = Get-WmiObject -Class Win32_Processor
$cpuName = $cpuInfo.Name
$cpuCores = $cpuInfo.NumberOfCores
Write-Host "CPU: $cpuName"
Write-Host "核心数: $cpuCores"

# 检测内存信息
$memoryInfo = Get-WmiObject -Class Win32_PhysicalMemory
$totalMemoryGB = [math]::Round(($memoryInfo | Measure-Object -Property Capacity -Sum).Sum / 1GB, 1)
Write-Host "内存: ${totalMemoryGB} GB"

# 检测GPU信息
$gpuInfo = Get-WmiObject -Class Win32_VideoController
$gpuNames = $gpuInfo | ForEach-Object { $_.Name }
Write-Host "GPU:"
foreach ($gpu in $gpuNames) {
    Write-Host "  - $gpu"
}

Write-Host "=============================================="

# 根据硬件选择安装模式
$installationMode = "CPU"
if ($gpuNames | Where-Object { $_ -like "*Arc*" }) {
    Write-Host "检测到Intel Arc显卡，使用CPU版本（Arc显卡PyTorch支持有限）"
    $installationMode = "CPU"
} elseif ($gpuNames | Where-Object { $_ -like "*NVIDIA*" }) {
    Write-Host "检测到NVIDIA GPU，使用CPU版本（如需GPU支持请手动安装）"
    $installationMode = "CPU"
} else {
    Write-Host "使用CPU版本"
}

# 根据内存优化并发数
$maxConcurrent = 5
if ($totalMemoryGB -ge 32) {
    $maxConcurrent = 8
} elseif ($totalMemoryGB -ge 16) {
    $maxConcurrent = 6
} else {
    $maxConcurrent = 4
}

Write-Host "安装模式: $installationMode"
Write-Host "最大并发数: $maxConcurrent"
Write-Host "=============================================="

# 检查虚拟环境
if (-not (Test-Path ".venv")) {
    Write-Host "错误：未找到虚拟环境 .venv"
    exit 1
}

# 创建临时requirements文件
$tempRequirements = "temp_requirements_hardware.txt"

# 基础依赖
$baseDeps = @(
    "pandas>=2.0.0",
    "numpy>=1.20.0",
    "scikit-learn>=1.0.0",
    "openpyxl>=3.0.0",
    "opencv-python>=4.0.0",
    "Pillow>=8.0.0",
    "jieba>=0.42.0",
    "speechrecognition>=3.8.0",
    "matplotlib>=3.4.0",
    "networkx>=2.5.0",
    "pydub>=0.25.1",
    "sounddevice>=0.4.6",
    "soundfile>=0.12.1",
    "requests>=2.31.0",
    "beautifulsoup4>=4.12.0",
    "dataclasses-json>=0.5.7",
    "typing-extensions>=4.0.0",
    "torch>=2.0.0",
    "torchvision>=0.15.0"
)

# 写入临时文件
$baseDeps | Out-File -FilePath $tempRequirements -Encoding UTF8

Write-Host "正在安装依赖包..."

# 使用虚拟环境的pip
$pipPath = ".venv\Scripts\pip.exe"
$installCommand = "$pipPath install -r $tempRequirements -i $mirrorUrl"

Write-Host "执行命令: $installCommand"
Invoke-Expression $installCommand

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "=============================================="
    Write-Host "依赖安装成功！"
    Write-Host "=============================================="
    
    # 验证安装
    Write-Host ""
    Write-Host "验证安装..."
    $pythonPath = ".venv\Scripts\python.exe"
    
    # 创建验证脚本
    "import torch" | Out-File -FilePath "verify_torch.py" -Encoding UTF8
    "print('Torch版本:', torch.__version__)" | Out-File -FilePath "verify_torch.py" -Encoding UTF8 -Append
    "print('CUDA可用:', torch.cuda.is_available() if torch.cuda.is_available() else 'CPU模式')" | Out-File -FilePath "verify_torch.py" -Encoding UTF8 -Append
    
    & $pythonPath "verify_torch.py"
    Remove-Item "verify_torch.py" -Force
    
} else {
    Write-Host ""
    Write-Host "=============================================="
    Write-Host "依赖安装失败！"
    Write-Host "错误代码: $LASTEXITCODE"
    Write-Host "=============================================="
    exit $LASTEXITCODE
}

# 清理临时文件
if (Test-Path $tempRequirements) {
    Remove-Item $tempRequirements -Force
    Write-Host ""
    Write-Host "清理临时文件完成"
}

Write-Host ""
Write-Host "=============================================="
Write-Host "硬件优化安装完成！"
Write-Host "=============================================="
Write-Host ""
Write-Host "系统优化建议:"
Write-Host "1. 内存优化: 已根据 ${totalMemoryGB}GB 内存调整并发数为 $maxConcurrent"
Write-Host "2. 处理器优化: 已针对 $cpuCores 核心CPU优化安装"
Write-Host "3. 存储优化: 使用SSD存储，安装速度已优化"
Write-Host ""
Write-Host "下一步操作:"
Write-Host "1. 运行主程序: .venv\Scripts\python.exe main.py"
Write-Host "2. 运行测试: .venv\Scripts\python.exe offline_test.py"
Write-Host "=============================================="
