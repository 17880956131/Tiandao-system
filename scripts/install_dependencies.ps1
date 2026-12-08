<#
.SYNOPSIS
Skynet system dependency installation script - Optimized Torch download

.DESCRIPTION
This script uses domestic mirror sources to accelerate download and installation of Torch and other dependency packages
Supports CPU and GPU versions of Torch installation options

.EXAMPLE
.\install_dependencies.ps1 -Mode CPU
Install CPU version of Torch dependencies

.EXAMPLE
.\install_dependencies.ps1 -Mode GPU -CUDA 11.8
Install GPU Torch dependencies with CUDA 11.8

.PARAMETER Mode
Installation mode: CPU or GPU

.PARAMETER CUDA
CUDA version: 11.7, 11.8, 12.1 (only valid in GPU mode)

.PARAMETER Mirror
Mirror source: tsinghua, aliyun, douban
#>

param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("CPU", "GPU")]
    [string]$Mode,
    
    [Parameter(Mandatory=$false)]
    [ValidateSet("11.7", "11.8", "12.1")]
    [string]$CUDA = "11.8",
    
    [Parameter(Mandatory=$false)]
    [ValidateSet("tsinghua", "aliyun", "douban")]
    [string]$Mirror = "tsinghua"
)

# Set mirror sources
$mirrorUrls = @{
    "tsinghua" = "https://pypi.tuna.tsinghua.edu.cn/simple"
    "aliyun" = "https://mirrors.aliyun.com/pypi/simple/"
    "douban" = "https://pypi.douban.com/simple/"
}

$mirrorUrl = $mirrorUrls[$Mirror]

Write-Host "=============================================="
Write-Host "Skynet System Dependency Installation"
Write-Host "=============================================="
Write-Host "Installation Mode: $Mode"
if ($Mode -eq "GPU") {
    Write-Host "CUDA Version: $CUDA"
}
Write-Host "Mirror Source: $Mirror ($mirrorUrl)"
Write-Host "=============================================="

# Check virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "Error: Virtual environment .venv not found"
    Write-Host "Please create virtual environment first: python -m venv .venv"
    exit 1
}

# Create temporary requirements file
$tempRequirements = "temp_requirements.txt"

# Base dependencies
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
    "typing-extensions>=4.0.0"
)

# Add Torch dependencies
if ($Mode -eq "CPU") {
    $baseDeps += "torch>=2.0.0"
    $baseDeps += "torchvision>=0.15.0"
} else {
    # GPU version - use official PyTorch install command
    Write-Host "GPU mode requires special installation from PyTorch official website"
    Write-Host "Please install GPU version manually using: pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu$CUDA"
    exit 0
}

# Write to temporary file
$baseDeps | Out-File -FilePath $tempRequirements -Encoding UTF8

Write-Host "Installing dependencies..."
Write-Host "Using mirror: $mirrorUrl"

# Use virtual environment's pip
$pipPath = ".venv\Scripts\pip.exe"
$installCommand = "$pipPath install -r $tempRequirements -i $mirrorUrl"

try {
    Write-Host "Executing: $installCommand"
    Invoke-Expression $installCommand
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "=============================================="
        Write-Host "✅ Dependencies installed successfully!"
        Write-Host "=============================================="
        
        # Verify installation
        Write-Host ""
        Write-Host "Verifying installation..."
        $pythonPath = ".venv\Scripts\python.exe"
        
        # Create verification script
        $verifyScript = @"
import torch
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available() if torch.cuda.is_available() else 'CPU mode')
"@
        
        $verifyScript | Out-File -FilePath "verify_torch.py" -Encoding UTF8
        & $pythonPath "verify_torch.py"
        Remove-Item "verify_torch.py" -Force
        
    } else {
        Write-Host ""
        Write-Host "=============================================="
        Write-Host "❌ Failed to install dependencies!"
        Write-Host "Error code: $LASTEXITCODE"
        Write-Host "=============================================="
        exit $LASTEXITCODE
    }
    
} catch {
    Write-Host ""
    Write-Host "=============================================="
    Write-Host "❌ Exception during installation: $_"
    Write-Host "=============================================="
    exit 1
} finally {
    # Clean up temporary file
    if (Test-Path $tempRequirements) {
        Remove-Item $tempRequirements -Force
        Write-Host ""
        Write-Host "Cleaned temporary files"
    }
}

Write-Host ""
Write-Host "=============================================="
Write-Host "Installation completed!"
Write-Host "=============================================="
Write-Host ""
Write-Host "Next steps:"
Write-Host "1. Run main program: .venv\Scripts\python.exe main.py"
Write-Host "2. Run tests: .venv\Scripts\python.exe offline_test.py"
Write-Host "=============================================="