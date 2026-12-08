# 虚拟环境分析脚本 - PowerShell
# 用于检测虚拟环境的完整性和大小分析

Write-Host "="*70 -ForegroundColor Cyan
Write-Host "🔬 天道系统 - 虚拟环境分析工具" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan

$ProjectRoot = Get-Location
Write-Host "项目路径: $ProjectRoot" -ForegroundColor White
Write-Host "开始时间: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor White
Write-Host ""

$CommonVenvDirs = @(".venv", "venv", "env")
$FoundVenv = $null

Write-Host "🔍 正在搜索虚拟环境..." -ForegroundColor Yellow
foreach ($DirName in $CommonVenvDirs) {
    $VenvPath = Join-Path $ProjectRoot $DirName
    if (Test-Path $VenvPath -PathType Container) {
        $HasPyvenvCfg = Test-Path (Join-Path $VenvPath "pyvenv.cfg")
        $HasBin = (Test-Path (Join-Path $VenvPath "bin")) -or (Test-Path (Join-Path $VenvPath "Scripts"))
        $HasSitePackages = (Test-Path (Join-Path $VenvPath "Lib\site-packages")) -or (Test-Path (Join-Path $VenvPath "lib\site-packages"))
        if ($HasPyvenvCfg -or $HasBin -or $HasSitePackages) {
            Write-Host "  ✅ 找到虚拟环境: $DirName" -ForegroundColor Green
            $FoundVenv = $VenvPath
            break
        }
    }
}

if (-not $FoundVenv) {
    Write-Host ""
    Write-Host "❌ 未找到任何虚拟环境" -ForegroundColor Red
    exit
}

Write-Host ""
Write-Host "="*70 -ForegroundColor Cyan
Write-Host "🧪 虚拟环境分析: $(Split-Path $FoundVenv -Leaf)" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan
Write-Host ""

# 计算大小和文件数
Write-Host "📊 正在计算目录大小..." -ForegroundColor Yellow
$Stats = Get-ChildItem -Path $FoundVenv -Recurse -ErrorAction SilentlyContinue | 
    Measure-Object -Property Length -Sum
$TotalSize = $Stats.Sum
$FileCount = $Stats.Count

# 计算目录数
$DirCount = (Get-ChildItem -Path $FoundVenv -Recurse -Directory -ErrorAction SilentlyContinue).Count

$Units = @("B", "KB", "MB", "GB", "TB")
$UnitIndex = 0
$SizeBytes = $TotalSize
while ($SizeBytes -ge 1024 -and $UnitIndex -lt $Units.Count - 1) {
    $SizeBytes = $SizeBytes / 1024
    $UnitIndex++
}
$FormattedSize = "{0:N2} {1}" -f $SizeBytes, $Units[$UnitIndex]

Write-Host ""
Write-Host "📊 基本信息:" -ForegroundColor Yellow
Write-Host "  位置: $FoundVenv" -ForegroundColor White
Write-Host "  总大小: $FormattedSize" -ForegroundColor White
Write-Host "  文件数量: $FileCount" -ForegroundColor White
Write-Host "  目录数量: $DirCount" -ForegroundColor White

# 检查关键文件
Write-Host ""
Write-Host "🔍 检查关键文件..." -ForegroundColor Yellow
$CriticalFiles = @()
$MissingFiles = @()

$CheckFiles = @(
    "pyvenv.cfg",
    @("Scripts\pip.exe", "bin\pip"),
    @("Scripts\python.exe", "bin\python"),
    @("Lib\site-packages", "lib\site-packages"),
    @("Scripts\Activate.ps1", "bin/activate"),
    @("Scripts\activate.bat", "bin/activate_this.py")
)

foreach ($Item in $CheckFiles) {
    if ($Item -is [string]) {
        $Path = Join-Path $FoundVenv $Item
        if (Test-Path $Path) {
            $FileSize = (Get-Item $Path).Length
            $SizeStr = "{0:N2} KB" -f ($FileSize / 1KB)
            $CriticalFiles += @{ Name = $Item; Status = "OK"; Size = $SizeStr; FullPath = $Path }
            Write-Host "  ✅ $Item ($SizeStr)" -ForegroundColor Green
        } else {
            $MissingFiles += $Item
            Write-Host "  ❌ $Item" -ForegroundColor Red
        }
    } else {
        $Found = $false
        foreach ($AltPath in $Item) {
            $Path = Join-Path $FoundVenv $AltPath
            if (Test-Path $Path) {
                $ItemName = $AltPath
                if (Test-Path $Path -PathType Leaf) {
                    $FileSize = (Get-Item $Path).Length
                    $SizeStr = "{0:N2} KB" -f ($FileSize / 1KB)
                } else {
                    $SizeStr = "DIR"
                }
                $CriticalFiles += @{ Name = $AltPath; Status = "OK"; Size = $SizeStr; FullPath = $Path }
                Write-Host "  ✅ $AltPath ($SizeStr)" -ForegroundColor Green
                $Found = $true
                break
            }
        }
        if (-not $Found) {
            $MissingFiles += $Item
            Write-Host "  ❌ $($Item[0]) (或 $($Item[1]))" -ForegroundColor Red
        }
    }
}

# 分析大文件
Write-Host ""
Write-Host "📊 最大的文件 (Top 10):" -ForegroundColor Yellow
$LargeFiles = Get-ChildItem -Path $FoundVenv -Recurse -File -ErrorAction SilentlyContinue |
    Sort-Object Length -Descending |
    Select-Object -First 10

foreach ($File in $LargeFiles) {
    $FileSizeKB = $File.Length / 1KB
    $FileSizeMB = $FileSizeKB / 1KB
    if ($FileSizeMB -ge 1) {
        $SizeStr = "{0:N2} MB" -f $FileSizeMB
    } else {
        $SizeStr = "{0:N2} KB" -f $FileSizeKB
    }
    $RelPath = $File.FullName.Substring($FoundVenv.Length + 1)
    Write-Host "  📁 $RelPath ($SizeStr)" -ForegroundColor White
}

# 完整性评分
$IntegrityScore = 100
if ($MissingFiles.Count -gt 0) {
    $IntegrityScore -= ($MissingFiles.Count * 10)
}
if ($FileCount -eq 0) {
    $IntegrityScore = 0
} elseif ($FileCount -lt 100) {
    $IntegrityScore -= 20
}
if ($TotalSize -lt 10MB) {
    $IntegrityScore -= 30
}
$IntegrityScore = [Math]::Max(0, [Math]::Min(100, $IntegrityScore))

Write-Host ""
Write-Host "✅ 完整性评分: $IntegrityScore/100" -ForegroundColor Green

# 生成报告
Write-Host ""
Write-Host "="*70 -ForegroundColor Cyan
Write-Host "📋 分析总结报告" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan
Write-Host ""
Write-Host "📁 $(Split-Path $FoundVenv -Leaf):" -ForegroundColor Yellow
Write-Host "  总大小: $FormattedSize" -ForegroundColor White
Write-Host "  文件数: $FileCount" -ForegroundColor White
Write-Host "  完整性: $IntegrityScore/100" -ForegroundColor White
if ($MissingFiles.Count -gt 0) {
    Write-Host "  ⚠️ 缺失文件: $($MissingFiles.Count)" -ForegroundColor Yellow
}

# 保存报告
Write-Host ""
Write-Host "📄 正在保存详细报告..." -ForegroundColor Yellow
$Report = @{
    timestamp = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    project_root = $ProjectRoot
    results = @{
        $FoundVenv = @{
            path = $FoundVenv
            name = Split-Path $FoundVenv -Leaf
            total_size = $TotalSize
            formatted_size = $FormattedSize
            file_count = $FileCount
            dir_count = $DirCount
            integrity_score = $IntegrityScore
            critical_files = $CriticalFiles
            missing_files = $MissingFiles
            large_files = @($LargeFiles | Select-Object FullName, Length, Name)
        }
    }
}

$ReportJson = $Report | ConvertTo-Json -Depth 10
$ReportDir = Join-Path $ProjectRoot "logs"
if (-not (Test-Path $ReportDir)) {
    New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null
}
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$ReportPath = Join-Path $ReportDir ("venv_analysis_$Timestamp.json")
$ReportJson | Out-File -FilePath $ReportPath -Encoding UTF8
Write-Host "  报告已保存: $ReportPath" -ForegroundColor Green

Write-Host ""
Write-Host "="*70 -ForegroundColor Cyan
Write-Host "✅ 分析完成!" -ForegroundColor Green
Write-Host "="*70 -ForegroundColor Cyan
