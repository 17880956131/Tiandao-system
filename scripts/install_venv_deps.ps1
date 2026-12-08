$venvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
$requirements = Join-Path $PSScriptRoot "..\requirements\venv_lock.txt"

Write-Host "Using Python: $venvPython"
Write-Host "Requirements: $requirements"

if (Test-Path $venvPython) {
    & $venvPython -m pip install -r $requirements

    # 归位低完整性临时目录纠偏钩子（sitecustomize 被 .gitignore 忽略，重建 venv 会丢）
    $sitecustomizeSrc = Join-Path $PSScriptRoot "venv_sitecustomize.py"
    $sitecustomizeDst = Join-Path $PSScriptRoot "..\.venv\Lib\site-packages\sitecustomize.py"
    Copy-Item -LiteralPath $sitecustomizeSrc -Destination $sitecustomizeDst -Force
    Write-Host "sitecustomize hook installed: $sitecustomizeDst"

    Write-Host "Installation completed!" -ForegroundColor Green
} else {
    Write-Host "Python not found at: $venvPython" -ForegroundColor Red
    exit 1
}
