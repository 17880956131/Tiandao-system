@echo off
rem memory-hub?DSH ?????????????????ASCII only, CRLF.
setlocal
cd /d "%USERPROFILE%\.dsh\brain"
powershell -NoProfile -Command "if (Test-Path 'http://127.0.0.1:8796/health') { try { $r = Invoke-WebRequest 'http://127.0.0.1:8796/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { Write-Host '[memory-hub] already running'; exit 0 } } catch {} }"
start "" /min node hub.mjs
exit /b 0