@echo off
cd /d "%~dp0"
if not exist outputs mkdir outputs
echo Starting DL_Course_Project training pipeline...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$wd = (Get-Location).Path; $p = Start-Process -FilePath 'D:\Miniforge3\envs\jupyter\python.exe' -ArgumentList 'tools\run_pipeline.py' -WorkingDirectory $wd -WindowStyle Minimized -PassThru; $p.Id | Out-File -FilePath (Join-Path $wd 'outputs\pipeline.pid') -Encoding ascii; Write-Host ('Started background pipeline PID=' + $p.Id)"
echo Done. You can run check_progress.bat anytime to check status.
pause
