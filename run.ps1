Set-Location -Path $PSScriptRoot
Write-Host "Starting Hand Tracking..." -ForegroundColor Cyan
& "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" hand_tracking.py
