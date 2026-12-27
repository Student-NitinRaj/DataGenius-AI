Write-Host "Starting DataGenius AI on http://localhost:8000 ..." -ForegroundColor Cyan
Set-Location $PSScriptRoot
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
