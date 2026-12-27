Write-Host "========================================================" -ForegroundColor Green
Write-Host "  📊 AI Powered Data Analysis Dashboard Toolkit (PowerShell) 📊" -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Green
Write-Host ""

# Check Python
if (!(Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python is not installed or not in your system PATH."
    Pause
    Exit
}

# Setup venv
if (!(Test-Path "venv")) {
    Write-Host "[1/2] Creating virtual environment (venv)..." -ForegroundColor Cyan
    python -m venv venv
    
    Write-Host "[2/2] Installing dependencies..." -ForegroundColor Cyan
    & venv/Scripts/pip install --upgrade pip
    & venv/Scripts/pip install -r requirements.txt
}

Write-Host ""
Write-Host "========================================================" -ForegroundColor Yellow
Write-Host "  Please select an option:"
Write-Host "  1. Start the Interactive Dashboard (Streamlit)"
Write-Host "  2. Run Pipeline Diagnostic Test (test_system.py)"
Write-Host "========================================================" -ForegroundColor Yellow
Write-Host ""
$choice = Read-Host "Enter your choice (1 or 2)"

if ($choice -eq "1") {
    Write-Host "Launching Streamlit Application..." -ForegroundColor Green
    & venv/Scripts/streamlit run app.py
} elseif ($choice -eq "2") {
    Write-Host "Running Diagnostic Tests..." -ForegroundColor Green
    & venv/Scripts/python test_system.py
} else {
    Write-Host "Invalid choice. Exiting..." -ForegroundColor Red
}
