@echo off
echo ========================================================
echo   📊 AI Powered Data Analysis Dashboard Toolkit 📊
echo ========================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in system PATH.
    echo Please install Python 3.8+ and try again.
    pause
    exit /b
)

:: Setup virtual environment if it doesn't exist
if not exist "venv" (
    echo [1/2] Creating virtual environment (venv)...
    python -m venv venv
    
    echo [2/2] Activating virtual environment and Installing dependencies...
    call venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate
)

echo.
echo ========================================================
echo   Please select an option:
echo   1. Start the Interactive Dashboard (Streamlit)
echo   2. Run Pipeline Diagnostic Test (test_system.py)
echo ========================================================
echo.
set /p choice="Enter your choice (1 or 2): "

if "%choice%"=="1" (
    echo Launching Streamlit Application...
    streamlit run app.py
) else if "%choice%"=="2" (
    echo Running Diagnostic Tests...
    python test_system.py
) else (
    echo Invalid choice. Exiting...
)

pause
