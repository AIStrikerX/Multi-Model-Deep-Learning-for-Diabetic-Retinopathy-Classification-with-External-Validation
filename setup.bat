@echo off
REM ============================================================================
REM DR Classification System - Windows Setup Script
REM Installs all dependencies and prepares the environment
REM ============================================================================

echo.
echo ============================================================================
echo    DR Classification System - Demo Setup
echo ============================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH!
    echo.
    echo Please install Python 3.8+ from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation!
    pause
    exit /b 1
)

echo [1/5] Python detected...
python --version

REM Create virtual environment
echo.
echo [2/5] Creating virtual environment...
if exist venv (
    echo Virtual environment already exists. Skipping...
) else (
    python -m venv venv
    echo Virtual environment created successfully!
)

REM Activate virtual environment
echo.
echo [3/5] Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo [4/5] Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo.
echo [5/5] Installing dependencies...
echo This may take 5-10 minutes on first run...
echo.

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
pip install pillow opencv-python plotly tqdm jupyter ipykernel

echo.
echo ============================================================================
echo    Setup Complete!
echo ============================================================================
echo.
echo Next steps:
echo   1. Run Streamlit App:  run_app.bat
echo   2. Open Jupyter:       jupyter notebook
echo.
echo For detailed instructions, see Documentation\START_HERE.md
echo.
pause
