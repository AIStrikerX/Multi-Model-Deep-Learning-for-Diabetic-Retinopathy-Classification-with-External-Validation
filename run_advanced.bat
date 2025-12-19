@echo off
REM Run Advanced DR Classification App (Windows)

echo Starting Advanced DR Classification App...
echo.
call venv\Scripts\activate.bat
streamlit run app_dr_advanced.py
