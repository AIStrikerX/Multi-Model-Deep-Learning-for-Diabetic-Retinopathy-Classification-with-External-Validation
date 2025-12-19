@echo off
REM Run DR Classification Streamlit App (Windows)

echo Starting DR Classification App...
echo.
call venv\Scripts\activate.bat
streamlit run app_dr_classification.py
