@echo off
cd /d "%~dp0"
if not exist ".venv" (
  python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Could not install the requirements. Check the Python version ^(3.11 or newer^).
  pause
  exit /b 1
)
python -m pip install -e .
python -m streamlit run app/app.py
pause
