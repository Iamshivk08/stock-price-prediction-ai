@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Virtual environment not found. Run: py -3.12 -m venv .venv
  pause
  exit /b 1
)
call .venv\Scripts\activate
python -m streamlit run src/app.py
