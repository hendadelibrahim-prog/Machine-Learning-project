@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv
.venv\Scripts\python -m pip install -r app\requirements.txt || goto :fail
.venv\Scripts\python -m streamlit run app\main.py
:fail
pause
