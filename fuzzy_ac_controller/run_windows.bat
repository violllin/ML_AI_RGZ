@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Не удалось установить зависимости. Проверьте подключение к Интернету и Python.
  pause
  exit /b 1
)
python app.py
if errorlevel 1 pause
