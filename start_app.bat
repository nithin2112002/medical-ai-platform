@echo off
set PROJECT_DIR=C:\Users\banda\Downloads\medical-ai-platform\medical-ai-platform

echo Starting backend API...
start "Medical AI - Backend" cmd /k "cd /d %PROJECT_DIR% && call venv2\Scripts\activate.bat && uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload"

echo Waiting for backend to warm up...
timeout /t 8 /nobreak > nul

echo Starting frontend...
start "Medical AI - Frontend" cmd /k "cd /d %PROJECT_DIR% && call venv2\Scripts\activate.bat && streamlit run frontend/streamlit_app.py"

echo.
echo Both services are starting in separate windows.
echo Backend docs:  http://localhost:8000/docs
echo Frontend app:  http://localhost:8501
echo.
echo You can close THIS window - the other two must stay open while you use the app.
pause