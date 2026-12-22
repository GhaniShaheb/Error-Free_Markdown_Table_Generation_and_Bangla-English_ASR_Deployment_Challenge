@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist final_hybrid_checkpoint\english_model\model.safetensors (
 echo Run python prepare.py first.
 pause
 exit /b 1
)
start "Bilingual ASR API" "%~dp0..\.venv\Scripts\python.exe" -m uvicorn api:app --host 127.0.0.1 --port 8000
"%~dp0..\.venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
pause
