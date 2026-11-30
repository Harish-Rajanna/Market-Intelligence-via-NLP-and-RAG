@echo off
rem FILE: RUN.bat - one double-click run on Windows.
rem WHAT IT DOES: creates a private Python environment, installs packages, checks your settings and APIs,
rem   ingests your reports, runs experiments and real demo queries, opens the trace dashboard, starts the chatbot.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist .env ( echo Copy your .env file into this folder first. & pause & exit /b 1 )
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set "PY="%USERPROFILE%\anaconda3\python.exe""
if not defined PY ( echo Python 3.10+ not found. & pause & exit /b 1 )
if not exist .venv %PY% -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt || ( echo Package install failed. & pause & exit /b 1 )
rem self-tests first, before the optional libraries
python -m pytest -q || ( echo Self-tests failed. & pause & exit /b 1 )
for %%P in ("langgraph>=0.2" "chromadb>=0.5" "flashrank>=0.2" "opentelemetry-sdk>=1.20") do python -m pip install -q %%P || echo %%P not installed, using the built-in fallback.
python -m equitypulse backends || echo A library failed its check. Set its EP_ setting to builtin in .env.
python -m equitypulse all
if errorlevel 1 ( pause & exit /b 1 )
start "" results\trace_dashboard.html
streamlit run app.py
pause
