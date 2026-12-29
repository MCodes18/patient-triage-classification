@echo off
cd /d "%~dp0"
py -3.14 -m streamlit run app.py --server.address 127.0.0.1 --browser.serverAddress localhost --browser.gatherUsageStats false
if errorlevel 1 pause
