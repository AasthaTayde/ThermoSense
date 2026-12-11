@echo off
cd /d %~dp0
call venv\Scripts\activate
start "Fog node" cmd /k python fog_node.py
timeout /t 3 >nul
start "Dashboard" cmd /k streamlit run dashboard.py