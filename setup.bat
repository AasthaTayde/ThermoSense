@echo off
cd /d %~dp0
python -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt
netsh advfirewall firewall add rule name="FogNode HTTP" dir=in action=allow protocol=TCP localport=5000
netsh advfirewall firewall add rule name="FogNode Dashboard" dir=in action=allow protocol=TCP localport=8501
netsh advfirewall firewall add rule name="FogNode Discovery" dir=in action=allow protocol=UDP localport=4210
echo Setup complete.
pause