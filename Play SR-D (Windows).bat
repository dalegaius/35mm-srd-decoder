@echo off
cd /d "%~dp0"
python -c "import numpy, reedsolo, cv2" 2>nul || python -m pip install --user -r requirements.txt
rem Double-click: the player opens in the browser, choose the video or the folder there. A file or folder dropped here is opened directly.
python srd_player.py %*
if errorlevel 1 pause
