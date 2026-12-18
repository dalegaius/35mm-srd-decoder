@echo off
cd /d "%~dp0"
python -c "import numpy, reedsolo, cv2" 2>nul || python -m pip install --user -r requirements.txt
rem Optional: Numba makes the reading of the blocks faster. Nothing breaks if it cannot be installed.
python -c "import numba" 2>nul || python -m pip install --user numba 2>nul
rem Double-click: the player opens in the browser, choose the video or the folder there. A file or folder dropped here is opened directly.
python srd_player.py %*
if errorlevel 1 pause
