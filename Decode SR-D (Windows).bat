@echo off
cd /d "%~dp0"
python -c "import numpy, reedsolo, cv2, rawpy" 2>nul || python -m pip install --user -r requirements.txt
rem Optional: Numba makes the reading of the blocks faster. Nothing breaks if it cannot be installed.
python -c "import numba" 2>nul || python -m pip install --user numba 2>nul
start "" pythonw srd_gui.py
