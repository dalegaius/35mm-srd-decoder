#!/bin/bash
cd "$(dirname "$0")"
python3 -c "import numpy, reedsolo, cv2" 2>/dev/null || python3 -m pip install --user -r requirements.txt
# Optional: Numba makes the reading of the blocks faster. Nothing breaks if it cannot be installed.
python3 -c "import numba" 2>/dev/null || python3 -m pip install --user numba 2>/dev/null
python3 srd_player.py "$@"
