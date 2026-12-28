"""The side outline against the sheet's profile portrait (sheet pixels, about 1 mm).
Usage: check_profile.py camera.json [--fit]   --fit first fits the camera to the page as it is."""
import json, sys, pathlib
import tune_profile as T
w = T.Worker(); path = pathlib.Path(sys.argv[1])
if '--fit' in sys.argv: path.write_text(json.dumps(T.fit_camera(w)))
print(json.dumps(T.regions(T.signed(w('outline', cam=json.loads(path.read_text()), rows=T.ROWS, cols=T.COLS))))); w.close()
