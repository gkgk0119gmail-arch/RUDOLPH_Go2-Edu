"""error of a calibration file against synth.py's truth.   python gs/tests/compare.py <calib.json> <truth.json>"""
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

c, t = (json.load(open(p)) for p in sys.argv[1:3])
A, B = np.array(c["T_BC"]), np.array(t["T_BC"])
d = Rotation.from_matrix(B[:3, :3].T @ A[:3, :3]).as_rotvec(degrees=True)
print("error: rotation %.2f deg (camera x/y/z %.2f %.2f %.2f), dt %.1f ms, position %s mm" % (
    np.linalg.norm(d), *d, (c["dt"] - t["dt"]) * 1e3, np.round((A[:3, 3] - B[:3, 3]) * 1e3, 1)))
