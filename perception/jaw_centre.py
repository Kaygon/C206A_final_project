"""Where arm B's wrist camera sees the middle of the jaw (m along the jaw, TCP x).

The jaw closes symmetrically, so a gripped plate sits in its middle. How far beside the middle the camera sees it then is
calibration (camera on the wrist, TCP: the pivot test had the fingertips 1.7 mm off, and on the table one finger always
touched first) - and the open fingers have only 4.7 mm of room on each side of the plate. tasks.handover measures it after
every grab while you let go, keeps it in handover_runs/jaw_centre.yaml and takes the next plate shifted by it;
perception.plate_tracker shifts its mask of the fingers by it. To start over: delete that file."""
import os
import time
from pathlib import Path

import numpy as np
import yaml

PATH = Path(__file__).resolve().parents[1] / 'handover_runs' / 'jaw_centre.yaml'
LAST, LIMIT_MM = 5, 10.


def _values():
    try:
        with open(PATH) as f:
            return [float(x) for x in (yaml.safe_load(f) or {}).get('x_mm') or []]
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return []


def read():
    """(offset m, measurements it comes from): median of the last 5. (0, 0) = never measured."""
    x = _values()[-LAST:]
    return (float(np.clip(np.median(x), -LIMIT_MM, LIMIT_MM)) / 1000, len(x)) if x else (0., 0)


def add(x_mm=None, forget=False):
    """Keep one more measurement (None: only note that measuring was tried). forget: the earlier ones were wrong."""
    x = ([] if forget else _values()) + ([] if x_mm is None else [round(float(x_mm), 2)])
    os.makedirs(PATH.parent, exist_ok=True)
    with open(PATH, 'w') as f:
        yaml.safe_dump({'x_mm': x[-10:], 'time': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
    return read()


def beside(T):
    """T: the plate in the tool0 frame, as the camera sees it. How far (m, along the jaw) its middle line runs beside the TCP."""
    (ax, ay), (x, y) = T[:2, 0], T[:2, 3]
    return float(x - y * ax / ay)
