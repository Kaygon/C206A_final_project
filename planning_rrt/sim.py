"""Simulation mode: plan against a frozen copy of the inputs.

  python3 -m planning_rrt.sim snapshot NAME [--state /tmp/state.json]

copies the cell state, the calibration and the obstacle list into
~/rrt_data/sim/NAME/. plan_cli, check_trajectory and preview then take
--sim ~/rrt_data/sim/NAME and read these copies only: no topic and no
live file. Copies and reads files; never talks to ROS or to an arm.
"""
import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = Path.home() / 'rrt_data' / 'sim'
SOURCES = {
    'state.json': Path('/tmp/state.json'),
    'camera_calibration.yaml': REPO / 'calibration' / 'camera_calibration.yaml',
    'obstacles.yaml': Path(__file__).resolve().parent / 'obstacles.yaml',
}
ENGINE = 'place_fixture'


def files(folder):
    """In: snapshot folder. Out: dict file name -> path of its three
    files. Stops if one is missing."""
    folder = Path(folder).expanduser()
    out = {name: folder / name for name in SOURCES}
    missing = [str(p) for p in out.values() if not p.is_file()]
    if missing:
        raise SystemExit(f'not a snapshot folder, missing: {missing}')
    return out


def tag(folder, engine_pose):
    """In: snapshot folder, (x, y, yaw_deg) or None. Out: the SIM mark
    stored in a plan: snapshot name and engine pose."""
    pose = None if engine_pose is None else [float(v) for v in engine_pose]
    return dict(name=Path(folder).expanduser().resolve().name,
                engine_pose=pose)


def move_engine(frames, engine_pose):
    """In: dict frame -> 4x4 world-from-frame, (x, y, yaw_deg) or None.
    Puts place_fixture at world x, y with its +x axis yaw_deg from world
    +x, flat (z up). The height is kept. Out: a new dict."""
    if engine_pose is None:
        return frames
    if ENGINE not in frames:
        raise SystemExit(f'the snapshot calibration has no {ENGINE}')
    x, y, yaw = (float(v) for v in engine_pose)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, frames[ENGINE][2, 3]]
    out = dict(frames)
    out[ENGINE] = T
    return out


def snapshot(name, state=None, root=ROOT):
    """In: snapshot name, optional state file, root folder. Copies the
    three input files into root/name (never overwrites). Out: folder."""
    sources = dict(SOURCES)
    if state:
        sources['state.json'] = Path(state)
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise SystemExit(f'missing input: {missing}')
    folder = Path(root).expanduser() / name
    if folder.exists():
        raise SystemExit(f'{folder} exists; choose a new name')
    folder.mkdir(parents=True)
    for target, source in sources.items():
        shutil.copyfile(source, folder / target)
        digest = hashlib.sha256((folder / target).read_bytes()).hexdigest()
        print(f'{source} -> {folder / target}  sha256 {digest[:12]}')
    return folder


def main():
    """Command line: snapshot NAME [--state FILE]."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snapshot')
    s.add_argument('name')
    s.add_argument('--state', help='default /tmp/state.json')
    a = p.parse_args()
    folder = snapshot(a.name, a.state)
    print(f'snapshot saved. Use: --sim {folder}')


if __name__ == '__main__':
    main()
