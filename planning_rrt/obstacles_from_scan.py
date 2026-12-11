"""Find the foam block in a camera snapshot and write its obstacle box.

  python3 -m planning_rrt.obstacles_from_scan --capture --views DIR
  python3 -m planning_rrt.obstacles_from_scan --views DIR

--capture first takes the snapshot with the team's command
(perception.scout_map capture: listens only, nothing moves). The points
are read with the team's Handover.load_views (robot removed, 12-70 cm
above the table) and clustered with the team's voxelize / dbscan_labels,
same numbers as tasks.handover.find_person. Exactly one cluster must
have the foam footprint; otherwise nothing is written.
"""
import argparse
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from perception.scout_map import voxelize
from tasks.cluster_objects import dbscan_labels
from tasks.handover import Handover

HERE = Path(__file__).resolve().parent
OUT = HERE / 'obstacles_foam_real.yaml'
URDF = HERE.parent / 'urdf' / 'cell_robotiq.urdf'
CAMERAS = ['overview_camera', 'arm_a_wrist_camera', 'arm_b_wrist_camera']
# tasks.handover --ignore-xy defaults (m), radius 0.10, and the engine.
IGNORE = [(.040, .075, .10), (.992, 1.680, .10), (1.516, 1.100, .10),
          (.290, .680, .10), (.895, 1.162, .20)]
FOAM = (.065, .251, .325)   # thickness, width, height (m)
PAD, MAT, TOLERANCE = .040, .079, .040


def clusters(folder):
    """In: snapshot folder. Out: list of Nx3 world point sets, one per
    cluster above the table (team code and team numbers)."""
    a = SimpleNamespace(urdf=str(URDF), table_z=.082, search_min_h=.12,
                        search_max_h=.70, robot_tol=.04)
    P, _ = Handover.load_views(SimpleNamespace(a=a), [folder])
    if len(P) < 20:
        return []
    V, counts = voxelize(P, .01)
    V = V[counts >= 2]
    labels = dbscan_labels(V, .025, 4)
    sets = [V[labels == k] for k in range(int(labels.max()) + 1)]
    return [C for C in sets if len(C) >= 40]


def footprint(C):
    """In: Nx3 points. Out: (centre xy, yaw of the short side in deg,
    short side, long side) of the rectangle around their xy."""
    xy = C[:, :2]
    mean = xy.mean(0)
    _, vec = np.linalg.eigh(np.cov((xy - mean).T))
    short, long_ = vec[:, 0], vec[:, 1]
    s, l = (xy - mean) @ short, (xy - mean) @ long_
    centre = mean + short * (s.max() + s.min()) / 2 \
        + long_ * (l.max() + l.min()) / 2
    yaw = float(np.degrees(np.arctan2(short[1], short[0])))
    return centre, yaw, float(np.ptp(s)), float(np.ptp(l))


def ignored(centre):
    """In: xy. Out: True if it is at a known fixed thing or the engine."""
    return any(np.hypot(centre[0] - x, centre[1] - y) < r
               for x, y, r in IGNORE)


def write(path, centre, yaw):
    """In: output path, centre xy, yaw (deg). Writes the obstacle file."""
    size = [FOAM[0] + 2 * PAD, FOAM[1] + 2 * PAD, FOAM[2] + PAD]
    Path(path).write_text(
        '# Written by planning_rrt.obstacles_from_scan. Foam block from\n'
        '# the camera snapshot: x, y, yaw from the points; size = block\n'
        '# + 40 mm on each side and on top; bottom on the mat (0.079).\n'
        'obstacles:\n  - name: foam_real\n    type: box\n'
        '    frame: world\n'
        f'    xyz: [{centre[0]:.3f}, {centre[1]:.3f}, '
        f'{MAT + size[2] / 2:.4f}]\n'
        f'    rpy_deg: [0, 0, {yaw:.1f}]\n'
        f'    size: [{size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f}]\n')


def main():
    """Command line entry: snapshot (optional), find the foam, write."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--views', required=True, help='snapshot folder')
    p.add_argument('--capture', action='store_true',
                   help='take the snapshot first (no motion)')
    p.add_argument('--out', default=str(OUT))
    a = p.parse_args()
    if a.capture:
        subprocess.run([sys.executable, '-m', 'perception.scout_map',
                        'capture', '--with-joint-state', '--cameras',
                        *CAMERAS, '--out', a.views], check=True)
    matches = []
    for C in clusters(a.views):
        centre, yaw, short, long_ = footprint(C)
        skip = ignored(centre)
        fits = abs(short - FOAM[0]) <= TOLERANCE \
            and abs(long_ - FOAM[1]) <= TOLERANCE
        print(f'cluster at x {centre[0]:.3f} y {centre[1]:.3f}: footprint '
              f'{short * 1000:.0f} x {long_ * 1000:.0f} mm, yaw {yaw:.1f} '
              f'deg, {len(C)} points'
              + (' [ignored place]' if skip else '')
              + (' [foam footprint]' if fits and not skip else ''))
        if fits and not skip:
            matches.append((centre, yaw))
    if len(matches) != 1:
        raise SystemExit(f'REFUSED: {len(matches)} clusters match the foam '
                         'footprint (need exactly 1). Nothing written.')
    write(a.out, *matches[0])
    print(f'wrote {a.out}: foam centre x {matches[0][0][0]:.3f} '
          f'y {matches[0][0][1]:.3f}, yaw {matches[0][1]:.1f} deg')


if __name__ == '__main__':
    main()
