"""Seat picture + match as one background job (tasks.handover --mode parallel): arm A's wrist camera is already
above the engine. Captures (camera must stay still ~1 s), then fixture_match --save at low CPU priority, so the
robot's 5 ms streaming loop in the other program keeps its timing. A match worse than --max-match-mm puts the
previous seat back. Writes the outcome to --out (yaml: ok, score_mm, folder, message).

  python3 -m tasks.seat_job --camera arm_a_wrist_camera --out handover_runs/X/seat_job.yaml
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

import yaml

CAL = 'calibration/camera_calibration.yaml'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camera', default='arm_a_wrist_camera')
    p.add_argument('--out', required=True)
    p.add_argument('--max-match-mm', type=float, default=1.5)
    a = p.parse_args()
    res = {'ok': False}
    try:
        cap = subprocess.run([sys.executable, 'calibration/capture_view.py', '--camera', a.camera, '--name', 'engine'],
                             capture_output=True, text=True, timeout=60)
        folder = re.search(r'saved (\S+)', cap.stdout or '')
        if cap.returncode or folder is None:
            raise RuntimeError('capture failed: ' + (cap.stdout + cap.stderr)[-300:])
        res['folder'] = folder.group(1)
        res['captured'] = True
        with open(a.out, 'w') as f:  # the camera may move from here on
            yaml.safe_dump(res, f)
        shutil.copy(CAL, CAL + '.before_handover')
        model = os.environ.get('C106A_SEAT_ALIGNMENT')
        extra = ['--cross-arm', model] if model and a.camera == 'arm_a_wrist_camera' else []
        m = subprocess.run(['nice', '-n', '19', sys.executable, 'calibration/fixture_match.py', res['folder'],
                            '--step', '4', '--save', *extra], capture_output=True, text=True, timeout=600)
        s = re.search(r'mean edge distance ([\d.]+) mm', m.stdout or '')
        if m.returncode or s is None:
            shutil.copy(CAL + '.before_handover', CAL)
            raise RuntimeError('match failed: ' + (m.stdout + m.stderr)[-300:])
        res['score_mm'] = float(s.group(1))
        if res['score_mm'] > a.max_match_mm:
            shutil.copy(CAL + '.before_handover', CAL)
            raise RuntimeError(f"match {res['score_mm']:.2f} mm > {a.max_match_mm}: kept the previous seat "
                               f"(see {os.path.join(res['folder'], 'match.jpg')})")
        alignment = next((line for line in m.stdout.splitlines() if line.startswith('Cross-arm A->B:')), '')
        if extra and not alignment:
            shutil.copy(CAL + '.before_handover', CAL)
            raise RuntimeError('Arm A alignment requested but missing')
        res.update(ok=True, message=f"seat matched ({res['score_mm']:.2f} mm)" + (" " + alignment if alignment else ""))
    except Exception as e:  # noqa: BLE001 - reported to the parent through the file
        res['message'] = str(e)
    with open(a.out, 'w') as f:
        yaml.safe_dump(res, f)
    print(res.get('message'))


if __name__ == '__main__':
    main()
