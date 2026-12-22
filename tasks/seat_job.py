"""Seat picture + match as one background job (tasks.handover, tasks.table_scan): arm A's wrist camera is already
above the engine. Captures (camera must stay still ~2 s, until 'captured' is in --out), then fixture_match --save. The
caller starts it with a lower CPU priority, so the robot's 5 ms streaming loop in the other program keeps its timing.
A match worse than --max-match-mm puts the previous seat back. Writes the outcome to --out (yaml: captured, ok, score_mm,
folder, message).

  python3 -m tasks.seat_job --camera arm_a_wrist_camera --out handover_runs/X/seat_job.yaml
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import yaml

CAL = 'calibration/camera_calibration.yaml'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camera', default='arm_a_wrist_camera')
    p.add_argument('--out', required=True)
    p.add_argument('--max-match-mm', type=float, default=1.5)
    p.add_argument('--armed', action='store_true', help='wait on stdin for camera arrival and successful pair finish')
    a = p.parse_args()
    if a.armed:
        if sys.stdin.buffer.read(1) != b'C':
            return
        time.sleep(.5)  # settle after the arm A curve finishes

    res = {'ok': False}

    def report():
        with open(a.out + '.part', 'w') as f:
            yaml.safe_dump(res, f)
        os.replace(a.out + '.part', a.out)  # the other program reads this file all the time: never half written
    try:
        t0 = time.time()
        cap = subprocess.Popen([sys.executable, '-u', 'calibration/capture_view.py', '--camera', a.camera, '--name',
                                'engine'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        watchdog = threading.Timer(60, cap.kill)
        watchdog.start()
        out = ''
        for line in cap.stdout:
            out += line
            if line.startswith('frames taken'):  # the camera may move from here on; the files are written meanwhile
                res['captured'] = True
                report()
        cap.wait()
        watchdog.cancel()
        folder = re.search(r'saved (\S+)', out)
        # 'saved <folder>' is printed after rgb.png, depth.npy and meta.yaml are written. The ROS/ZED teardown
        # afterwards sometimes aborts ('terminate called without an active exception', 12/18) with a non-zero
        # exit: the capture itself is complete then, so only a missing file counts as a failure.
        if folder is None or not all(os.path.isfile(os.path.join(folder.group(1), n))
                                     for n in ('rgb.png', 'depth.npy', 'meta.yaml')):
            raise RuntimeError('capture failed: ' + out[-300:])
        res['folder'] = folder.group(1)
        res['captured'] = True
        report()
        if a.armed and sys.stdin.buffer.read(1) != b'M':
            return  # stopped dual move: don't change the calibration
        shutil.copy(CAL, CAL + '.before_handover')
        t1 = time.time()
        m = subprocess.run([sys.executable, 'calibration/fixture_match.py', res['folder'], '--step', '4', '--save'],
                           capture_output=True, text=True, timeout=600)
        s = re.search(r'mean edge distance ([\d.]+) mm', m.stdout or '')
        if m.returncode or s is None:
            shutil.copy(CAL + '.before_handover', CAL)
            raise RuntimeError('match failed: ' + (m.stdout + m.stderr)[-300:])
        res['score_mm'] = float(s.group(1))
        if res['score_mm'] > a.max_match_mm:
            shutil.copy(CAL + '.before_handover', CAL)
            raise RuntimeError(f"match {res['score_mm']:.2f} mm > {a.max_match_mm}: kept the previous seat "
                               f"(see {os.path.join(res['folder'], 'match.jpg')})")
        res.update(ok=True, message=f"seat matched ({res['score_mm']:.2f} mm; picture {t1 - t0:.0f} s, "
                                    f"match {time.time() - t1:.0f} s)")
    except Exception as e:  # noqa: BLE001 - reported to the parent through the file
        res['message'] = str(e)
    report()
    print(res.get('message'))


if __name__ == '__main__':
    main()
