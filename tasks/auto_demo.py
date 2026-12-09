"""Whole demo after ONE typed START: find the seat, then pick the cover and place it.

  0. overview camera finds the engine and the cover                  calibration/scene_locate.py --capture
  1. camera above the engine (overview, or --engine-xy)              tasks.look_at_cover --target engine
  2. capture + match the seat; a bad match (> --max-match-mm) is undone  capture_view, fixture_match --save
     (place_planner reads the new seat from the file at once: no publish_calib restart)
  3. camera above the cover (overview, or --cover-xy)                tasks.look_at_cover
  4. pick, carry, place, release, retreat                            tasks.pick_and_place

Running first: cameras, model, publish_calib, place_planner run --check, SAM3, grasp transformer.
Cover OFF the seat, lying on the table. NOT collision checked: hold the E-stop. Ctrl-C stops after the
current step's motion is aborted.

  python -u -m tasks.auto_demo                     # print the plan only
  python -u -m tasks.auto_demo --execute           # START once, then everything
  python -u -m tasks.auto_demo --execute --skip-seat   # engine has not moved
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

CAL = 'calibration/camera_calibration.yaml'


def run(cmd, title):
    print(f'\n=== {title}\n$ {" ".join(cmd)}', flush=True)
    out = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
        out.append(line)
    p.wait()
    text = ''.join(out)
    if p.returncode != 0 or 'Traceback' in text or 'Interrupted' in text:
        raise RuntimeError(f'{title} failed (exit {p.returncode}). Stopping here; no further steps.')
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--skip-overview', action='store_true', help='use the last calibration/scene_latest.yaml')
    ap.add_argument('--skip-seat', action='store_true', help='engine has not moved: keep the current seat')
    ap.add_argument('--engine-xy', type=float, nargs=2, help='rough seat position (world mm) if it moved a lot')
    ap.add_argument('--cover-xy', type=float, nargs=2, help='rough cover position (world mm) if SAM3 cannot see it')
    ap.add_argument('--max-match-mm', type=float, default=1.5, help='reject a seat match worse than this')
    ap.add_argument('--velocity', type=float, default=.15)
    a = ap.parse_args()
    py = sys.executable
    look_engine = [py, '-u', '-m', 'tasks.look_at_cover', '--target', 'engine', '--velocity', str(a.velocity)]
    if a.engine_xy:
        look_engine += ['--xy', *map(str, a.engine_xy)]
    look_cover = [py, '-u', '-m', 'tasks.look_at_cover', '--velocity', str(a.velocity)]
    if a.cover_xy:
        look_cover += ['--xy', *map(str, a.cover_xy)]
    pnp = [py, '-u', '-m', 'tasks.pick_and_place', '--velocity', str(a.velocity)]

    steps = ([] if a.skip_overview else ['overview: find engine + cover']) + \
        ([] if a.skip_seat else ['camera above the engine', 'capture + match the seat']) + \
        ['camera above the cover', 'pick and place']
    print('Plan: ' + ' -> '.join(steps), flush=True)
    if not a.execute:
        run(look_engine if not a.skip_seat else look_cover, 'check the first move (read only)')
        print('READ ONLY (no --execute). No robot commands.', flush=True)
        return
    if not sys.stdin.isatty():
        ap.error('Physical execution requires an interactive terminal')
    print('Cover OFF the seat? Arm A, engine and cables clear? E-stop in hand?', flush=True)
    if input('Type START to run everything; anything else aborts: ').strip() != 'START':
        print('Aborted. No robot commands.')
        return
    t0 = time.time()
    try:
        if not a.skip_overview:
            run([py, 'calibration/scene_locate.py', '--capture'], 'overview: find the engine and the cover')
        if not a.skip_seat:
            run(look_engine + ['--execute', '--yes'], 'camera above the engine')
            text = run([py, 'calibration/capture_view.py', '--name', 'engine'], 'capture the seat')
            folder = re.search(r'saved (\S+)', text).group(1)
            backup = CAL + '.before_auto'
            shutil.copy(CAL, backup)
            text = run([py, 'calibration/fixture_match.py', folder, '--step', '4', '--save'],
                       'match the seat (1-3 min)')
            score = float(re.search(r'mean edge distance ([\d.]+) mm', text).group(1))
            if score > a.max_match_mm:
                shutil.copy(backup, CAL)
                raise RuntimeError(f'Seat match {score:.2f} mm > {a.max_match_mm} mm: kept the previous seat. '
                                   f'Check {os.path.join(folder, "match.jpg")}')
            print(f'Seat matched ({score:.2f} mm). place_planner uses it from now on.', flush=True)
            time.sleep(2.)  # place_planner re-reads the file every second
        run(look_cover + ['--execute', '--yes'], 'camera above the cover')
        time.sleep(3.)  # SAM3 + place_planner get a few close views of the cover
        run(pnp + ['--execute', '--yes'], 'pick and place')
        print(f'\nAuto demo complete in {time.time() - t0:.0f} s.', flush=True)
    except KeyboardInterrupt:
        print('\nInterrupted. No further steps. Inspect the robot (tasks.open_gripper releases the cover).')
    except RuntimeError as e:
        print(f'\nSTOPPED: {e}')


if __name__ == '__main__':
    main()
