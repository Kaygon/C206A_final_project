"""Run any task between two trips to the fixed HOME pose (tasks.home_pose).

  python -u -m tasks.run_home -- python -u -m tasks.handover --execute --max-wrist-z 0.92

1. If the arms are not at HOME: 5 s countdown, then both arms go HOME (the same start pose every run).
2. Your task runs (all prompts work as usual).
3. When it ends for any reason (finished, error, safety stop, Ctrl-C): countdown, then both arms go HOME again
   (5 s, also after a stop). The trip home is planned and checked first; if it is not clear,
   nothing moves. EXCEPTION: after an E-stop or a sign of contact (tracking error, an arm moved that should not
   have, robot refusing control) nothing moves until you press Enter.

Ctrl-C during a countdown cancels that trip (the arms stay where they are). The E-stop always wins: if the arms
cannot move, the trip fails with a message and nothing else happens. Options go BEFORE the "--":
  --delay 5        seconds of countdown
  --no-start-home  skip step 1
  --no-end-home    skip step 3
"""
import argparse
import os
import re
import subprocess
import sys
import time

HOME_CMD = [sys.executable, '-u', '-m', 'tasks.home_pose', '--execute', '--yes']


def countdown(what, delay):
    print(f'\n>>> {what} in {delay} s. Hand on the E-stop. Ctrl-C cancels.', flush=True)
    try:
        for s in range(delay, 0, -1):
            print(f'    {s} ...', flush=True)
            time.sleep(1.)
    except KeyboardInterrupt:
        print('    cancelled: the arms stay where they are.', flush=True)
        return False
    return True


STOP_WORDS = re.compile(r'STOPPED|Traceback|Interrupted|stopped \(exit|E-stop|Conflict|emergency', re.I)
# a possible collision or E-stop: never move on our own after these
DANGER_WORDS = re.compile(r'Tracking error|Frozen configuration changed|Conflict|E-stop|emergency|'
                          r'moved unexpectedly|STOP NOT CONFIRMED|Unexpected jaw travel', re.I)


def ask_home():
    print('\n>>> Possible E-stop or contact. Nothing moves on its own now. Check the robot and the cell.', flush=True)
    print('    Press Enter to send both arms home (planned and checked first); type anything else to leave them.',
          flush=True)
    try:
        return input().strip() in ('', 'HOME')
    except (KeyboardInterrupt, EOFError):
        return False


def go_home(delay, what):
    """'ok', 'cancel' (you pressed Ctrl-C in the countdown) or 'fail'."""
    if not countdown(what, delay):
        return 'cancel'
    try:
        rc = subprocess.call(HOME_CMD)
    except KeyboardInterrupt:
        print('Home trip interrupted. Inspect robot.', flush=True)
        return 'fail'
    if rc != 0:
        print(f'Home trip failed (exit {rc}). The arms may not be home: look at them before the next run.', flush=True)
        return 'fail'
    return 'ok'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--delay', type=int, default=5)
    p.add_argument('--no-start-home', action='store_true')
    p.add_argument('--no-end-home', action='store_true')
    p.add_argument('cmd', nargs=argparse.REMAINDER, help='-- command to run')
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == '--' else a.cmd
    if not cmd:
        p.error('Give the command after "--", e.g. -- python -u -m tasks.handover --execute')
    if not sys.stdin.isatty():
        p.error('Requires an interactive terminal')

    if not a.no_start_home:
        # home_pose only moves an arm that is away from HOME (it prints "already at HOME" otherwise)
        if go_home(a.delay, 'Both arms go to the HOME pose (start)') == 'fail':
            print('Not starting the task: the arms could not be brought to HOME.', flush=True)
            return 1

    print('\n$ ' + ' '.join(cmd) + '\n', flush=True)
    # same terminal: stdin and Ctrl-C reach the task; its output is echoed live and watched for stop messages
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail, interrupted = b'', False
    while True:
        try:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                rc = proc.wait()
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            tail = (tail + chunk)[-20000:]
            continue
        except KeyboardInterrupt:  # the child got the same SIGINT; give it time to stop the arm cleanly
            interrupted = True
            try:
                rc = proc.wait(timeout=20)
                break
            except KeyboardInterrupt:
                proc.terminate()
            except subprocess.TimeoutExpired:
                proc.terminate()
    text = tail.decode(errors='replace')
    # reminders printed before every move ('Hold the E-stop', 'Hand on the E-stop') are not stops (12/18: every
    # finished table pick was treated as a possible E-stop and waited for Enter)
    text = re.sub(r'(Hold|Hand on) the E-stop', '', text, flags=re.I)
    stopped = interrupted or rc != 0 or bool(STOP_WORDS.search(text))
    danger = bool(DANGER_WORDS.search(text))
    print(f'\nTask ended (exit {rc}){" with a STOP" if stopped else ""}.', flush=True)

    if not a.no_end_home:
        if not danger:
            go_home(a.delay, 'Both arms go back to the HOME pose')
        elif ask_home():
            subprocess.call(HOME_CMD[:-1])  # without --yes: it shows the plan and asks HOME once more
    return rc


if __name__ == '__main__':
    sys.exit(main())
