"""Arm B pick-and-place in one go: ONE typed START, then pick, carry, place, release, retreat.

Needs running: cameras, model, publish_calib (C), place_planner.py run (F, auto mode, started BEFORE
the pick so it sees the cover on the table), SAM3 (D) and grasp_pose_transformer (G).

Smooth: the arm segments between gripper actions are streamed as one motion
  [pre-grasp + descent]  close  [lift + carry to place_pre + descent]  open  [retreat]
with short holds (0.3 s) instead of separate stop/start stages.
The place plan is made right after the jaw closes, from the grasp place_planner measured.
If the place is not decided, the cover is only lifted and the run stops.

Safety that stays: jaw must close inside --contact-window (cover in the jaw), tracking/feedback
checks, arm A monitored, no other command publisher. NOT collision checked. Hold the E-stop.

  python -u -m tasks.pick_and_place                 # capture + print the pick, no motion
  python -u -m tasks.pick_and_place --execute       # camera above the cover (START), then pick and place (START)
  python -u -m tasks.pick_and_place --execute --close-target 0.82 --contact-window 0.83 0.90
"""
import argparse
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseArray
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from motion_planning.frozen_preview import FrozenPreview
from motion_planning.motion_limits import MotionLimits
from motion_planning.robot_kinematics import RobotKinematics
from motion_planning.trajectory_planner import TrajectoryPlanner
from tasks.full_grasp import FullPlan
from tasks.full_place import PlaceController, gate, pose_to_T, stage_curve


def chain(*segments):
    """Join (curve, duration) segments end to start into one curve. Ends must match."""
    for (c0, d0), (c1, _) in zip(segments, segments[1:]):
        if np.max(np.abs(c0(d0) - c1(0.))) > 1e-4:
            raise ValueError('Segments do not join')
    starts = np.cumsum([0.] + [d for _, d in segments])

    def curve(t):
        i = min(int(np.searchsorted(starts, t, side='right')) - 1, len(segments) - 1)
        c, d = segments[max(i, 0)]
        return c(float(np.clip(t - starts[max(i, 0)], 0., d)))
    return curve, float(starts[-1])


SCENE = Path('calibration/scene_latest.yaml')
JAW_B = 'sb_shoulder45_bimanual_arm_b_gripper_width_joint'
# (what, topic, message type name, fix) - checked before the capture and again if it times out
NEEDED = (
    ('cameras', '/arm_b_wrist_camera/zed_node/rgb/color/rect/camera_info', 'CameraInfo',
     'cameras terminal: Ctrl-C, then pkill -9 -f component_container_isolated; '
     'sudo rm -f /tmp/.zed_gmsl_list_lock; sudo systemctl restart nvargus-daemon zed_x_daemon; sleep 15; '
     'ros2 launch ./cameras.launch.py   (then restart SAM3)'),
    ('SAM3', '/sam3/arm_b/overlay', 'Image', 'SAM3 terminal: restart sam3_live_grasp.py'),
    ('grasp transformer', '/grasp/base_waypoints', 'PoseArray', 'grasp transformer terminal: restart it'),
    ('place planner', '/place/status', 'String', 'place planner terminal: python3 calibration/place_planner.py run --check'),
)


def load_scene(max_age_min):
    """Cover (x, y) in mm from the last overview (calibration/scene_locate.py), or None if missing/old."""
    try:
        d = yaml.safe_load(SCENE.read_text()) or {}
        if time.time() - SCENE.stat().st_mtime > max_age_min * 60 or 'cover' not in d:
            return None
        return np.array(d['cover']['xy_mm'], float)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def preflight(node, wait_s=4.):
    """Which helper terminals are not running / not publishing, and the arm_b jaw value. No motion."""
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, JointState
    types = {'CameraInfo': CameraInfo, 'Image': Image, 'PoseArray': PoseArray, 'String': String}
    seen, jaw = {}, {}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subs = [node.create_subscription(JointState, '/joint_states',
                                     lambda m: jaw.update(dict(zip(m.name, m.position))), qos_profile_sensor_data)]
    for what, topic, typ, _ in NEEDED:
        qos = latched if typ == 'String' else qos_profile_sensor_data
        subs.append(node.create_subscription(types[typ], topic, lambda m, w=what: seen.update({w: True}), qos))
    end = time.monotonic() + wait_s
    while time.monotonic() < end and not ('cameras' in seen and JAW_B in jaw):
        rclpy.spin_once(node, timeout_sec=.1)
    problems = []
    for what, topic, typ, fix in NEEDED:
        if node.count_publishers(topic) == 0:
            problems.append(f'{what} is NOT running ({topic} has no publisher). Fix: {fix}')
        elif what == 'cameras' and what not in seen:
            problems.append(f'{what} running but no frames for {wait_s:.0f} s (crashed?). Fix: {fix}')
    for sub in subs:
        node.destroy_subscription(sub)
    return problems, jaw


def open_jaw_now(node, cfg, jaw, ask):
    """Open arm_b's jaw at the current pose (after a failed close). Typed OPEN unless --yes."""
    frozen = {k: float(v) for k, v in jaw.items() if k.startswith('sb_shoulder45_bimanual_arm_')}
    print(f'arm_b jaw is at {jaw[JAW_B]:.3f}, not open (a failed close?). If it is holding the cover in the air, '
          'opening drops it.', flush=True)
    if ask:
        gate(node, '')
    c = PlaceController(node, cfg, frozen)
    c.hold_before, c.acquire_s = .3, .3
    c.acquire()
    print(f'Jaw opened ({c.open_jaw():.3f}).', flush=True)


def jaw_retry(c, q_hold, action, tries=3):
    """Run a gripper action at a held arm pose; if the Jetson hiccups ('Streaming deadline missed', a 50 ms
    gap in the 5 ms command stream), re-take the pose with the jaw where it is now and try again."""
    for k in range(tries):
        try:
            return action()
        except RuntimeError as e:
            if (not any(m in str(e) for m in ('Streaming deadline missed', 'missed 50 ms deadline', 'did not settle'))
                    or k == tries - 1):
                raise
            end = time.monotonic() + 1.0  # let the feedback streams catch up (they are read by spinning, not sleeping)
            while rclpy.ok() and time.monotonic() < end:
                rclpy.spin_once(c.node, timeout_sec=.02)
            _, g_now = c.snapshot('arm_b')
            print(f'  jaw move interrupted ({e}; jaw at {g_now:.3f}); retrying ({k + 2}/{tries})', flush=True)
            c.set_start(q_hold, g_now)
            c.acquire()


def slowed(segment, factor):
    """Same path, played `factor` times slower."""
    curve, d = segment
    return (lambda t: curve(t / factor)), d * factor


def grasp_problem(T_world_tcp, table_z, scene_xy, max_offset_mm):
    """Why this grasp must not be executed, or None. T_world_tcp: TCP at the end of the descent."""
    x, y, z = T_world_tcp[:3, 3]
    if z > table_z + .05:
        return (f'grasp {(z - table_z) * 1000:.0f} mm above the table: SAM3 is on something else '
                '(the empty engine seat?), not the cover on the table')
    if z < table_z - .015:
        return f'grasp {(table_z - z) * 1000:.0f} mm below the table top'
    if T_world_tcp[2, 2] > -.9:  # TCP z = approach; must point down
        return f'gripper not pointing down ({np.degrees(np.arccos(-np.clip(T_world_tcp[2, 2], -1, 1))):.0f} deg tilt)'
    if scene_xy is not None:
        d = float(np.hypot(x * 1000 - scene_xy[0], y * 1000 - scene_xy[1]))
        if d > max_offset_mm:
            return f'grasp {d:.0f} mm from where the overview saw the cover'
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--yes', action='store_true', help='skip the START prompt (the caller already asked)')
    p.add_argument('--close-target', type=float, default=.82)
    p.add_argument('--contact-window', type=float, nargs=2, default=[.83, .90])
    p.add_argument('--gripper-speed', type=float, default=.1)
    p.add_argument('--slide-views', type=float, default=3.5,
                   help='seconds to hold after closing so place_planner can measure the slide (0 = off)')
    p.add_argument('--open-target', type=float, default=1.)
    p.add_argument('--velocity', type=float, default=.5, help='joint velocity cap (rad/s); was 0.15')
    p.add_argument('--acceleration', type=float, default=.80)
    p.add_argument('--speed-scale', type=float, default=1.)
    p.add_argument('--hold', type=float, default=.3, help='pause (s) at each gripper action / segment start')
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--capture-timeout', type=float, default=60.)
    p.add_argument('--no-check', action='store_true', help='do not measure the placement afterwards (tasks.check_place)')
    p.add_argument('--no-look', action='store_true',
                   help='do not move the camera above the cover first (it is already there)')
    p.add_argument('--descent-velocity', type=float, default=.2,
                   help='the descents onto the cover and onto the seat run no faster than this (rad/s)')
    p.add_argument('--table-z', type=float, default=.082, help='table top in world (m), for the grasp check')
    p.add_argument('--table-lock', nargs=4, type=float, metavar=('X', 'Y', 'AX', 'AY'),
                   help='handover table scan: locked world centre (m) and signed D axis')
    p.add_argument('--max-scene-offset-mm', type=float, default=80., help='grasp must be this close to the overview cover')
    p.add_argument('--max-scene-age-min', type=float, default=180.)
    p.add_argument('--no-scene-check', action='store_true', help='do not compare with the overview cover position')
    p.add_argument('--place-timeout', type=float, default=8., help='s to wait for the place decision after closing')
    a = p.parse_args()
    lock = None
    if a.table_lock is not None:
        from tasks.table_lock import Fix, inside, verify_before_pick
        xy, axis = np.asarray(a.table_lock).reshape(2, 2)
        if (not a.no_look or a.no_scene_check or a.yes or not inside(xy)
                or not np.isclose(np.linalg.norm(axis), 1., atol=.001)):
            p.error('--table-lock requires a valid pose, --no-look, scene checks and manual confirmation')
        lock = Fix(0., xy, axis)
    limits = MotionLimits(a.velocity, a.acceleration, a.speed_scale)
    if not 0 <= a.close_target <= a.contact_window[0] <= a.contact_window[1] < .99 or not 0 < a.gripper_speed <= .2:
        p.error('Invalid jaw parameters')
    if a.execute and not a.yes and not sys.stdin.isatty():
        p.error('Physical execution requires an interactive terminal')
    urdf = str(Path(a.urdf).resolve())
    limits.check_urdf(urdf, RobotKinematics(urdf, 'arm_b_base', 'arm_b_tcp').names)
    print(f'Execution caps: {limits.execution_velocity:g} rad/s, {limits.execution_acceleration:g} rad/s^2', flush=True)

    root = Path('grasp_runs'); root.mkdir(exist_ok=True)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        # 0. everything running? jaw open?  (no motion unless the jaw must be opened: typed OPEN)
        with open(a.config) as f:
            cfg = yaml.safe_load(f)['arms']
        check = Node('pick_and_place_check')
        problems, jaw = preflight(check)
        for pr in problems:
            print('PROBLEM: ' + pr, flush=True)
        if problems:
            check.destroy_node()
            raise SystemExit('Fix the problems above, then run this again.')
        if JAW_B not in jaw:
            check.destroy_node()
            raise SystemExit('No arm_b jaw state on /joint_states. Is the model terminal (model.launch.py) running?')
        if jaw[JAW_B] < .99:
            if lock is not None:
                check.destroy_node()
                raise SystemExit('Jaw no longer open after the table scan')
            if not a.execute:
                check.destroy_node()
                raise SystemExit(f'arm_b jaw is at {jaw[JAW_B]:.3f}, not open. Run with --execute to open it.')
            open_jaw_now(check, cfg, jaw, ask=not a.yes)
        check.destroy_node()
        try:  # a handover that died leaves this for up to 10 min; place_planner then ignores the table views
            if time.time() < float((yaml.safe_load(open('calibration/handover_active.yaml')) or {}).get('until', 0)):
                raise SystemExit('A handover (tasks.handover) is marked as running. If none is: '
                                 'rm calibration/handover_active.yaml, then run this again.')
        except (OSError, ValueError, TypeError):
            pass
        print('Cameras, SAM3, grasp transformer, place planner running; jaw open.', flush=True)

        # 0a. the last overview scan must have worked: an older saved scene points at where the cover used to be
        caps = sorted(Path('calibration/captures').glob('overview_*'), key=lambda q: q.stat().st_mtime)
        if not a.no_scene_check and caps and SCENE.exists() and caps[-1].stat().st_mtime > SCENE.stat().st_mtime + 5:
            raise SystemExit(f'The last overview scan ({caps[-1].name}) did not find the cover, so the '
                             f'saved cover position is old ({time.strftime("%H:%M", time.localtime(SCENE.stat().st_mtime))}). '
                             'Fix the scan first (python3 calibration/scene_locate.py --capture), then run again.')
        # 0a'. the matched seat must belong to where the engine is now (else the place is unreachable / wrong)
        try:
            eng = (yaml.safe_load(SCENE.read_text()) or {}).get('engine')
            seat = (yaml.safe_load(open('calibration/camera_calibration.yaml')) or {}).get('place_fixture')
            if eng and seat and not a.no_scene_check:
                gap = float(np.hypot(*(np.array(eng['xy_mm']) - np.array(seat['translation'][:2]) * 1000)))
                if gap > 150:
                    raise SystemExit(f'The engine moved: the overview sees it {gap:.0f} mm from the matched seat. '
                                     'Match the seat again first (overview terminal: look_at_cover --target engine '
                                     '--source overview, capture_view --name engine, fixture_match --save).')
        except (OSError, KeyError, TypeError):
            pass
        # 0b. camera 17 cm above the cover (tasks.look_at_cover, its own START), so SAM3 sees it up close
        if a.execute and not a.no_look:
            import subprocess
            look = [sys.executable, '-u', '-m', 'tasks.look_at_cover', '--target', 'cover', '--execute',
                    '--velocity', str(min(a.velocity, .4))] + (['--yes'] if a.yes else [])
            print('Moving the camera above the cover first: ' + ' '.join(look[2:]), flush=True)
            if subprocess.run(look).returncode != 0:
                raise SystemExit('Camera move above the cover did not finish; nothing else was done.')
            time.sleep(2.)  # let SAM3 + the grasp transformer catch up on the new view

        # 1. freeze one grasp (same as tasks.full_grasp); bad grasps are thrown away and re-captured
        world_tcp = RobotKinematics(urdf, 'world', 'arm_b_tcp')
        scene = load_scene(a.max_scene_age_min) if not a.no_scene_check else None
        if lock is not None and (scene is None or scene.shape != (2,) or
                                 not np.linalg.norm(scene / 1000 - lock.xy) <= .060):
            raise SystemExit('Missing overview or disagreement with table lock')
        if scene is not None:
            print(f'Overview cover at x {scene[0]:.0f} y {scene[1]:.0f} mm: grasps farther than '
                  f'{a.max_scene_offset_mm:.0f} mm from it are rejected', flush=True)
        deadline = time.monotonic() + a.capture_timeout
        rejected = 0
        # listen to SAM3 / grasp transformer warnings, so a timeout can say WHY there was no grasp
        from rcl_interfaces.msg import Log
        heard = Node('pick_and_place_listen')
        why = {}
        heard.create_subscription(Log, '/rosout', lambda m: why.update({m.name: m.msg}) if (
            m.level >= Log.WARN and ('sam3' in m.name or 'grasp' in m.name)) else None, 50)
        last_shown = [time.monotonic()]
        while True:
            path = Path(tempfile.mkdtemp(prefix='run-', dir=root)).resolve() / 'frozen_trajectory.npz'
            node = FrozenPreview(limits=limits)
            if not node.set_parameters([Parameter('output', value=str(path))])[0].successful:
                raise RuntimeError('Could not set output path')
            while rclpy.ok() and not path.is_file():
                rclpy.spin_once(heard, timeout_sec=0)
                if why and time.monotonic() - last_shown[0] > 10:  # every 10 s: what SAM3 is complaining about
                    print('  still waiting; ' + '; '.join(f'{k}: {v}' for k, v in why.items())[:300], flush=True)
                    last_shown[0] = time.monotonic()
                if time.monotonic() >= deadline:
                    node.destroy_node(); node = None
                    if why:
                        print('Last warnings: ' + '; '.join(f'{k}: {v}' for k, v in why.items()), flush=True)
                    check = Node('pick_and_place_check')
                    problems, _ = preflight(check)
                    check.destroy_node()
                    for pr in problems:
                        print('PROBLEM: ' + pr, flush=True)
                    raise SystemExit(f'No valid grasp in {a.capture_timeout:.0f} s ({rejected} rejected). ' +
                                     ('Fix the problems above.' if problems else
                                      'Everything is running, but SAM3 made no grasp (see the warnings above). Is the '
                                      'camera above the cover (python -u -m tasks.look_at_cover --target cover --execute) '
                                      'and does SAM3 show ~98 x 75 mm with a clearance of a few mm?'))
                rclpy.spin_once(node, timeout_sec=.1)
            node.destroy_node(); node = None
            plan = FullPlan(path, urdf, limits)
            why.clear()
            tcp = world_tcp.fk(plan.curve(1, plan.duration(1)))
            problem = grasp_problem(tcp, a.table_z, scene, a.max_scene_offset_mm)
            if lock is not None and not np.linalg.norm(tcp[:2, 3] - lock.xy) <= .015:
                problem = 'frozen grasp outside 15 mm of the wrist lock'
            if problem is None:
                break
            rejected += 1
            print(f'Grasp rejected ({problem}); waiting for the next one...', flush=True)
            time.sleep(1.)
        heard.destroy_node()
        print(f'Grasp: arm_b_tcp {(tcp[2, 3] - a.table_z) * 1000:+.1f} mm above the table top '
              f'(world z {tcp[2, 3] * 1000:.1f} mm; cover is ~14 mm thick)', flush=True)
        for i, name in enumerate(('pre-grasp', 'descent', 'lift')):
            print(f'{name:>10}: {plan.duration(i):5.1f} s', flush=True)
        print('Then: place planned from the measured grasp right after the jaw closes. NOT collision checked.', flush=True)
        if not a.execute:
            print('READ ONLY (no --execute). No robot commands.', flush=True)
            return

        node = Node('pick_and_place')
        got = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(PoseArray, '/place/base_waypoints', lambda m: got.update(wp=(time.time(), m)), latched)
        node.create_subscription(String, '/place/status', lambda m: got.update(status=(time.time(), m.data)), latched)
        print('Watch arm A, the engine and cables. Hold the E-stop.', flush=True)
        if not a.yes:
            gate(node, '')
        if lock is not None:
            verify_before_pick(node, a.table_z, lock, scene / 1000)
        plan.verify_file(fresh=True)

        c = PlaceController(node, cfg, plan.state)
        c.hold_before, c.hold_after, c.acquire_s = a.hold, 2., a.hold
        c.max_rate = limits.execution_velocity
        seg = lambda s: (lambda t: plan.curve(s, t), plan.duration(s))

        # 2. pick: pre-grasp + descent in one motion, close
        c.acquire()
        k = max(1., a.velocity / a.descent_velocity)  # the last few cm onto the cover stay slow
        c.move(*chain(seg(0), slowed(seg(1), k)))
        print(f'At the grasp pose (joint error {np.degrees(c.end_error):.2f} deg).', flush=True)
        if a.slide_views > 0:  # SAM3 (~1 Hz) needs a view from here before the jaw closes, for the slide measurement
            end = time.time() + 1.5
            while rclpy.ok() and time.time() < end:
                rclpy.spin_once(node, timeout_sec=.05)
        c.set_start(plan.curve(2, 0.), 1.); c.acquire()
        def close_once():
            _, g_now = c.snapshot('arm_b')
            if g_now < .99 and a.contact_window[0] <= g_now <= a.contact_window[1]:
                return g_now  # a retry after a hiccup: the jaw already closed on the cover
            if g_now < a.contact_window[0]:  # closed past the cover's width: nothing (or only an edge) between the fingers
                raise RuntimeError(f'Jaw closed to {g_now:.3f}, past the cover (expected {a.contact_window[0]:.2f}-'
                                   f'{a.contact_window[1]:.2f}): the fingers missed it or only caught its edge. '
                                   'Nothing lifted. Open the jaw: python -u -m tasks.open_gripper')
            return c.close(a.close_target, a.gripper_speed, a.contact_window)
        g = jaw_retry(c, plan.curve(2, 0.), close_once)
        t_closed = time.time()
        print(f'Closed on the cover (jaw {g:.3f}).', flush=True)
        if a.slide_views > 0:  # hold at the grasp pose so SAM3 sees how far the cover moved while closing
            end = time.time() + a.slide_views
            while rclpy.ok() and time.time() < end:
                rclpy.spin_once(node, timeout_sec=.05)

        # 3. place decision from place_planner (measured grasp), then plan from the lift end
        place = None
        while rclpy.ok() and time.time() < t_closed + a.place_timeout:
            rclpy.spin_once(node, timeout_sec=.05)
            st, wp = got.get('status'), got.get('wp')
            if st and wp and st[0] > t_closed + .2 and wp[0] > t_closed + .2:
                if 'UNDECIDED' not in st[1]:
                    place = wp[1]
                    break
        print('Place: ' + (got.get('status', (0, 'no /place/status. Is place_planner.py run (F) running?'))[1]), flush=True)
        lift = seg(2)
        targets = None
        if place is not None and place.header.frame_id == 'arm_b_base' and len(place.poses) == 3:
            targets = [pose_to_T(q) for q in place.poses]
            model = RobotKinematics(urdf, 'arm_b_base', 'arm_b_tcp')
            planner = TrajectoryPlanner(model, a.velocity, a.acceleration)
            q_lift = lift[0](lift[1])
            via = []  # extra joint move to a point above place_pre when the direct carry would sag
            for up in (0., .08, .15, .25):
                try:
                    q0, legs = q_lift, []
                    if up:
                        V = targets[0].copy(); V[2, 3] += up
                        legs = [planner.plan_joint_trajectory(q_lift, planner.ik(V, q_lift, multi=True))]
                        q0 = legs[0].q[-1]
                    traj = planner.plan(q0, targets)
                except ValueError as exc:
                    print(f'  carry via +{up * 100:.0f} cm: {exc}', flush=True)
                    continue
                # sag = how far a joint move goes below the lower of its two ends (the lift end may sit below place_pre)
                zs = [traj.tcp[traj.stage == 0][:, 2, 3]] + [l.tcp[:, 2, 3] for l in legs]
                sag = max(min(z[0], z[-1]) - z.min() for z in zs)
                print(f'  carry{f" via +{up * 100:.0f} cm" if up else ""}: sags {sag * 100:.1f} cm below its ends', flush=True)
                if sag <= .05:
                    via = [stage_curve(l, 0, a.speed_scale) for l in legs]
                    if up:
                        print(f'  direct carry would dip below the place approach: going via {up * 100:.0f} cm above it',
                              flush=True)
                    break
            else:
                traj = None
            if traj is None:
                print('Carry move sags > 5 cm even via a point 25 cm above the place approach: not placing.', flush=True)
                targets = None
            else:
                pc = [stage_curve(traj, s, a.speed_scale) for s in range(3)]
        c.set_start(lift[0](0.), g); c.acquire()
        if targets is None:
            c.move(*lift)
            print('Lifted only (place not decided). Check, then use tasks.full_place.', flush=True)
            return

        # 4. lift + carry + descent in one motion, open, retreat
        c.move(*chain(lift, *via, pc[0], slowed(pc[1], k)))
        c.set_start(pc[1][0](pc[1][1]), g); c.acquire()
        g = jaw_retry(c, pc[1][0](pc[1][1]), lambda: c.open_jaw(a.open_target, a.gripper_speed))
        c.set_start(pc[2][0](0.), g); c.acquire()
        c.move(*pc[2])
        print('Pick and place complete.', flush=True)

        # 5. measure how well it sat down: camera above the seat (own START), then tasks.check_place
        if not a.no_check:
            import subprocess
            node.destroy_node(); node = None
            look = [sys.executable, '-u', '-m', 'tasks.look_at_cover', '--target', 'engine', '--source', 'seat',
                    '--height', '0.25', '--execute', '--velocity', str(min(a.velocity, .4))] + (['--yes'] if a.yes else [])
            print('Measuring the placement: ' + ' '.join(look[2:]), flush=True)
            if subprocess.run(look).returncode == 0:
                time.sleep(2.)
                subprocess.run([sys.executable, '-u', '-m', 'tasks.check_place'])
    except KeyboardInterrupt:
        print('Interrupted. No further stages commanded; inspect robot.', flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
