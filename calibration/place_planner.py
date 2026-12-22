#!/usr/bin/env python3
"""Place targets for the cover: where the arm must go to seat the cover on the engine.

Poses are taught and stored for arm_b_tool0 (the flange), so they do not depend on which gripper
URDF defines arm_b_tcp (cell_robotiq.urdf = 2F-85, TCP 142.2 mm).
They are converted to the TCP of the URDF the IK uses (--ik-urdf) only when published.

  T_world_tool0 = T_world_fixture @ T_fixture_obj @ inv(T_tool0_obj)

  T_world_fixture  tf 'place_fixture' (touch_fixture.py)
  T_fixture_obj    where the cover sits, saved once by 'teach'
  T_tool0_obj      cover in the gripper for THIS pick. Default: same as when taught.
                   If pick publishes it (PoseStamped on --tool0-obj-topic, frame arm_b_tool0), it is used.

1) teach (once): grasp the cover with arm_b like a normal pick, hand-guide it until it sits
   perfectly on the rim, hold still:      python3 calibration/place_planner.py teach
2) run (every place):                     python3 calibration/place_planner.py run [--check]
   /place/base_waypoints  PoseArray in arm_b_base [pre, place, retreat] of the IK TCP
                          (same format as /grasp/base_waypoints -> Chaewon's IK / trajectory code)
   /place/{pre,target,retreat}_pose  PoseStamped in world, + tf place_pre/place_target/place_retreat
   --check: solve IK + plan the trajectory with motion_planning (read only, nothing moves).

Flip (the gripper can grab the cover either way round): default --flip auto.
   While the cover lies on the table (jaw open), every SAM3 frame on /grasp/object_cloud votes for
   which way the round end of the D points (cover_heading.py). When the jaw closes on it, the vote
   is turned into "cover +x in the hand" (tool0 frame) and frozen until the jaw opens again.
   The place is turned 180 deg about the tool axis if that makes the cover's round end land on the
   seat's round end (place_fixture +x, from fixture_match). Keep this running DURING the pick.
   --flip forces the turn, --no-flip forbids it. The decision is published on /place/status.
"""
import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml

import calib_common as cc
from cover_heading import heading_xy, in_hand

GOAL_PATH = os.path.join(cc.FOLDER, "place_goal.yaml")
IN_HAND_PATH = os.path.join(cc.FOLDER, "last_cover_in_hand.yaml")
CENTER_PATH = os.path.join(cc.FOLDER, "grasp_center.yaml")     # learned grasp centring, read by grasp_pose_transformer
ERRORS_PATH = os.path.join(cc.FOLDER, "place_errors.yaml")         # written by tasks.check_place
APPLIED_PATH = os.path.join(cc.FOLDER, "grasp_shift_applied.yaml")  # written by grasp_pose_transformer
HANDOVER_PATH = os.path.join(cc.FOLDER, "handover_active.yaml")     # written by tasks.handover while it runs
LEARN_RUNS = 5


def handover_active():
    """tasks.handover is running: the cover comes from a person's hand, not from the table. Then the in-hand pose
    comes only from tasks.handover (last_cover_in_hand.yaml, source handover), table views are ignored and
    nothing is learned (slide, hand offset)."""
    try:
        return time.time() < float((yaml.safe_load(open(HANDOVER_PATH)) or {}).get("until", 0))
    except (OSError, ValueError, TypeError):
        return False


USE_CAMERA_BIAS = False  # off: the in-hand offset from check_place (TCP frame, consistent) is used instead
CAM = "arm_b_wrist_camera_left_camera_frame"   # frame of /grasp/object_cloud (x = viewing direction)


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


TILT_DEAD_DEG = 2.0       # a measured in-hand tilt smaller than this is camera noise
FINGER_MARGIN_MM = 3.0    # a grasp this much deeper than the table pick still clears the engine (TCP 16-21 mm above
                          # the table placed cleanly, 10 mm hit it, 12/18; the table pick is 19)


def level_in_hand(n_tool, x_jaw, dead_deg=TILT_DEAD_DEG):
    """Turn of the tool (3x3, to be applied in the tool0 frame) that makes a plate whose top normal is n_tool in
    tool0 lie as if it were held flat (normal = tool -z), and the angle (deg). Only the turn about the jaw axis: flat
    fingers hold the plate square the other way, so a tilt measured there is noise."""
    x = np.asarray(x_jaw, float) / np.linalg.norm(x_jaw)
    n = np.asarray(n_tool, float)
    n = n - (n @ x) * x
    n /= np.linalg.norm(n)
    up = np.array([0.0, 0.0, -1.0])
    t = float(np.arctan2(x @ np.cross(n, up), n @ up))
    if abs(np.degrees(t)) < dead_deg:
        return np.eye(3), 0.0
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K, float(np.degrees(t))


def handover_place(R, z_tool, c_tool, z_face, n_tool, x_jaw):
    """Tool0 pose in the seat frame that puts the MEASURED centre of the plate's top face over the seat origin.
    R, z_tool: tool0 orientation and height for a plate held flat. Uses the whole 3D centre: the taught tool is
    1.1 deg off the seat normal, so leaving out the ~148 mm from tool0 to the plate shifts it 2.9 mm (the table pick
    does; --hand-offset-mm 3.0 1.4 makes up for it there). Returns (T, levelling angle deg)."""
    Q, tilt = level_in_hand(n_tool, x_jaw)
    c = np.array([c_tool[0], c_tool[1], z_face])
    Rn = R @ Q
    height = z_tool + (R @ c)[2]
    return cc.make_T(Rn, np.array([0.0, 0.0, height]) - Rn @ c), tilt


# corners of the open fingertips in the TCP frame (2F-85: 85 mm open, 22 mm wide pads, mesh tip 18.75 mm past the TCP)
FINGERTIPS = np.array([[x, y, 0.01875, 1.0] for x in (-0.0425, 0.0425) for y in (-0.011, 0.011)]).T


def finger_raise(T_place, T_taught, T_tool0_tcp, margin_mm=FINGER_MARGIN_MM):
    """How much higher (m) to release so that no fingertip gets more than margin_mm lower over the seat than in the
    taught place (a table pick): a plate grabbed deeper in the gripper, or tilted, has the fingertips further below it.
    Poses are tool0 in the seat frame."""
    low = [(T @ T_tool0_tcp @ FINGERTIPS)[2].min() for T in (T_place, T_taught)]
    return max(0.0, low[1] - margin_mm / 1000 - low[0])


def learn_camera_bias(R_look, c_look, R_grasp, c_grasp):
    """Wrist-camera centre bias, learned automatically.

    The cover centre SAM3 reports is off by a fixed amount e in the wrist camera's own frame
    (camera-to-flange calibration + segmentation edge bias): seen = true + R_world_cam @ e. The grasp is
    computed from the view at the look pose, so the jaw centre lands R_look @ e off the cover and one finger
    touches first. The same cover seen from the look pose and from the grasp orientation (camera turned)
    differs by (R_grasp - R_look) @ e, which gives e. Least squares over the last runs; e = [y, z] lateral
    to the viewing axis. grasp_pose_transformer subtracts R_cam @ e from every grasp."""
    d = (yaml.safe_load(open(CENTER_PATH)) if os.path.exists(CENTER_PATH) else None) or {}
    old = np.array(d.get("e_cam_mm", [0.0, 0.0]), float)
    runs = d.get("runs") or []
    A = (R_grasp - R_look)[:2, 1:3]
    runs = (runs + [{"A": [[round(float(v), 4) for v in r] for r in A],
                     "d_mm": [round(float(v), 2) for v in (np.array(c_grasp) - np.array(c_look))]}])[-8:]
    M = np.array([r["A"] for r in runs]).reshape(-1, 2)
    y = np.array([r["d_mm"] for r in runs]).reshape(-1)
    e = np.linalg.solve(M.T @ M + 0.05 * np.eye(2), M.T @ y)
    if np.linalg.norm(e) > 10:
        e *= 10 / np.linalg.norm(e)
    with open(CENTER_PATH, "w") as f:
        yaml.safe_dump({"e_cam_mm": [round(float(v), 2) for v in e], "runs": runs,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    return old, e, len(runs)


def learn_slide(slide_mm):
    """Grasp shift along TCP x so the jaw centre lands on the cover. The cover moved slide_mm (toward the jaw centre)
    while closing with shift `applied`, so that grasp should have been shifted applied - slide_mm. New shift =
    median of the last 5 of those."""
    d = (yaml.safe_load(open(CENTER_PATH)) if os.path.exists(CENTER_PATH) else None) or {}
    try:  # the shift grasp_pose_transformer really used (it may still have been the check_place fallback)
        applied = float((yaml.safe_load(open(APPLIED_PATH)) or {})["lateral_mm"])
    except (OSError, KeyError, TypeError, ValueError):
        applied = float(d.get("lateral_mm", 0.0)) if "slides" in d else 0.0
    hist = ((d.get("slides") or []) + [round(applied - slide_mm, 1)])[-10:]
    new = float(np.clip(np.median(hist[-LEARN_RUNS:]), -10.0, 10.0))
    with open(CENTER_PATH, "w") as f:
        yaml.safe_dump({"lateral_mm": round(new, 1), "slides": hist, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    return applied, new, len(hist)


def learned_hand_offset():
    """Median in-hand offset (TCP x, y mm) of the last placements measured by tasks.check_place."""
    try:
        runs = yaml.safe_load(open(ERRORS_PATH)) or []
    except OSError:
        return [0.0, 0.0], 0
    sl = [[r["slide_x_mm"], r["slide_y_mm"]] for r in runs if "slide_x_mm" in r][-LEARN_RUNS:]
    if not sl:
        return [0.0, 0.0], 0
    return [float(np.clip(v, -15, 15)) for v in np.median(sl, axis=0)], len(sl)
STARTER = os.path.dirname(cc.FOLDER)
JAW = "sb_shoulder45_bimanual_{arm}_gripper_width_joint"
JAW_OPEN = 0.95        # same threshold as tasks/full_place.py
MIN_VOTES, MIN_AGREE, MIN_CONTRAST_MM = 3, 0.6, 6.0


class AutoFlip:
    """Measures the cover in the hand, so the place puts the cover's centre on the seat's centre and its
    round end on the seat's round end, whatever the grasp was.

    While the jaw is open, each SAM3 frame (/grasp/object_cloud) gives the cover's centre and direction on
    the table (cover_heading.py). When the jaw closes, they are converted into the tool0 frame and frozen
    until the jaw opens again. Height and tool tilt still come from teach.
    """

    def __init__(self, node, world, tool0, jaw_name, T_tool0_tcp=None):
        self.node, self.world, self.tool0, self.jaw_name = node, world, tool0, jaw_name
        # The 2F-85 closes both fingers together, so the cover ends up centred between them along the
        # jaw axis (TCP x), even if the camera saw it off-centre and it slid while closing. None = off.
        self.T_tool0_tcp = T_tool0_tcp
        self.jaw, self.votes, self.hand, self.info = None, [], None, ""
        self.views = []  # (time, R_world_cam, centre xy mm) of every good view, for the camera bias
        self.before, self.after, self.closed_at, self.slide_done, self.tcp_x = [], [], None, True, None
        self.R_close = None
        self.rejected = 0
        self.raise_m = 0.0  # handover: release this much higher (finger_raise)

    def on_joints(self, names_positions):
        if self.jaw_name in names_positions:
            self.jaw = float(names_positions[self.jaw_name])

    def on_cloud(self, msg):
        if self.jaw is None or msg.width < 80:
            return
        if handover_active():  # cover in a person's hand: no table votes, no slide learning
            self.votes, self.before, self.after = [], [], []
            return
        closed = self.jaw <= JAW_OPEN
        if closed and (self.closed_at is None or time.time() - self.closed_at > 8):
            return  # in the hand / carried: only the few seconds at the grasp pose right after closing are used
        from rclpy.duration import Duration
        from rclpy.time import Time
        try:
            tf = self.node.tf_buffer.lookup_transform(self.world, msg.header.frame_id,
                                                      Time.from_msg(msg.header.stamp), timeout=Duration(seconds=0.3))
        except Exception:
            return
        T = cc.transform_msg_to_T(tf.transform)
        rec = np.frombuffer(bytes(msg.data), dtype=np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                                                            "offsets": [0, 4, 8], "itemsize": msg.point_step}))
        P = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(float) @ T[:3, :3].T + T[:3, 3]
        if not 0.03 <= float(np.median(P[:, 2])) <= 0.15:  # not lying on the table (engine, arm, ...)
            self.rejected += 1
            return
        # same-pose before/after views for the slide measurement: plain point median (fingers cover both sides alike)
        snap = (time.time(), T[:3, 3].copy(), np.median(P[:, :2], axis=0) * 1000)
        if closed:
            self.after.append(snap)
            self.measure_slide()
            return
        self.before = [v for v in self.before if time.time() - v[0] < 10][-20:] + [snap]
        try:
            r = heading_xy(P[:, :2])
        except ValueError:
            return
        if not (80 <= r["length_mm"] <= 125 and 55 <= r["width_mm"] <= 100) or r["contrast_mm"] < MIN_CONTRAST_MM:
            self.rejected += 1
            return
        if self.votes and np.linalg.norm(r["center_mm"] - self.votes[-1][2]) > 15:
            self.votes = []  # the cover moved (or another object): start over
        self.votes = (self.votes + [(r["axis"], r["contrast_mm"], r["center_mm"])])[-30:]
        self.views = [v for v in self.views if time.time() - v[0] < 90][-150:] + [(time.time(), T[:3, :3], r["center_mm"])]

    def measured(self):
        """(world xy unit axis to the round end, centre xy mm, agreement 0..1, n) or None."""
        if len(self.votes) < MIN_VOTES:
            return None
        s = sum(c * a for a, c, _ in self.votes)
        agree = float(np.linalg.norm(s) / sum(c for _, c, _ in self.votes))
        center = np.median(np.array([m for _, _, m in self.votes]), axis=0)
        return s / np.linalg.norm(s), center, agree, len(self.votes)

    def update(self):
        """Freeze the cover pose in tool0 when the jaw closes; forget it when the jaw opens."""
        if self.jaw is None:
            self.info = "UNDECIDED: no gripper state on /joint_states yet"
            return
        if self.jaw > JAW_OPEN:
            self.closed_at, self.after = None, []
            self.hand = None
            if os.path.exists(IN_HAND_PATH):  # nothing in the hand: a saved grasp is stale
                os.remove(IN_HAND_PATH)
            h = self.measured()
            self.info = ("UNDECIDED: cover not held yet; " +
                         (f"cover seen {h[3]} times ({h[2]:.0%} agree)" if h else f"{len(self.votes)} views so far"))
            return
        if self.hand is not None:
            return
        if handover_active():
            saved = yaml.safe_load(open(IN_HAND_PATH)) if os.path.exists(IN_HAND_PATH) else None
            if saved and saved.get("source") == "handover" and time.time() - saved["time"] < 600:
                self.hand = {"a": np.array(saved["a_tool"]), "c": np.array(saved["c_tool_m"]),
                             "dz": float(saved.get("dz_m", 0.0)), "source": "handover",
                             "n": saved.get("n_tool"), "z_face": saved.get("z_face_m"),
                             "info": "handover: " + saved["info"]}
                self.slide_done = True
                return
            self.info = "UNDECIDED: handover: cover held, waiting for tasks.handover to measure it in the gripper"
            return
        h = self.measured()
        if h is not None and h[2] >= MIN_AGREE:
            T_now = self.node.lookup(self.world, self.tool0)  # the grasp pose (the arm holds still while closing)
            self.closed_at, self.slide_done, self.after = time.time(), False, []
            if self.T_tool0_tcp is not None:
                self.tcp_x = T_now[:3, :3] @ self.T_tool0_tcp[:3, 0]
            self.R_close = T_now[:3, :3]
            a_tool = in_hand(h[0], T_now[:3, :3])
            c_tool = T_now[:3, :3].T @ (np.array([h[1][0] / 1000, h[1][1] / 1000, T_now[2, 3]]) - T_now[:3, 3])
            info = f"{h[3]} views of the cover before the grasp ({h[2]:.0%} agree)"
            learned = self.camera_bias(T_now) if USE_CAMERA_BIAS else None
            if learned is not None:
                c_g, note = learned
                c_tool = T_now[:3, :3].T @ (np.array([c_g[0] / 1000, c_g[1] / 1000, T_now[2, 3]]) - T_now[:3, 3])
                info += "; " + note
            c_before_centring = c_tool.copy()
            if self.T_tool0_tcp is not None:
                x = self.T_tool0_tcp[:3, 0] / np.linalg.norm(self.T_tool0_tcp[:3, 0])
                slide = float((c_tool - self.T_tool0_tcp[:3, 3]) @ x)
                c_tool = c_tool - slide * x
                info += f"; jaws centred it: seen {slide * 1000:+.1f} mm along the jaw axis"
                print(f"  grasp: camera saw the cover {slide * 1000:+.1f} mm from the TCP along the jaw axis", flush=True)
            self.hand = {"a": a_tool, "c": c_tool, "c_seen": c_before_centring, "info": info}
            with open(IN_HAND_PATH, "w") as f:
                yaml.safe_dump({"a_tool": [round(float(v), 6) for v in a_tool],
                                "c_tool_m": [round(float(v), 6) for v in c_tool], "time": time.time(),
                                "info": self.hand["info"]}, f)
            return
        saved = yaml.safe_load(open(IN_HAND_PATH)) if os.path.exists(IN_HAND_PATH) else None
        if saved and "c_tool_m" in saved and time.time() - saved["time"] < 1800:  # planner restarted while holding
            self.hand = {"a": np.array(saved["a_tool"]), "c": np.array(saved["c_tool_m"]),
                         "info": "saved grasp: " + saved["info"]}
            return
        if h is not None:  # seen, but the views disagree which way the round end of the D points
            self.info = (f"UNDECIDED: cover held; {h[3]} views before the grasp, but only {h[2]:.0%} agree which way "
                         f"its round end points (need {MIN_AGREE:.0%}): not placing a possibly 180 deg turned cover")
            return
        self.info = ("UNDECIDED: cover held, but it was not seen before the grasp "
                     f"({len(self.votes)} views, {self.rejected} rejected). Keep place_planner running during the pick")

    def measure_slide(self):
        """How far the cover really moved while the jaw closed, seen by the wrist camera from the same pose before
        and after (so camera calibration errors cancel). Along the jaw axis this is how far the first finger
        pushed it. Learns the grasp shift that makes both fingers touch together (grasp_pose_transformer)."""
        if self.slide_done or self.tcp_x is None or len(self.after) < 2:
            return
        cam = self.after[-1][1]
        pre = [v for v in self.before if np.linalg.norm(v[1] - cam) < 0.005 and self.closed_at - v[0] < 6]
        if not pre:
            self.slide_done = True
            msg = "slide not measured (no view at the grasp pose before closing)"
            print("  " + msg, flush=True)
            if self.hand is not None:
                self.hand["info"] += "; " + msg
            return
        self.slide_done = True
        move = np.median([v[2] for v in self.after], axis=0) - np.median([v[2] for v in pre], axis=0)
        x = self.tcp_x[:2] / max(np.linalg.norm(self.tcp_x[:2]), 1e-9)
        slide = float(move @ x)
        across = float(np.linalg.norm(move - slide * x))
        if abs(slide) > 15 or across > 8:
            print(f"  slide: {slide:+.1f} mm along the jaw, {across:.1f} mm across: implausible, not used", flush=True)
            return
        applied, new, n = learn_slide(slide)
        print(f"  slide: the cover moved {slide:+.1f} mm along the jaw axis while closing (grasp shift was "
              f"{applied:+.1f} mm) -> next grasp shift {new:+.1f} mm ({n} grasps)", flush=True)
        if self.hand is not None:
            # The place keeps "the jaws centre it" along the jaw axis. 12/18: the cover barely moved while closing
            # (-0.6 mm), so it was already between the fingers, yet the camera had seen it -7.1 mm off the TCP;
            # using seen + moved put that camera error (~7 mm along the jaw) into the place. The slide only teaches
            # the next grasp shift.
            self.hand["info"] += (f"; SLIDE measured: cover moved {slide:+.1f} mm along the jaw, "
                                  f"{across:.1f} mm across (place keeps it centred); next grasp shift {new:+.1f} mm")

    def camera_bias(self, T_now):
        """Learn the wrist-camera bias from the look-pose views vs the grasp-orientation views of this pick.
        Returns (bias-corrected cover centre xy mm seen at the grasp orientation, note) or None."""
        try:
            R_g = self.node.lookup(self.world, CAM)[:3, :3]
        except Exception:
            return None
        recent = [v for v in self.views if time.time() - v[0] < 90]
        grasp = [v for v in recent if rot_deg(v[1], R_g) < 8]
        if len(grasp) < 3:
            return None
        cg = np.median([v[2] for v in grasp], axis=0)
        recent = [v for v in recent if np.linalg.norm(np.array(v[2]) - cg) < 20]  # same cover
        far = [v for v in recent if rot_deg(v[1], R_g) > 20]
        d = (yaml.safe_load(open(CENTER_PATH)) if os.path.exists(CENTER_PATH) else None) or {}
        e = np.array(d.get("e_cam_mm", [0.0, 0.0]), float)
        note = "no look-pose views (camera bias kept)"
        if len(far) >= 3:
            R_l = far[0][1]  # the look pose: the first views, before the arm turned for the grasp
            look = [v for v in far if rot_deg(v[1], R_l) < 5]
            if len(look) >= 3:
                cl = np.median([v[2] for v in look], axis=0)
                old, e, n = learn_camera_bias(R_l, cl, R_g, cg)
                turn = rot_deg(R_l, R_g)
                print(f"  camera centre bias: look vs grasp view (camera turned {turn:.0f} deg) differ by "
                      f"{np.linalg.norm(cg - cl):.1f} mm -> bias {e[0]:+.1f} {e[1]:+.1f} mm (camera y z; was "
                      f"{old[0]:+.1f} {old[1]:+.1f}, {n} runs). grasp_pose_transformer corrects the next grasp.",
                      flush=True)
                note = f"camera bias {e[0]:+.1f} {e[1]:+.1f} mm"
        corr = (R_g @ np.array([0.0, e[0], e[1]]))[:2]
        return cg - corr, note

    def place(self, T_world_tool0_teach, T_world_fixture):
        """Tool0 place pose from the measured grasp, or (None, reason). Height and tilt from teach."""
        self.update()
        if self.hand is None:
            return None, self.info
        self.raise_m = 0.0
        Tf = cc.inv_T(T_world_fixture) @ T_world_tool0_teach      # teach, in the fixture frame
        a_f = Tf[:3, :3] @ self.hand["a"]
        yaw = np.arctan2(a_f[1], a_f[0])                           # cover +x vs seat +x, if placed like teach
        c, s = np.cos(-yaw), np.sin(-yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ Tf[:3, :3]
        off = R @ self.hand["c"]
        # cover centre over the seat centre; handover: the cover sits dz further out of the hand than in a
        # table grasp (dz < 0: deeper in the hand), so the tool goes dz higher to put the cover at the taught height
        Tn = cc.make_T(R, np.array([-off[0], -off[1], Tf[2, 3] + self.hand.get("dz", 0.0)]))
        shift = np.linalg.norm(Tn[:2, 3] - Tf[:2, 3]) * 1000
        text = (f"measured grasp: turned {np.degrees(-yaw):+.0f} deg vs teach"
                f"{' (FLIP)' if abs(yaw) > np.pi / 2 else ''}, shifted {shift:.0f} mm ({self.hand['info']})")
        if shift > 40:
            return None, f"UNDECIDED: measured grasp is {shift:.0f} mm from teach, not trusted. " + text
        if self.hand.get("n") is not None and self.hand.get("z_face") is not None:  # handover, measured by arm A
            x_jaw = self.T_tool0_tcp[:3, 0] if self.T_tool0_tcp is not None else np.array([1.0, 0.0, 0.0])
            Tn, tilt = handover_place(R, Tn[2, 3], self.hand["c"], self.hand["z_face"], self.hand["n"], x_jaw)
            if tilt:
                text += f"; gripper tilted {tilt:+.1f} deg to put the cover down flat"
            if self.T_tool0_tcp is not None:
                self.raise_m = finger_raise(Tn, Tf, self.T_tool0_tcp)
            if self.raise_m > 0.0005:
                text += (f"; released {self.raise_m * 1000:.1f} mm higher (the fingertips are lower under the cover than "
                         "in a table pick)")
        return T_world_fixture @ Tn, text



def T_to_dict(T):
    return {"xyz_m": [round(float(v), 6) for v in T[:3, 3]],
            "xyzw": [round(float(v), 8) for v in cc.matrix_to_quat(T[:3, :3])]}


def dict_to_T(d):
    return cc.make_T(cc.quat_to_matrix(*d["xyzw"]), np.array(d["xyz_m"]))


def urdf_chain(path, parent, child):
    """Fixed-joint transform parent->child from a URDF file."""
    joints = {j.find("child").get("link"): j for j in ET.parse(path).getroot().findall("joint")}
    T, link = np.eye(4), child
    while link != parent:
        j = joints[link]
        if j.get("type") != "fixed":
            raise ValueError(f"movable joint {j.get('name')} between {parent} and {child}")
        o, M = j.find("origin"), np.eye(4)
        if o is not None:
            r, p, y = np.fromstring(o.get("rpy", "0 0 0"), sep=" ")
            cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
            M[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]]
            M[:3, 3] = np.fromstring(o.get("xyz", "0 0 0"), sep=" ")
        T, link = M @ T, j.find("parent").get("link")
    return T


def placement_correction(T_world_fixture, offset_mm, yaw_deg):
    """World transform: turn yaw_deg about the seat normal through the seat origin, then shift
    offset_mm (x, y) along the seat axes. From tasks.check_place (minus the mean error)."""
    n = T_world_fixture[:3, 2] / np.linalg.norm(T_world_fixture[:3, 2])
    t = np.radians(yaw_deg)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    Rz = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    o = T_world_fixture[:3, 3]
    C = np.eye(4)
    C[:3, :3] = Rz
    C[:3, 3] = o - Rz @ o + (T_world_fixture[:3, 0] * offset_mm[0] + T_world_fixture[:3, 1] * offset_mm[1]) / 1000
    return C


def place_targets(T_world_fixture, T_fixture_obj, T_tool0_obj, approach_m):
    """(pre, place, retreat) tool0 poses in world. Approach/retreat along the fixture +z."""
    place = T_world_fixture @ T_fixture_obj @ cc.inv_T(T_tool0_obj)
    up = T_world_fixture[:3, 2] * approach_m
    pre, retreat = place.copy(), place.copy()
    pre[:3, 3] += up
    retreat[:3, 3] += up
    return pre, place, retreat


def fill_pose(pose, T):
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in T[:3, 3])
    q = cc.matrix_to_quat(T[:3, :3])
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (float(v) for v in q)
    return pose


def lookup_fixture(node, world, name):
    """The seat pose. Read from camera_calibration.yaml every time, so a new fixture_match --save is used
    at once (no publish_calib restart). Falls back to tf if the file has no entry."""
    entry = (yaml.safe_load(open(cc.RESULT_PATH)) or {}).get(name)
    if entry and entry.get("parent") == world:
        return cc.make_T(cc.quat_to_matrix(*entry["rotation_xyzw"]), np.array(entry["translation"], float))
    try:
        return node.lookup(world, name, timeout_s=2.0)
    except Exception:
        raise RuntimeError(f"no '{name}' tf. Run touch_fixture.py, then restart publish_calib.launch.py")


def teach(node, args, world, tool0, tcp):
    T_world_fixture = lookup_fixture(node, world, args.fixture)
    T_world_tool0 = node.lookup_still(world, tool0)
    T_fixture_tool0 = cc.inv_T(T_world_fixture) @ T_world_tool0
    T_fixture_tcp = cc.inv_T(T_world_fixture) @ node.lookup(world, tcp)
    # Object frame := tool0 at teach time, so T_fixture_obj = T_fixture_tool0 and T_tool0_obj(teach) = I.
    data = {"fixture_frame": args.fixture, "arm": args.arm,
            "T_fixture_obj": T_to_dict(T_fixture_tool0), "T_tool0_obj_teach": T_to_dict(np.eye(4)),
            "tcp_at_teach_in_fixture_mm": [round(float(v) * 1000, 1) for v in T_fixture_tcp[:3, 3]],
            "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(GOAL_PATH, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    tilt = np.degrees(np.arccos(np.clip(-T_fixture_tool0[2, 2], -1, 1)))
    print(f"taught ({args.fixture} frame): tool0 {np.round(T_fixture_tool0[:3, 3] * 1000, 1).tolist()} mm, "
          f"{tcp} (tf) {data['tcp_at_teach_in_fixture_mm']} mm, tool axis {tilt:.1f} deg from straight down\n"
          f"saved {GOAL_PATH}")


def make_checker(args):
    """Chaewon's IK + trajectory planner (read only). Returns (model, planner) or None."""
    sys.path.insert(0, STARTER)
    try:
        from motion_planning.robot_kinematics import RobotKinematics
        from motion_planning.trajectory_planner import TrajectoryPlanner
    except Exception as error:
        print(f"  --check unavailable: cannot import motion_planning from {STARTER} ({error})")
        return None
    model = RobotKinematics(args.ik_urdf, f"{args.arm}_base", f"{args.arm}_tcp")
    return model, TrajectoryPlanner(model)


def run(node, args, world, tool0):
    import rclpy
    from geometry_msgs.msg import Pose, PoseArray, PoseStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import JointState, PointCloud2
    from std_msgs.msg import String
    from tf2_ros import StaticTransformBroadcaster

    goal = yaml.safe_load(open(GOAL_PATH))
    T_fixture_obj = dict_to_T(goal["T_fixture_obj"])
    grasp = {"T": dict_to_T(goal["T_tool0_obj_teach"]), "source": "teach (same grasp as taught)"}
    T_tool0_tcp = urdf_chain(args.ik_urdf, tool0, f"{args.arm}_tcp")
    base = f"{args.arm}_base"
    print(f"IK URDF {os.path.basename(args.ik_urdf)}: {args.arm}_tcp is "
          f"{np.round(T_tool0_tcp[:3, 3] * 1000, 1).tolist()} mm from {tool0}")

    def on_tool0_obj(msg):
        p, q = msg.pose.position, msg.pose.orientation
        grasp["T"] = cc.make_T(cc.quat_to_matrix(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z]))
        grasp["source"] = args.tool0_obj_topic
    node.create_subscription(PoseStamped, args.tool0_obj_topic, on_tool0_obj, 10)
    joints = {}
    checker = make_checker(args) if args.check else None
    auto = (AutoFlip(node, world, tool0, JAW.format(arm=args.arm), None if args.no_self_centre else T_tool0_tcp)
            if args.flip == "auto" else None)

    def on_joints(m):
        joints.update(dict(zip(m.name, m.position)))
        if auto:
            auto.on_joints(joints)
    node.create_subscription(JointState, "/joint_states", on_joints, qos_profile_sensor_data)
    if auto:
        method = (yaml.safe_load(open(cc.RESULT_PATH)).get(args.fixture or goal["fixture_frame"]) or {}).get("method")
        if method != "fixture_match":
            print(f"  auto flip OFF: {args.fixture} comes from '{method}', not fixture_match, so its +x is not "
                  "the round end. Run fixture_match.py --save, or use --flip / --no-flip")
            auto = None
        else:
            node.create_subscription(PointCloud2, args.cloud_topic, auto.on_cloud, 2)
            print(f"  auto flip ON: reading the cover direction from {args.cloud_topic} while the jaw is open. "
                  "Keep this running during the pick")

    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    status_pub = node.create_publisher(String, "/place/status", latched)
    feature_pub = node.create_publisher(String, "/place/features", latched)  # tasks.handover needs grip_3d
    feature_pub.publish(String(data="grip_3d"))
    pubs = {k: node.create_publisher(PoseStamped, f"/place/{k}_pose", latched) for k in ("pre", "target", "retreat")}
    array_pub = node.create_publisher(PoseArray, "/place/base_waypoints", latched)
    broadcaster = StaticTransformBroadcaster(node)
    print("publishing /place/base_waypoints (arm_b_base, IK TCP) and /place/*_pose (world). Ctrl-C to stop.")
    last = None
    checked = {}
    try:
        while rclpy.ok():
            T_world_fixture = lookup_fixture(node, world, args.fixture or goal["fixture_frame"])
            tool0_poses = place_targets(T_world_fixture, T_fixture_obj, grasp["T"], args.approach_m)
            flip = False
            if auto:
                T_place, flip_text = auto.place(tool0_poses[1], T_world_fixture)
                if T_place is not None:  # measured grasp: same approach/retreat offsets along the fixture +z
                    up = T_world_fixture[:3, 2] * args.approach_m
                    tool0_poses = [T_place.copy(), T_place, T_place.copy()]
                    tool0_poses[0][:3, 3] += up
                    tool0_poses[2][:3, 3] += up
                    flip = "FLIP" in flip_text
                # undecided -> teach pose, not turned (and said so)
            else:
                flip = args.flip == "on"
                flip_text = ("FLIP 180 (forced by --flip)" if flip else
                             "no flip (" + ("--no-flip" if args.flip == "off" else "auto off") + ")")
                if flip:  # cover held turned 180 deg vs. teach: turn the gripper 180 deg about its own axis
                    tool0_poses = [T @ np.diag([-1.0, -1.0, 1.0, 1.0]) for T in tool0_poses]
            if args.auto_hand:
                ho, _ = learned_hand_offset()
                if ho != args.hand_offset_mm:
                    print(f"  hand offset updated: {ho[0]:+.1f} / {ho[1]:+.1f} mm (TCP x / y)", flush=True)
                    args.hand_offset_mm = ho
            from_handover = bool(auto and auto.hand and auto.hand.get("source") == "handover")
            if args.hand_offset_mm != [0.0, 0.0] and not from_handover:  # cover sits this far (TCP x, y) from where the camera saw it
                shift = np.eye(4)
                shift[:2, 3] = -np.array(args.hand_offset_mm) / 1000
                tool0_poses = [T @ shift for T in tool0_poses]
            if args.lower_mm:  # release lower than taught (deeper grasp = cover bottom sits higher in the hand)
                tool0_poses = [T.copy() for T in tool0_poses]
                tool0_poses[1][:3, 3] -= T_world_fixture[:3, 2] * args.lower_mm / 1000
            if from_handover and auto.raise_m:
                tool0_poses = [T.copy() for T in tool0_poses]
                tool0_poses[1][:3, 3] += T_world_fixture[:3, 2] * auto.raise_m
            if args.offset_mm != [0.0, 0.0] or args.yaw_offset_deg:  # measured, repeatable placement error
                tool0_poses = [placement_correction(T_world_fixture, args.offset_mm, args.yaw_offset_deg) @ T
                               for T in tool0_poses]
            tcp_world = [T @ T_tool0_tcp for T in tool0_poses]
            if auto and "measured grasp" in flip_text:  # for tasks.check_place: the place TCP and corrections used
                rec = {"tcp_world": np.round(tcp_world[1], 6).tolist(), "flip": bool(flip),
                       "offset_mm": [float(v) for v in args.offset_mm],
                       "hand_offset_mm": [0.0, 0.0] if from_handover else [float(v) for v in args.hand_offset_mm],
                       "yaw_offset_deg": float(args.yaw_offset_deg), "handover": from_handover,
                       "seat_mm": np.round(T_world_fixture[:3, 3] * 1000, 1).tolist(), "text": flip_text}
                if rec != checked.get("last_place"):
                    checked["last_place"] = rec
                    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_place.yaml"), "w") as fh:
                        yaml.safe_dump(rec, fh, sort_keys=False)
            T_base_world = node.lookup(base, world)
            tcp_base = [T_base_world @ T for T in tcp_world]
            stamp = node.get_clock().now().to_msg()
            for key, T in zip(("pre", "target", "retreat"), tcp_world):
                msg = PoseStamped()
                msg.header.frame_id, msg.header.stamp = world, stamp
                fill_pose(msg.pose, T)
                pubs[key].publish(msg)
            arr = PoseArray()
            arr.header.frame_id, arr.header.stamp = base, stamp
            arr.poses = [fill_pose(Pose(), T) for T in tcp_base]
            array_pub.publish(arr)
            from geometry_msgs.msg import TransformStamped
            tfs = []
            for key, T in zip(("pre", "target", "retreat"), tcp_world):
                t = TransformStamped()
                t.header.frame_id, t.header.stamp, t.child_frame_id = world, stamp, f"place_{key}"
                t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in T[:3, 3])
                q = cc.matrix_to_quat(T[:3, :3])
                t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = (float(v) for v in q)
                tfs.append(t)
            broadcaster.sendTransform(tfs)
            seat = np.round(T_world_fixture[:3, 3] * 1000, 1).tolist()
            status_pub.publish(String(data=f"seat (world) x {seat[0]} y {seat[1]} mm | {flip_text}"))
            summary = (grasp["source"] + (" + FLIP 180" if flip else ""), tuple(np.round(tcp_world[1][:3, 3] * 1000, 1)))
            key = flip_text.split(";")[0] if flip_text.startswith("UNDECIDED") else flip_text
            if key != checked.get("flip_text"):
                checked["flip_text"] = key
                print(f"  place: {flip_text}")
            if summary != last:
                if summary[0] != (last or (None,))[0] or not checked.get("printed"):
                    print(f"  grasp offset from {grasp['source']}; place TCP (world) {list(summary[1])} mm")
                    checked["printed"] = True
                done = True
                if checker:
                    model, planner = checker
                    missing = [n for n in model.names if n not in joints]
                    if missing:
                        done = False  # joint states not in yet: try again next second
                        waited = checked.get("waited", 0) + 1
                        checked["waited"] = waited
                        if waited == 5:
                            print(f"  check: still no /joint_states for {missing[:3]}... "
                                  f"(got {sorted(joints)[:6]}); is model.launch.py running?")
                    else:
                        try:
                            q0 = np.array([joints[n] for n in model.names])
                            plan = planner.plan(q0, tcp_base)
                            print(f"  IK + trajectory OK: {plan.time[-1]:.1f} s, "
                                  f"place joints (deg) {np.round(np.degrees(plan.q[np.flatnonzero(plan.stage == 1)[-1]]), 1).tolist()}"
                                  "  (read only; not collision checked)")
                        except Exception as error:
                            print(f"  check FAILED: {error}")
                if done:
                    last = summary
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["teach", "run"])
    parser.add_argument("--arm", default="arm_b")
    parser.add_argument("--fixture", default="place_fixture")
    parser.add_argument("--approach-m", type=float, default=0.10)
    parser.add_argument("--hand-offset-mm", type=float, nargs=2, default=None, metavar=("BX", "BY"),
                        help="fixed cover offset in the hand, TCP x (jaw axis) / y, mm; follows flips. Default: learned "
                             "automatically from the last tasks.check_place measurements")
    parser.add_argument("--offset-mm", type=float, nargs=2, default=[0.0, 0.0], metavar=("DX", "DY"),
                        help="shift the place along the seat x (round end) / y axes, mm (from tasks.check_place)")
    parser.add_argument("--yaw-offset-deg", type=float, default=0.0,
                        help="turn the place about the seat normal, deg (from tasks.check_place)")
    parser.add_argument("--lower-mm", type=float, default=11.0,
                        help="release this much lower than taught, along the seat normal (0-10 mm)")
    parser.add_argument("--ik-urdf", default=os.path.join(STARTER, "urdf", "cell_robotiq.urdf"),
                        help="URDF the IK uses; defines which arm_b_tcp the waypoints are for")
    parser.add_argument("--tool0-obj-topic", default="/grasp/tool0_obj")
    parser.add_argument("--flip", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
                        help="default auto: decide from the cover direction seen before the pick. "
                             "--flip = always turn the place 180 deg about the tool axis")
    parser.add_argument("--no-self-centre", action="store_true",
                        help="use where the camera saw the cover along the jaw axis, not the jaw centre")
    parser.add_argument("--no-flip", dest="flip", action="store_const", const="off", help="never turn")
    parser.add_argument("--cloud-topic", default="/grasp/object_cloud", help="SAM3 cover points (auto flip)")
    parser.add_argument("--check", action="store_true", help="solve IK + plan with motion_planning (read only)")
    args = parser.parse_args()
    if not 0 <= args.lower_mm <= 12:
        parser.error("--lower-mm must be 0-12 (more pushes the cover into the pins: no force control)")
    if max(abs(v) for v in args.offset_mm) > 15 or abs(args.yaw_offset_deg) > 10:
        parser.error("--offset-mm up to 15 mm and --yaw-offset-deg up to 10 deg: a bigger error is a wrong match, not an offset")
    args.auto_hand = args.hand_offset_mm is None
    if args.auto_hand:
        args.hand_offset_mm, n = learned_hand_offset()
        print(f"  hand offset: AUTO, {args.hand_offset_mm[0]:+.1f} / {args.hand_offset_mm[1]:+.1f} mm (TCP x / y) from the "
              f"last {n} check_place runs; updates after every check_place")
    elif max(abs(v) for v in args.hand_offset_mm) > 15:
        parser.error("--hand-offset-mm up to 15 mm")
    else:
        print(f"  hand offset: FIXED, cover {args.hand_offset_mm[0]:+.1f} mm along TCP x, {args.hand_offset_mm[1]:+.1f} mm along TCP y")
    if args.offset_mm != [0.0, 0.0] or args.yaw_offset_deg:
        print(f"  placement correction: {args.offset_mm[0]:+.1f} mm x, {args.offset_mm[1]:+.1f} mm y, "
              f"{args.yaw_offset_deg:+.1f} deg (seat frame)")
    if args.lower_mm:
        print(f"  releasing {args.lower_mm:.1f} mm lower than taught (--lower-mm)")
    config = cc.load_config()
    world = config["world_frame"]
    tool0, tcp = f"{args.arm}_tool0", config["tcp_frame"].format(arm=args.arm)
    node = cc.make_camera_node([], f"place_planner_{args.mode}")
    try:
        if args.mode == "teach":
            teach(node, args, world, tool0, tcp)
        else:
            run(node, args, world, tool0)
    finally:
        cc.shutdown(node)


if __name__ == "__main__":
    main()
