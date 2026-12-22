# Robot starter (two arms)

This Jetson Thor is connected to:

| Device | How it is connected | Name in `config.yaml` | Address |
|---|---|---|---|
| Robot arm (Standard Bots RO1) | Network | `arm_a` | `10.20.2.21` |
| Robot arm (Standard Bots RO1) | Network | `arm_b` | `10.20.2.22` |
| ZED X Mini camera on the wrist of `arm_b` | GMSL cable, port 1 | `arm_b_wrist_camera` | serial `58362806` |
| ZED X Mini camera on the wrist of `arm_a` | GMSL cable, port 2 | `arm_a_wrist_camera` | serial `50618430` |
| ZED X Mini camera behind the arms, looking over the table | GMSL cable, port 3 | `overview_camera` | serial `51982741` |

Everything in this folder reads its settings from `config.yaml`.

## What is in this folder

| Folder / file | What it is |
|---|---|
| `cameras.launch.py`, `model.launch.py`, `joint_states.py`, `setup.bash`, `cyclonedds.xml` | bring-up: cameras, robot model + `/joint_states`, ROS settings |
| `urdf/cell_robotiq.urdf` | the one robot/cell model (meshes in `urdf/meshes`) |
| `calibration/` | camera and seat calibration tools and their results (`camera_calibration.yaml`, `home_pose.yaml`, `place_goal.yaml`), `place_planner.py`, `live_view.py` |
| `perception/grasp_oop_documented/` | SAM3 live grasp (`sam3_live_grasp.py`) and the grasp transformer |
| `perception/plate_tracker.py`, `plate_geometry.py`, `jaw_centre.py` | cover tracking for the handover, where the wrist camera sees the middle of the jaw |
| `tasks/` | what you run: `handover`, `pick_and_place`, `home_pose`, `run_home`, `check_place`, `look_at_cover`, `open_gripper`; the rest are their helpers |
| `control/`, `motion_planning/` | arm streaming/controllers, kinematics, trajectory planning, preview |
| `scouting/` | Chaewon's scanned environment, used by the handover to remove the background |
| `tests/` | offline tests: `PYTHONPATH=. python3 -m unittest discover -s tests` |

Old experiments (RRT planner, inspection/scouting workflows, early SAM3 scripts, backups, eval images)
were removed on 2026-12-18. They are still in git history: `git log --diff-filter=D --name-only`.

## Control boxes

Each arm is driven by its own control box. The box's IP address is the arm's address.

| Arm | Control box | IP address | Web page |
|---|---|---|---|
| `arm_a` | `cb2318` | `10.20.2.21` | `http://10.20.2.21:3000` |
| `arm_b` | `cb2398` | `10.20.2.22` | `http://10.20.2.22:3000` |

Each arm carries a Robotiq 2F-85 gripper, wired to its control box.

The Thor is at `10.20.2.10` on the same network.

## Before you start

- Keep the emergency stop within reach whenever the arms can move.
- Keep people and loose objects out of both arms' reach.
- The two arms can reach each other. Check the path is clear before moving them.

## Every new terminal

```bash
source ~/robot_starter_bimanual/setup.bash
```

## 1. Start the cameras

```bash
cd ~/robot_starter_bimanual
ros2 launch ./cameras.launch.py
```

Leave this terminal running. The cameras start 5 seconds apart. Check the images are arriving from a
second terminal:

```bash
ros2 topic hz /overview_camera/zed_node/rgb/color/rect/image
```

It should report about 30 Hz. Camera settings (resolution, frame rate, depth) are in `cameras.yaml`.
Depth is off; set `depth_mode` to `'NEURAL_LIGHT'` to turn it on.

To add a camera, plug it in, reboot the Thor, and add it under `cameras` in `config.yaml` with its
serial number (`ZED_Explorer --all` prints it).

## 2. Read the arms

```bash
ros2 topic list
```

Each arm's topics start with its `bot_id` from `config.yaml`. Print the joint angles of `arm_a`:

```bash
ros2 topic echo /bot_0sapi_ADDtGJ78osZjo1a8mboR/ro1/hardware/joint_state
```

Angles are in radians. Joints are numbered 0 (base) to 5 (wrist).

## 3. Start the model of the cell

`urdf/cell_robotiq.urdf` describes the frame of the cell, the mount, both arms, both Robotiq 2F-85
grippers and both wrist cameras, with their meshes in `urdf/meshes`. It is the only model; the older
`cell*.urdf` files were removed (see git history).

```bash
cd ~/robot_starter_bimanual
ros2 launch ./model.launch.py
```

Leave this terminal running. It publishes the URDF on `/robot_description`, both arms' joint angles and gripper
positions on `/joint_states`, and the position of every arm link on `/tf`. Print where the tip of `arm_a` is,
measured from the `world` frame:

```bash
ros2 run tf2_ros tf2_echo world arm_a_tcp
```

Each wrist camera is in the model too, so its images can be placed relative to the arm. Print where
the left lens of the camera on `arm_a` is, measured from the last link of that arm:

```bash
ros2 run tf2_ros tf2_echo arm_a_arm_end_link arm_a_wrist_camera_left_camera_frame_optical
```

`arm_a_wrist_camera_left_camera_frame_optical` is the frame the camera's images are in: z points out
of the lens, x to the right of the image, y down. The camera's position on the arm is the designed
position of its bracket, not a measurement of this cell, so expect it to be off by a few millimetres.
The overview camera is not in the model.

To see the model, run `rviz2` on the Thor's screen, set Fixed Frame to `world`, and add a RobotModel
display with Description Topic `/robot_description`. The gripper jaws in the model open and close with
the real ones.

## 4. Move the arms

With the cameras running, in another terminal:

```bash
python3 ~/robot_starter_bimanual/arms_node.py
```

The node prints each camera's frame rate and each arm's joint angles every 2 seconds. As soon as it
has an image from every camera it moves one joint of both arms a few degrees and partly closes both
grippers at the same time, moves them back, and keeps printing. Press Ctrl-C to stop.

Which joint and how far are set in `config.yaml` (`moved_joint`, `offset_rad`, `ramp_s`). 0.05 rad is
about 3 degrees. Start small.

`gripper_offset` in `config.yaml` is how far the grippers move. Gripper positions are fractions of
the jaw travel: 0 is closed, 1 is fully open, and the full travel is 38 mm. `-0.2` closes each
gripper by about 8 mm from wherever it is. Keep fingers and loose objects out of the jaws.

`on_image` in `arms_node.py` is called for every camera frame, and `fraction_at` decides where the arms
should be at each moment. Those are the two places to start changing things. Each gripper is sent one
position when the arms start moving out and its start position again when they start moving back. If
either arm stops following its target, the node stops both.

## If something does not work

**A camera does not start, or `No ZED detected`.** A camera is only detected when it is plugged in
before the Thor boots. Reboot.

**A camera stops sending images, or the camera launch prints `Cannot create camera provider`.** Stop
the camera launch with Ctrl-C, restart the Thor's camera services, and start the launch again:

```bash
sudo systemctl restart nvargus-daemon zed_x_daemon
```

**Only one copy of the camera launch can run.** If a camera start hangs, check for an old one still
running with `ps -e | grep -E "ros2|zed_node"` and stop it first.

**`ros2 topic list` shows no arm topics, or the node prints `no joint state from the arm yet` forever.**
This terminal has not sourced `setup.bash`, or the arm is off. Check the arm answers:

```bash
curl http://10.20.2.21:3000/api/v1/status/health
```

The arms get their addresses automatically and they can change. If an arm has a new address, update
`url` in `config.yaml` and the matching `Peer Address` in `cyclonedds.xml`.

**`arms_node.py` prints `no image yet` forever.** The cameras are not running, or this terminal has
not sourced `setup.bash`.

**The arms do not move and the node prints an error about `external-control`.** Open the arm's web
page at `http://10.20.2.21:3000` or `http://10.20.2.22:3000` (from the Thor) or use its tablet,
clear any error shown there, and check the brakes are released.
