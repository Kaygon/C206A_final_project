# Camera calibration

Connects the three ZED cameras to the robot's tf tree:

| Result | Parent → child | Script |
|---|---|---|
| Overview camera | `world` → `overview_camera_camera_link` | `calib_overview_touch.py` |
| Wrist camera A | `arm_a_tcp` → `arm_a_wrist_camera_camera_link` | `calib_wrist_handeye.py --arm arm_a` |
| Wrist camera B | `arm_b_tcp` → `arm_b_wrist_camera_camera_link` | `calib_wrist_handeye.py --arm arm_b` |

Results go to `camera_calibration.yaml`; `publish_calib.launch.py` publishes them as static tf.
The scripts only read tf and images. They never move the arms: jog the arms yourself.

## Before you start

1. Print `print_table_markers.pdf` (2 pages) and `print_wrist_board.pdf` at **100% / Actual size**.
   Check the 100 mm ruler line. Glue the wrist board flat onto foam board.
2. Measure the wrist board markers and gap with calipers; put the numbers in `calib_config.yaml`.
3. Check where `arm_a_tcp` is (RViz, or `ros2 run tf2_ros tf2_echo world arm_a_tcp` while touching
   something). If it is not at the closed-finger tip, set `tcp_tip_offset_m`.
4. The ZED driver must not publish its own `odom -> <camera>_camera_link` tf, or our static tf
   will give `camera_link` two parents. Check with `ros2 run tf2_tools view_frames`. If you see
   `odom` above a camera, add to `cameras.yaml` under `ros__parameters`:
   ```yaml
       pos_tracking:
         publish_tf: false
         publish_map_tf: false
   ```
5. Check OpenCV has ArUco: `python3 -c "import cv2; print(cv2.__version__, hasattr(cv2, 'aruco'))"`

Every terminal: `source ~/robot_starter_bimanual/setup.bash`, and keep `cameras.launch.py` and
`model.launch.py` running.

## 1. Overview camera (touch corners)

Tape the 4 table markers flat, spread over the workspace, all visible to the overview camera.

```bash
python3 calibration/calib_overview_touch.py --arm arm_a
```
- Move both arms out of view, press Enter (captures marker corners).
- Jog the tip onto a corner (corner numbers are printed on the sheet), type `0 2` (marker 0, corner 2).
  Add ` b` to record with arm_b. Hold the arm still: moving arms are rejected.
- 12-16 points over all four markers, both arms if they reach. `s` to solve.
- Good result: RMS < 2 mm. Re-touch any flagged point (`u` removes the last one).
- `v 1 3` checks a corner without adding it (touch a point you did not use).

## 2. Wrist cameras (hand-eye)

Tape the wrist board flat where the arm can look at it.

```bash
python3 calibration/calib_wrist_handeye.py --arm arm_a
```
- 12-20 poses, board fully in view, **tilt the camera differently each time** (±20-30°, about
  different axes, and from different sides). Enter records a pose.
- `s` solves. Good result: board spread < 3 mm. Repeat for `--arm arm_b`.

## 3. Publish and check

```bash
ros2 launch ./calibration/publish_calib.launch.py
python3 calibration/check_calib.py
ros2 run rqt_image_view rqt_image_view /calib_check/overview_camera
```
The yellow dots for `arm_a_tcp` / `arm_b_tcp` should sit on the real tips in every camera.

Re-run the overview calibration whenever the overview camera is bumped.
`generate_markers.py` regenerates the PDFs from `calib_config.yaml`.
