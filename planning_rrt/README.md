# planning_rrt: collision-free joint paths for arm B

Plans, checks and previews a trajectory. **Nothing in this folder sends a
command to an arm or a gripper.** There is no execution script (Phase 4 is
not written).

**None of this code has been run.** It was written without executing any
command, as instructed. Expect a few bugs on the first run; the tests in
step 1 are there to find them before anything else is trusted.

## Files

| File | What it does |
|---|---|
| `obstacles.yaml` | The obstacle list. Every entry is still marked `UNMEASURED`. |
| `scene.py` | Decides if one arm B configuration is free. Imports the team's `SphereCollisionChecker` and `SphereCover` for the arm, gripper and camera spheres. |
| `mesh.py` | Points on mesh and box surfaces, for the few pairs where spheres are too coarse. |
| `diagnose.py` | The `--diagnose` report: sphere and mesh distance side by side, model facts. |
| `time_check.py` | Timing only: `python3 -m planning_rrt.time_check` (no robot, no ROS). Prints time per configuration test, planning time for a fixed start and goal, and the cost of the independent check (estimate; `--full-check` runs it whole). |
| `rrt.py` | RRT-Connect and path shortening. Numpy only. |
| `timing.py` | Turns a path into a timed curve (stop at each waypoint). |
| `planner.py` | `plan()`: start + goal + obstacles -> `Plan`. `save_plan()` / `load_plan()`. Imports the team's `RobotKinematics` and `MotionLimits`. |
| `live.py` | Reads `/joint_states` and one `PoseArray`. Subscriptions only. |
| `plan_cli.py` | Command line for the planner. |
| `check_trajectory.py` | Independent re-check of a saved plan. Shares no code with the planner or with the team's collision code. |
| `preview.py` | Replays a plan in RViz2 as `MarkerArray` topics. |
| `preview.rviz` | RViz2 config for those topics. |
| `tests/test_known_answers.py` | Tests with known answers. |
| `plans/` | Created on first save. `*.npz` is already in `.gitignore`. |

## Commands, in order

Every terminal: `source ~/robot_starter_bimanual/setup.bash` and
`cd ~/robot_starter_bimanual`. All commands are run from the repository
root with `python3 -m`.

### 1. Tests (no ROS node needed, nothing running)

```bash
python3 -m unittest planning_rrt.tests.test_known_answers -v
```

Should print 12 tests and `OK`:
- `RrtTest` (4): free path is the straight line; a path is found through
  the hole in a wall; a closed wall gives no path; an edge through the
  wall is refused.
- `TimingTest` (1), `GeometryTest` (1).
- `CellTest` (6): real URDF. Free path; goal given as a pose; goal in
  collision refused; start in collision refused; goal outside limits
  refused; the independent checker passes the plan and fails it when a box
  is put on the path or the arm is not at the start.

If it prints `skipped` for `CellTest`, read the reason: either PyKDL is
not importable (setup.bash not sourced) or no free start was found. Slow
is normal: `CellTest` may take a few minutes.

### 2. What does the planner think of the cell right now?

Needs `ros2 launch ./model.launch.py` running (for `/joint_states`).

```bash
python3 -m planning_rrt.plan_cli --diagnose --save-state /tmp/state.json
```

Without the robot, for one arm B pose (arm A is then made up):

```bash
python3 -m planning_rrt.plan_cli --diagnose --joints-deg -40.9 -33.6 -88.9 -28.9 68.4 -161.5
```

Add `--state-json /tmp/state.json` to use a saved real cell state with
that arm B pose. The first run reads the meshes and may take some seconds.

It prints four parts:

- `--- pairs ---`: one block per pair that the spheres call too close, and
  always the pairs of `MESH_PAIRS`. Columns in mm: `spheres` (whole link),
  `mesh` (surface points against the collision shape), `visual` (against
  the visual mesh, fixed mesh links only), `overshoot` (mesh - spheres),
  and the value the planner uses with its verdict. Then the closest
  sphere: radius and centre in the link frame.
- `--- allowed parts ---`: the cylinder around joint 1 that is allowed
  near `arm_b_base_link` must clear the base (`valid`).
- `--- model facts ---`: mesh sizes with URDF scale (a unit error would
  show here), and how far the arm B base origin is from the mount mesh.
- `--- verdict ---`: `DIAGNOSE: this state is free`, or
  `TOO CLOSE: a / b: N mm` lines. This is what the planner decides.

Mesh distances are on the safe side: the true value is at most 6 mm
larger. They are cut off above about 50 mm.

How to read it:

- `overshoot` is what the spheres add. `visual - mesh` for
  `mount_base_link` is what the convex hull of the mount adds. If that is
  several centimetres and the visual mesh matches the real stand, put
  `'mount_base_link'` in `VISUAL_LINKS` in `scene.py`.
- If the arm base origin is some millimetres away from the mount visual
  mesh, the model has a gap there (a plate that is not drawn). If it is
  0, the plate is either part of the mount mesh or missing: compare the
  mount mesh size with the real stand.
- A `TOO CLOSE` pair whose real parts are clearly apart is a model
  problem. Tell me the pair. `ignore_link_pairs` in `obstacles.yaml` is a
  last resort, never for a real near-contact.

### 3. Plan

One of:

```bash
python3 -m planning_rrt.plan_cli --goal-joints-deg J0 J1 J2 J3 J4 J5
python3 -m planning_rrt.plan_cli --goal-pose X Y Z QX QY QZ QW
python3 -m planning_rrt.plan_cli --goal-topic /place/base_waypoints --enable held_part
```

- `--goal-pose` is `arm_b_tcp` in `arm_b_base`.
- `--goal-topic` takes pose 0 (the pre pose) of the team's `PoseArray`;
  `--goal-index` picks another. It works for `/grasp/base_waypoints` too.
- `--enable held_part` adds the box around the part in the gripper.
- `--jaw 0 1` checks every configuration with the jaw closed and open.
  Default: the measured jaw value.
- Offline: `--state-json /tmp/state.json` instead of ROS.

Should print the goal joints, `PLAN OK: N waypoints, ...`, the waypoints,
the planner's slack, `PREVIEW ONLY, UNMEASURED obstacles: ...`, the saved
file with its sha256, and `Nothing was sent to the robot.`

Failures print `NO PLAN (Reason): ...` with the reason: `StartInCollision`,
`GoalInCollision`, `GoalUnreachable` or `NoPathFound`.

### 4. Independent re-check

```bash
python3 -m planning_rrt.check_trajectory planning_rrt/plans/plan_XXXX.npz --live
```

Repeat any `--enable` names used when planning. Should print one line per
check, `[PASS]`, `[FAIL]` or `[SKIP]`, then
`SAFETY MARGIN: N mm to the surroundings, N mm arm B to itself`, then
`RESULT:`.

- `RESULT: PASS` needs every line to pass.
- While obstacles are `UNMEASURED` the best possible result is
  `RESULT: INCOMPLETE`. That is intended.
- Without `--live` (or `--current-json FILE`) the start is not compared
  and the result is also `INCOMPLETE`.
- Exit code: 0 PASS, 1 FAIL, 2 INCOMPLETE.

### 5. Preview

```bash
python3 -m planning_rrt.preview planning_rrt/plans/plan_XXXX.npz
rviz2 -d planning_rrt/preview.rviz        # on the screen that has a display
```

Arm B (cyan) replays the trajectory at the real execution speed and
loops. Arm A is grey. Unmeasured obstacles are orange, measured ones grey,
shapes carried by arm B green (orange while unmeasured). The tool path is
a yellow line with red waypoints. A white label shows `PREVIEW ONLY`.
`--speed 3` plays three times faster.

The preview publishes only on `/planning_rrt/preview/robot`,
`/planning_rrt/preview/obstacles` and `/planning_rrt/preview/path`. It has
no publisher on `/joint_states` or `/tf` and no subscription. In the RViz
config the real `RobotModel` display is present but switched off.

## Simulation mode (no live cell)

For planning while the real cell changes. Nothing live is read.

```bash
# once: copy /tmp/state.json, the calibration and obstacles.yaml
python3 -m planning_rrt.sim snapshot NAME      # -> ~/rrt_data/sim/NAME/

python3 -m planning_rrt.plan_cli --sim ~/rrt_data/sim/NAME \
    --start-joints-deg ... --goal-joints-deg ... \
    [--engine-pose X Y YAW_DEG] [--extra-obstacles FILE]
python3 -m planning_rrt.check_trajectory PLAN.npz --sim ~/rrt_data/sim/NAME \
    [--engine-pose X Y YAW_DEG] [--extra-obstacles FILE]
python3 -m planning_rrt.preview PLAN.npz --sim ~/rrt_data/sim/NAME
```

- `--sim DIR` reads the state, the calibration and the obstacle list
  from the snapshot. `--goal-topic`, `--state-json`, `--save-state`,
  `--live` and `--current-json` are refused.
- `--engine-pose X Y YAW_DEG` (with `--sim` only) puts `place_fixture`
  at world X, Y with its +x axis (round end of the D) at YAW from world
  +x. The height comes from the snapshot; the frame is made flat.
- `--extra-obstacles FILE` adds a second obstacle file (for example
  `obstacles_test.yaml`, a wall that does not exist). It works with and
  without `--sim`. Repeat it, and `--engine-pose`, when checking.
- A sim plan is saved in `DIR/plans/` and carries a SIM mark. The check
  prints `[SKIP] live cell, not a simulation`, so its best result is
  `RESULT: INCOMPLETE`, never `PASS`. It fails if the snapshot or the
  engine pose differ from the ones used for planning. The preview reads
  the engine pose from the plan file.
- The URDF and the meshes are still read from the repository. The check
  fails if the URDF changed since planning.

### Sim demo: carry the cover from "lifted" to pre-place

```bash
python3 -m planning_rrt.sim_demo --sim ~/rrt_data/sim/NAME \
    --cover X Y YAW_DEG [--engine-pose X Y YAW_DEG] \
    [--foam-auto | --extra-obstacles planning_rrt/obstacles_foam.yaml]
```

One command: poses, obstacles, plan, independent check, saved SIM plan.

- Start: the lifted pose above the cover at world X, Y (YAW = direction
  of its long axis). Rebuilt like the team's grasp code: tool straight
  down, jaw across the cover width, tool point 18.5 mm above the mat
  (`place_goal.yaml`), then a 100 mm lift. The joints are the IK
  solution closest to the snapshot's arm B joints. SAM3 is not run, so
  this is not the team's exact pose.
- Goal: pre-place, 100 mm above the seat, same formula as
  `place_planner.place_targets`. `place_goal.yaml` is read from the
  repository (it is not in the snapshot); the cover is held as taught.
- `held_part` is always on; the jaw is set to `--jaw` (0.86).
- `--table-z` (0.079) is the mat top used for the grasp height and for
  the foam block. It does not change `table_top` in the obstacle list.
- `--foam-auto` adds the foam block (65 x 251 x 325 mm, standing) on
  the mat half way between the two tool points, wide face across the
  line. `obstacles_foam.yaml` is the manual version (edit its xyz).
- The plan goes to `SNAPSHOT/plans/demo_*.npz`. To re-check it later
  use `check_trajectory PLAN --sim DIR --enable held_part
  --obstacles-from-plan` (the auto foam block is only in the plan).

## How the output fits the team's controller

The `.npz` has the team's keys (`time`, `q`, `tcp`, `stage`, `joint_names`,
`state_names`, `state_values`, `urdf_sha256`, `created_unix`, `base`,
`tip`, `motion_limits`) plus `waypoints`, `durations`, `segment`, `jaws`,
`margin`, the obstacle list and the ignored pairs.

`time` is at the planning caps, as in the team's files; execution runs at
`time / speed_scale`. For a later executor:

```python
plan, digest = planning_rrt.planner.load_plan(path)
curve, duration = plan.curve()     # curve(t) -> six joint angles (rad)
# controller = RemainingController(node, cfg, plan.state)
# controller.move(curve, duration)   <- Phase 4, not written
```

`tasks.grasp_executor.load_plan` and `RemainingPlan` will refuse this file
(they require the grasp stages 0, 1, 2). That is fine; they are not meant
to load it.

## What you must measure

Put the numbers in `obstacles.yaml`, then delete the `UNMEASURED` line of
that entry.

| Entry | Measure | Frame |
|---|---|---|
| `table_top` | Height of the real work surface, and its extent in x and y. | `world`: origin and axes of the URDF cell (`ros2 run tf2_ros tf2_echo world arm_b_tcp` while touching the table gives z). |
| `engine_fixture` | Length, width, height of the engine/fixture, and where its box centre is relative to the hole plane. | `place_fixture` (origin on the hole plane, z up). |
| `overview_camera_body` | Outer size of the camera with its connector. | `overview_camera_camera_link`. |
| `overview_camera_mount` | Every bar or post of the mount: centre, size, rotation. Add more box entries if needed. | `world`. |
| `shelving` | Position, size, rotation of each shelf block. **Currently disabled**, see below. | `world`. |
| `held_part` | Size of the cover and where its centre sits when gripped. | `arm_b_tcp` (z points out of the gripper). |
| `arm_b_camera_body`, `arm_a_camera_body` | Real camera body size including connector. | `arm_x_wrist_camera_camera_center` (y joins the two lenses). |
| `arm_b_camera_bracket`, `arm_a_camera_bracket` | Bracket outline; also where the GMSL cable runs. | `arm_x_tool0` (flange; z along the tool axis). |

Also to check on the real arm: is there an adapter plate between the
flange and the 2F-85? The URDF has none.

## Assumptions I made

1. **Arm B moves, arm A is frozen** at the pose it has in the state used
   for planning. Both jaws stay at their state values unless `--jaw` is
   given.
2. **Shelving is disabled.** You asked for a safe-side placeholder. I do
   not know where the shelving is, so any position would be a guess that
   protects nothing. The entry exists, is marked `UNMEASURED`, and is off.
3. **All other placeholder sizes are guesses**, made large. The ZED X Mini
   width (about 94 mm) is from memory.
4. **Margins:** 20 mm between arm B's spheres and everything else. 0 mm
   (no overlap) between two parts of arm B, because neighbouring wrist
   links are physically close and a larger value would probably refuse
   every pose. The independent check requires 10 mm measured on the
   meshes.
5. **Pairs never checked** follow the team's rule: same rigid body,
   directly joined links, and the fingers of one gripper. So the shoulder
   link is not checked against the cell frame or mount, and the gripper is
   not checked against the wrist link it is bolted to.
   **Two real near-contacts are measured on the mesh** when the spheres
   say too close (`MESH_PAIRS` in `scene.py`): the upper arm against
   `mount_base_link` and against `arm_b_base_link`. The 20 mm margin is
   unchanged and nothing is ignored. Against `arm_b_base_link` only, the
   part of the upper arm within 110 mm of the joint 1 axis is allowed
   (`ALLOWED`): joint 1 is rigidly fixed beside the base, so that
   clearance is a design constant. The 110 mm is my guess of the cap
   size; `--diagnose` says if it is valid. These rules are not stored in
   the saved plan.
   **Mesh cache:** the upper arm only moves with joints 0 and 1, so its
   mesh distance is computed once per cell of those two joints: the
   value at the cell centre, lowered by the most the link can move
   inside the cell. Two levels: 0.02 rad cells (cached value at most
   about 32 mm below the direct one), used when the result is still
   above the margin; otherwise 0.002 rad cells (at most about 3 mm
   below). Never above the direct value. `--diagnose` prints the exact
   figures. `Scene(cache_steps=())` switches it off.
   **Distance field:** a 5 mm grid around the mount and the base tells
   which arm points cannot be the closest; the exact search runs on the
   others only. It does not change any value.
   **Files:** both are stored under `planning_rrt/cache/`, keyed by a
   hash of the URDF, the mesh files, the sampled points and the
   parameters. A file with another key is never read. Deleting the
   folder is always safe.
6. **Fixed URDF boxes are exact boxes**, not spheres (table plate, frame
   posts, fence walls, arm A's camera). Sphere covers of such large flat
   boxes would stick out about 10 cm.
7. **The trajectory stops at every waypoint.** Each straight joint segment
   is run rest to rest with the team's `3u^2 - 2u^3` curve. This is slower
   than a blended path, but the arm follows exactly the segments that were
   checked.
8. **Speed** is the team's `MotionLimits` default: 0.15 rad/s and
   0.30 rad/s^2 for planning, executed at half speed.
9. **Random samples** stay within start/goal +- 1 rad per joint (and the
   URDF limits), because the wrist joints allow +-359 degrees.
10. **Goal pose:** IK is the team's KDL solver, started from the current
    joints and 40 random seeds; the free solution closest to the start is
    used.
11. **Edge test step** is 0.005 rad per joint. With my rough estimate of
    the lever arms this moves any point of the arm less than about 15 mm
    between two tested configurations, under the 20 mm margin. This is an
    estimate, not a proof.
12. **`place_fixture` and `overview_camera_camera_link`** are read from
    `calibration/camera_calibration.yaml` each time. If the fixture is
    re-matched, plans made before are stale.
13. The planner is for **free-space moves** (to a pre-grasp or pre-place
    pose). The final approach into contact stays with the team's straight
    Cartesian segments. With `held_part` enabled, a start where the part
    still rests on the table or fixture is refused as a collision.

## Not verified

- **Nothing was executed**: no test, no import, no plan, no RViz.
- `mesh.py`, `diagnose.py` and the mesh pairs in `scene.py` were also
  written without running anything. Mesh pairs make each configuration
  test slower; by how much is not measured.
- `cell_padding` is the gantry modelled with 127 mm posts and rails, a
  305 mm centre beam and a closed lid. The real profile size is not in
  the URDF: measure it.
- The hanging cable sleeve is not modelled.
- `check_trajectory.py` now builds each hull from the STL corners and
  uses 12 bounding balls per shape; `--old-method` runs the first
  version. The corner hull can be up to about 2.6 mm larger than the old
  one at a corner (the old one was built from thinned points), so it is
  the same or stricter. It measures the upper arm against the mount
  hull and the arm base on its own; if it fails there while the planner
  passes, tell me the line.
- The cache, the distance field and the new tests were written without
  running anything.
- `preview.rviz` was written by hand and never opened in RViz2.
- Whether the sphere model flags false self-collisions at normal poses
  (step 2 shows this).
- Planning time. One configuration test is several numpy operations; a
  plan may take from seconds to a few minutes. `--max-iter` limits it.
- The independent checker's run time and its behaviour on the real
  meshes. At sharp mesh corners it can report up to about 40 % less
  distance than the truth (it errs on the safe side); its point spacing
  is 6 mm, so it can miss contact shallower than that.
- Whether marker meshes load in RViz2 from the URDF's `file://` paths
  (the team's previews use the same paths).
- Everything from the Phase 1 report still stands: the arm-to-arm base
  transform is CAD only; the arm B wrist camera differs by 12 mm between
  the URDF and the stored hand-eye result; the gripper values in
  `config.yaml` were not looked at.
- `NoPathFound` means the search budget ran out. It does not prove that
  no path exists.
- A sampled check is not a continuous guarantee, and software checks are
  not a safety function. The emergency stop remains the safety function.
