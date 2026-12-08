# Grasp planner OOP refactor

Python 3.10+, NumPy, OpenCV, Matplotlib. No ROS or robot commands.
Run from the perception directory in the existing SAM3 environment.

`python grasp_pipeline.py --input cloud_results/latest_cloud.npz --output cloud_results/oop`

Individual entry points: `python generate_pca.py`, `python grasp_boundary.py`, `python grasp_candidates.py`, `python grasp_table_plane.py`. These overwrite their respective diagnostic outputs in cloud_results. Table plane requires the matching latest_mask.png. Stop acquisition or use a frozen snapshot before loading files. The integrated CLI also estimates the table using the sibling latest_mask.png by default. Use --mask PATH for a different matching mask or --no-table for object-only planning. Use a fresh output directory.

XYZ input is metres in the ZED camera frame; RGB input is 0–255. Local geometry is millimetres. Candidate transforms use metres and are not TCP poses. No collision checks or contact verification are performed. The 85 mm opening is a hardware constraint; friction, clearance and finger drawings remain assumptions. Table fitting assumes the largest background plane is the table and a camera-frame to optical-frame transformation (-y,-z,x).

Original scripts are not modified by this archive. Back up originals before copying. Synthetic tests only; compare against your real dataset before integrating with ROS.

## Documentation

Each module, class, method and property has a docstring describing its contract, units, coordinate frames and limitations. Use `help(GraspPlanner.plan)` or IDE hover information. The original geometry algorithms are unchanged; the pipeline now returns a PipelineResult extending GraspResult with optional table geometry and per-candidate origin heights.

## Integrated API

```python
from grasp_pipeline import GraspPipeline
pipeline = GraspPipeline()
result = pipeline.from_npz("cloud_results/latest_cloud.npz", "cloud_results/latest_mask.png")
print(result.table.normal, result.table.d)
print(result.grasp_heights_mm)
print(result.object_table_tilt_deg)
pipeline.save_diagnostics(result, "cloud_results/oop_integrated")
```

In-memory: `pipeline.run(points, colors, frame_id, xyz=scene_xyz, P=P, mask=mask, stamp=stamp)`. Supply all three table inputs together. The old object-only API remains valid. Candidate origin heights are signed table distances, not fingertip clearances. The plane remains a hypothesis requiring visual validation. No collision or insertion-depth validation. Synthetic tests confirm unchanged grasp results, a 14 mm known object height, and diagnostic generation; actual Jetson data not tested here.
