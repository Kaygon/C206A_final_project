import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path("cloud_results")

# --------------------------------------------------
# 1. Load segmented point cloud
# --------------------------------------------------

with np.load(OUTPUT / "latest_cloud.npz") as data:
    points = data["object_xyz"].astype(np.float64)
    colors = data["object_rgb"].astype(np.float64) / 255.0
    frame_id = data["frame_id"].item()

valid = np.isfinite(points).all(axis=1)
points = points[valid]
colors = colors[valid]

# --------------------------------------------------
# 2. PCA coordinate system
# --------------------------------------------------

centroid = points.mean(axis=0)
centered = points - centroid

covariance = centered.T @ centered / len(points)

eigenvalues, axes = np.linalg.eigh(covariance)
order = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[order]
axes = axes[:, order]

# Surface normal points toward camera
if np.dot(axes[:, 2], -centroid) < 0:
    axes[:, 2] *= -1

# Right-handed coordinate system
if np.linalg.det(axes) < 0:
    axes[:, 0] *= -1

# Principal coordinates in millimeters
local = centered @ axes * 1000.0

# --------------------------------------------------
# 3. Filter points near the observed top surface
# --------------------------------------------------

plane_center = np.median(local[:, 2])
plane_threshold = 3.0  # mm

surface_mask = (
    np.abs(local[:, 2] - plane_center)
    <= plane_threshold
)

surface = local[surface_mask]
surface_colors = colors[surface_mask]

# --------------------------------------------------
# 4. Project onto PCA plane
# --------------------------------------------------

xy = surface[:, :2].astype(np.float32)

hull = cv2.convexHull(
    xy.reshape(-1, 1, 2),
    clockwise=False
).reshape(-1, 2)

# Ensure counterclockwise ordering
signed_area = 0.5 * np.sum(
    hull[:, 0] * np.roll(hull[:, 1], -1)
    - hull[:, 1] * np.roll(hull[:, 0], -1)
)

if signed_area < 0:
    hull = hull[::-1]

# --------------------------------------------------
# 5. Compute boundary edge normals
# --------------------------------------------------

next_vertices = np.roll(hull, -1, axis=0)
edges = next_vertices - hull

edge_lengths = np.linalg.norm(edges, axis=1)

valid_edges = edge_lengths > 1e-6

edges = edges[valid_edges]
edge_lengths = edge_lengths[valid_edges]

midpoints = (
    (hull + next_vertices) / 2
)[valid_edges]

tangents = edges / edge_lengths[:, None]

# Outward normals for counterclockwise polygon
normals = np.column_stack([
    tangents[:, 1],
    -tangents[:, 0]
])

# --------------------------------------------------
# 6. Visualization
# --------------------------------------------------

fig, axs = plt.subplots(1, 2, figsize=(12, 6))

closed_hull = np.vstack([hull, hull[0]])

ax = axs[0]

ax.scatter(
    local[:, 0],
    local[:, 1],
    c=colors,
    s=3,
    alpha=0.6
)

ax.plot(
    closed_hull[:, 0],
    closed_hull[:, 1],
    color="red",
    linewidth=1.5
)

ax.scatter(
    hull[:, 0],
    hull[:, 1],
    c="red",
    s=12
)

ax.set_title("Projected cloud and convex hull")

ax = axs[1]

ax.scatter(
    surface[:, 0],
    surface[:, 1],
    c=surface_colors,
    s=3,
    alpha=0.5
)

ax.plot(
    closed_hull[:, 0],
    closed_hull[:, 1],
    color="red",
    linewidth=1.5
)

ax.quiver(
    midpoints[:, 0],
    midpoints[:, 1],
    normals[:, 0] * 5,
    normals[:, 1] * 5,
    angles="xy",
    scale_units="xy",
    scale=1,
    color="blue",
    width=0.003
)

ax.set_title("Boundary outward normals")

for ax in axs:
    ax.scatter(0, 0, c="red", marker="+", s=100)
    ax.set_xlabel("v1 (mm)")
    ax.set_ylabel("v2 (mm)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUTPUT / "grasp_boundary.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 7. Save data for subsequent grasp planning
# --------------------------------------------------

np.savez(
    OUTPUT / "grasp_boundary.npz",
    centroid=centroid,
    axes=axes,
    eigenvalues=eigenvalues,
    local_points_mm=local,
    surface_points_mm=surface,
    hull_mm=hull,
    edge_midpoints_mm=midpoints,
    edge_normals=normals,
    edge_lengths_mm=edge_lengths,
    plane_center_mm=plane_center,
    plane_threshold_mm=plane_threshold,
    frame_id=frame_id
)

# --------------------------------------------------
# 8. Report
# --------------------------------------------------

print("Coordinate frame:", frame_id)
print("Original object points:", len(points))
print("Surface points:", len(surface))
print("Excluded points:", len(points) - len(surface))
print("Surface median (mm):", plane_center)
print("Hull vertices:", len(hull))

print("Hull dimensions (mm):", np.ptp(hull, axis=0))
print("Hull area (mm^2):", cv2.contourArea(hull))
print("Hull perimeter (mm):", edge_lengths.sum())

print("\nSaved:")
print(OUTPUT / "grasp_boundary.png")
print(OUTPUT / "grasp_boundary.npz")
