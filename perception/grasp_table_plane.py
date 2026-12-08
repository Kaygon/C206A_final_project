import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path("cloud_results")

# ==================================================
# Configuration
# ==================================================

RANSAC_THRESHOLD = 0.002  # m
RANSAC_ITERATIONS = 500
MAX_FIT_POINTS = 15000
MASK_DILATION = 15        # pixels
SEED = 0

# ==================================================
# 1. Load saved data
# ==================================================

with np.load(OUTPUT / "latest_cloud.npz") as data:
    xyz = data["xyz"].astype(np.float64)
    rgb = data["rgb"].astype(np.float64) / 255.0

    object_xyz = data["object_xyz"].astype(np.float64)
    object_rgb = data["object_rgb"].astype(np.float64) / 255.0

    P = data["P"]
    frame_id = data["frame_id"].item()
    stamp = data["stamp"]

valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 0] > 0)

xyz = xyz[valid]
rgb = rgb[valid]

valid_object = np.isfinite(object_xyz).all(axis=1)

object_xyz = object_xyz[valid_object]
object_rgb = object_rgb[valid_object]

mask = cv2.imread(
    str(OUTPUT / "latest_mask.png"),
    cv2.IMREAD_GRAYSCALE
)

if mask is None:
    raise RuntimeError("Cannot load segmentation mask.")

mask = (mask > 0).astype(np.uint8)

# ==================================================
# 2. Exclude the object from plane fitting
# ==================================================

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (MASK_DILATION, MASK_DILATION)
)

expanded_mask = cv2.dilate(mask, kernel)

# Camera frame -> optical frame
# (x, y, z) -> (-y, -z, x)

optical = np.column_stack([
    -xyz[:, 1],
    -xyz[:, 2],
    xyz[:, 0]
])

projected = optical @ P[:, :3].T + P[:, 3]

u = np.rint(
    projected[:, 0] / projected[:, 2]
).astype(int)

v = np.rint(
    projected[:, 1] / projected[:, 2]
).astype(int)

height, width = mask.shape

inside_image = (
    (u >= 0) & (u < width)
    & (v >= 0) & (v < height)
)

background = np.zeros(len(xyz), dtype=bool)

background[inside_image] = (
    expanded_mask[
        v[inside_image],
        u[inside_image]
    ] == 0
)

background_points = xyz[background]

print("Valid scene points:", len(xyz))
print("Background points:", len(background_points))

# ==================================================
# 3. RANSAC plane fitting
# ==================================================

def fit_plane_ransac(
    points,
    iterations=500,
    threshold=0.002,
    seed=0
):

    if len(points) < 100:
        raise RuntimeError("Insufficient fitting points.")

    rng = np.random.default_rng(seed)

    if len(points) > MAX_FIT_POINTS:
        fit_points = points[
            rng.choice(
                len(points),
                MAX_FIT_POINTS,
                replace=False
            )
        ]
    else:
        fit_points = points

    best_inliers = None
    best_count = 0

    for _ in range(iterations):

        a, b, c = fit_points[
            rng.choice(
                len(fit_points),
                3,
                replace=False
            )
        ]

        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)

        if length < 1e-9:
            continue

        normal /= length

        d = -normal @ a

        residuals = np.abs(
            fit_points @ normal + d
        )

        inliers = residuals < threshold

        count = np.count_nonzero(inliers)

        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 50:
        raise RuntimeError("Plane estimation failed.")

    # Initial SVD refinement

    inlier_points = fit_points[best_inliers]
    centre = inlier_points.mean(axis=0)

    normal = np.linalg.svd(
        inlier_points - centre,
        full_matrices=False
    )[2][-1]

    d = -normal @ centre

    # Refine using the full background cloud

    for _ in range(3):

        residuals = np.abs(
            points @ normal + d
        )

        inliers = residuals < threshold
        inlier_points = points[inliers]

        if len(inlier_points) < 50:
            raise RuntimeError("Plane refinement failed.")

        centre = inlier_points.mean(axis=0)

        normal = np.linalg.svd(
            inlier_points - centre,
            full_matrices=False
        )[2][-1]

        d = -normal @ centre

    # Orient normal toward camera origin

    if np.dot(normal, -centre) < 0:
        normal = -normal
        d = -d

    residuals = points @ normal + d
    inliers = np.abs(residuals) < threshold

    return normal, d, inliers, residuals


normal, d, inliers, residuals = fit_plane_ransac(
    background_points,
    iterations=RANSAC_ITERATIONS,
    threshold=RANSAC_THRESHOLD,
    seed=SEED
)

# ==================================================
# 4. Calculate height above the table
# ==================================================

scene_heights = xyz @ normal + d
object_heights = object_xyz @ normal + d

table_rms = np.sqrt(
    np.mean(residuals[inliers] ** 2)
)

# ==================================================
# 5. Estimate object top-surface normal
# ==================================================

centre = object_xyz.mean(axis=0)

centered = object_xyz - centre

C = centered.T @ centered / len(centered)

eigenvalues, axes = np.linalg.eigh(C)

object_normal = axes[:, 0]

if np.dot(object_normal, normal) < 0:
    object_normal *= -1

cosine = np.clip(
    np.dot(object_normal, normal),
    -1.0,
    1.0
)

relative_tilt = np.degrees(
    np.arccos(cosine)
)

# ==================================================
# 6. Construct table-aligned coordinate system
# ==================================================

reference = np.array([0.0, 1.0, 0.0])

if abs(reference @ normal) > 0.9:
    reference = np.array([0.0, 0.0, 1.0])

t1 = reference - (reference @ normal) * normal
t1 /= np.linalg.norm(t1)

t2 = np.cross(normal, t1)

table_axes = np.column_stack([t1, t2, normal])

# Object centroid projected onto the table

table_origin = centre - (
    centre @ normal + d
) * normal

scene_local = (
    xyz - table_origin
) @ table_axes * 1000.0

object_local = (
    object_xyz - table_origin
) @ table_axes * 1000.0

# ==================================================
# 7. Visualization
# ==================================================

fig, axs = plt.subplots(2, 2, figsize=(14, 11))

# A. Scene height map

ax = axs[0, 0]

sc = ax.scatter(
    scene_local[:, 0],
    scene_local[:, 1],
    c=scene_local[:, 2],
    cmap="viridis",
    vmin=-5,
    vmax=30,
    s=2
)

fig.colorbar(sc, ax=ax, label="Height above table (mm)")

ax.set_title("Scene height map")
ax.set_xlabel("Table axis 1 (mm)")
ax.set_ylabel("Table axis 2 (mm)")
ax.set_aspect("equal")

# B. Object height map

ax = axs[0, 1]

sc = ax.scatter(
    object_local[:, 0],
    object_local[:, 1],
    c=object_heights * 1000,
    cmap="viridis",
    s=5
)

fig.colorbar(sc, ax=ax, label="Height above table (mm)")

ax.set_title("Segmented object height map")
ax.set_xlabel("Table axis 1 (mm)")
ax.set_ylabel("Table axis 2 (mm)")
ax.set_aspect("equal")

# C. Side view

ax = axs[1, 0]

nearby = np.linalg.norm(
    scene_local[:, :2],
    axis=1
) < 100

ax.scatter(
    scene_local[nearby, 0],
    scene_local[nearby, 2],
    c="lightgray",
    s=2,
    label="Scene"
)

ax.scatter(
    object_local[:, 0],
    object_local[:, 2],
    c=object_rgb,
    s=4,
    label="Object"
)

ax.axhline(
    0,
    color="red",
    linewidth=1.5,
    label="Table plane"
)

ax.set_ylim(
    min(-5, np.percentile(object_local[:, 2], 1) - 3),
    max(20, np.percentile(object_local[:, 2], 99) + 5)
)

ax.set_title("Side view relative to table")
ax.set_xlabel("Table axis 1 (mm)")
ax.set_ylabel("Height (mm)")
ax.legend()

# D. Object height distribution

ax = axs[1, 1]

ax.hist(
    object_heights * 1000,
    bins=70,
    color="steelblue",
    edgecolor="white"
)

ax.axvline(
    0,
    color="red",
    linewidth=1.5,
    label="Table plane"
)

ax.axvline(
    np.median(object_heights) * 1000,
    color="green",
    linestyle="--",
    label="Median object height"
)

ax.set_title("Object height distribution")
ax.set_xlabel("Height above table (mm)")
ax.set_ylabel("Point count")
ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT / "grasp_table_plane.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 8. Save plane and height data
# ==================================================

np.savez(
    OUTPUT / "grasp_table_plane.npz",
    normal=normal,
    d=d,
    table_axes=table_axes,
    table_origin=table_origin,
    table_rms_m=table_rms,
    object_heights_m=object_heights,
    scene_heights_m=scene_heights,
    frame_id=frame_id,
    stamp=stamp,
    inlier_fraction=inliers.mean()
)

# ==================================================
# 9. Report
# ==================================================

print("\n--- Table plane ---")
print("Frame:", frame_id)
print("Normal:", normal)
print("d (m):", d)
print("Camera-to-plane distance (mm):", abs(d) * 1000)
print("Table inliers:", inliers.sum())
print("Inlier fraction:", inliers.mean())
print("Table RMS residual (mm):", table_rms * 1000)

print("\n--- Object heights ---")

for q in [0, 1, 5, 25, 50, 75, 95, 99, 100]:

    print(
        f"Percentile {q:3d}: "
        f"{np.percentile(object_heights, q)*1000:.3f} mm"
    )

print(
    "\nObject/table relative tilt (deg):",
    relative_tilt
)

print(
    "Object points within table tolerance:",
    np.count_nonzero(
        np.abs(object_heights) < RANSAC_THRESHOLD
    )
)

print(
    "Object points below table tolerance:",
    np.count_nonzero(
        object_heights < -RANSAC_THRESHOLD
    )
)

print("\nSaved:")
print(OUTPUT / "grasp_table_plane.png")
print(OUTPUT / "grasp_table_plane.npz")