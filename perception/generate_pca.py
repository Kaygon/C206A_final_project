import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with np.load("cloud_results/latest_cloud.npz") as data:
    points = data["object_xyz"].astype(np.float64)
    colors = data["object_rgb"].astype(np.float64) / 255

valid = np.isfinite(points).all(axis=1)
points = points[valid]
colors = colors[valid]

centroid = points.mean(axis=0)
centered = points - centroid

C = centered.T @ centered / len(points)
eigenvalues, axes = np.linalg.eigh(C)

order = np.argsort(eigenvalues)[::-1]
axes = axes[:, order]

# Orient the normal toward the camera
if np.dot(axes[:, 2], -centroid) < 0:
    axes[:, 2] *= -1

# Ensure right-handed coordinates
if np.linalg.det(axes) < 0:
    axes[:, 0] *= -1

# Transform to principal coordinates (mm)
local = centered @ axes * 1000

fig, axs = plt.subplots(1, 3, figsize=(16, 5))

views = [
    (0, 1, "Top view"),
    (0, 2, "Longitudinal side view"),
    (1, 2, "Transverse side view"),
]

for ax, (i, j, title) in zip(axs, views):
    ax.scatter(
        local[:, i],
        local[:, j],
        c=colors,
        s=2
    )

    ax.axhline(0, linestyle="--", linewidth=0.8)
    ax.axvline(0, linestyle="--", linewidth=0.8)
    ax.scatter(0, 0, marker="+", s=100, c="red")

    ax.set_xlabel(f"v{i+1} (mm)")
    ax.set_ylabel(f"v{j+1} (mm)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    "cloud_results/pca_views.png",
    dpi=200,
    bbox_inches="tight"
)

print("Saved: cloud_results/pca_views.png")