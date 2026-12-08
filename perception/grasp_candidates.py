import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# Configuration
# ==================================================

OUTPUT = Path("cloud_results")

MAX_WIDTH = 85.0           # mm
CLEARANCE = 2.5            # mm per finger
MIN_WIDTH = 5.0            # provisional, mm
SAMPLE_INTERVAL = 1.0      # mm
MU = 0.3                  # assumed friction coefficient
CENTER_SIGMA = 20.0        # mm
TOP_K = 10

# Minimum separation between displayed grasp candidates
CENTER_SEPARATION = 5.0    # mm
ANGLE_SEPARATION = 10.0    # degrees

# ==================================================
# 1. Load boundary data
# ==================================================

with np.load(OUTPUT / "grasp_boundary.npz") as data:
    hull = data["hull_mm"].astype(np.float64)
    local = data["local_points_mm"]
    centroid = data["centroid"]
    axes = data["axes"]
    plane_center = float(data["plane_center_mm"])
    frame_id = data["frame_id"].item()

# ==================================================
# 2. Sample boundary at approximately 1 mm intervals
# ==================================================

samples = []
normals = []

for i in range(len(hull)):

    p0 = hull[i]
    p1 = hull[(i + 1) % len(hull)]

    edge = p1 - p0
    length = np.linalg.norm(edge)

    if length < 1e-8:
        continue

    tangent = edge / length

    # Outward normal for counterclockwise polygon
    normal = np.array([
        tangent[1],
        -tangent[0]
    ])

    count = max(
        1,
        int(np.ceil(length / SAMPLE_INTERVAL))
    )

    # Sample away from exact polygon vertices
    for k in range(count):

        t = (k + 0.5) / count

        samples.append(p0 + t * edge)
        normals.append(normal)

samples = np.asarray(samples)
normals = np.asarray(normals)

# ==================================================
# 3. Search candidate contact pairs
# ==================================================

cos_limit = 1.0 / np.sqrt(1.0 + MU**2)

candidates = []

total_pairs = 0
width_pass = 0
antipodal_pass = 0
opening_pass = 0

for i in range(len(samples)):

    for j in range(i + 1, len(samples)):

        total_pairs += 1

        p1 = samples[i]
        p2 = samples[j]

        n1 = normals[i]
        n2 = normals[j]

        delta = p2 - p1
        width = np.linalg.norm(delta)

        # ------------------------------------------
        # A. Contact separation
        # ------------------------------------------

        if width < MIN_WIDTH:
            continue

        if width + 2 * CLEARANCE > MAX_WIDTH:
            continue

        width_pass += 1

        g = delta / width

        # ------------------------------------------
        # B. Antipodal condition
        # ------------------------------------------

        a1 = np.dot(-n1, g)
        a2 = np.dot(n2, g)

        if a1 < cos_limit or a2 < cos_limit:
            continue

        antipodal_pass += 1

        center = (p1 + p2) / 2.0

        # ------------------------------------------
        # C. Conservative opening-width check
        # ------------------------------------------
        # Check the full hull along the closing axis,
        # assuming a symmetric gripper opening.

        projected = (hull - center) @ g

        opening = 2.0 * (
            np.max(np.abs(projected)) + CLEARANCE
        )

        if opening > MAX_WIDTH:
            continue

        opening_pass += 1

        # ------------------------------------------
        # D. Grasp quality
        # ------------------------------------------

        q_alignment = (a1 + a2) / 2.0

        q_center = np.exp(
            -np.dot(center, center)
            / (2.0 * CENTER_SIGMA**2)
        )

        q_width = 1.0 - opening / MAX_WIDTH

        score = (
            0.55 * q_alignment
            + 0.30 * q_center
            + 0.15 * q_width
        )

        candidates.append({
            "p1": p1.copy(),
            "p2": p2.copy(),
            "n1": n1.copy(),
            "n2": n2.copy(),
            "center": center.copy(),
            "direction": g.copy(),
            "width": width,
            "opening": opening,
            "alignment": q_alignment,
            "centrality": q_center,
            "score": score
        })

# ==================================================
# 4. Rank candidates
# ==================================================

candidates.sort(
    key=lambda c: c["score"],
    reverse=True
)

print("Boundary samples:", len(samples))
print("Total contact pairs:", total_pairs)
print("Width-feasible pairs:", width_pass)
print("Antipodal pairs:", antipodal_pass)
print("Opening-feasible pairs:", opening_pass)

if not candidates:
    raise SystemExit("No feasible grasp candidates found.")

# ==================================================
# 5. Select diverse high-quality candidates
# ==================================================

selected = []

for candidate in candidates:

    duplicate = False

    for previous in selected:

        distance = np.linalg.norm(
            candidate["center"] - previous["center"]
        )

        cosine = np.clip(
            abs(np.dot(
                candidate["direction"],
                previous["direction"]
            )),
            0.0,
            1.0
        )

        angle = np.degrees(np.arccos(cosine))

        if (
            distance < CENTER_SEPARATION
            and angle < ANGLE_SEPARATION
        ):
            duplicate = True
            break

    if not duplicate:
        selected.append(candidate)

    if len(selected) >= TOP_K:
        break

best = selected[0]

# ==================================================
# 6. Convert best grasp into camera coordinates
# ==================================================

center_local = np.array([
    best["center"][0],
    best["center"][1],
    plane_center
]) / 1000.0

center_camera = centroid + axes @ center_local

closing_local = np.array([
    best["direction"][0],
    best["direction"][1],
    0.0
])

closing_camera = axes @ closing_local

approach_camera = -axes[:, 2]

lateral_camera = np.cross(
    approach_camera,
    closing_camera
)

# Candidate coordinate convention:
# x = closing direction
# y = lateral direction
# z = approach direction

rotation = np.column_stack([
    closing_camera,
    lateral_camera,
    approach_camera
])

T_camera_grasp = np.eye(4)
T_camera_grasp[:3, :3] = rotation
T_camera_grasp[:3, 3] = center_camera

# ==================================================
# 7. Visualize grasp candidates
# ==================================================

fig, axs = plt.subplots(1, 2, figsize=(14, 7))

closed_hull = np.vstack([hull, hull[0]])

for ax in axs:

    ax.scatter(
        local[:, 0],
        local[:, 1],
        c="lightgray",
        s=2,
        alpha=0.6
    )

    ax.plot(
        closed_hull[:, 0],
        closed_hull[:, 1],
        color="black",
        linewidth=1.5
    )

    ax.scatter(0, 0, marker="+", c="red", s=100)

    ax.set_aspect("equal")
    ax.set_xlabel("v1 (mm)")
    ax.set_ylabel("v2 (mm)")
    ax.grid(alpha=0.2)

# Left: diverse candidates

for rank, candidate in enumerate(selected, start=1):

    p1 = candidate["p1"]
    p2 = candidate["p2"]
    center = candidate["center"]

    color = plt.cm.viridis(
        (rank - 1) / max(len(selected) - 1, 1)
    )

    axs[0].plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        color=color,
        linewidth=1.8
    )

    axs[0].scatter(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        color=color,
        s=18
    )

    axs[0].text(
        center[0],
        center[1],
        str(rank),
        fontsize=9,
        color=color
    )

axs[0].set_title("Ranked grasp candidates")

# Right: highest-ranked candidate

p1 = best["p1"]
p2 = best["p2"]
g = best["direction"]
center = best["center"]

axs[1].plot(
    [p1[0], p2[0]],
    [p1[1], p2[1]],
    color="green",
    linewidth=2.5
)

axs[1].scatter(
    [p1[0], p2[0]],
    [p1[1], p2[1]],
    c="green",
    s=60
)

axs[1].scatter(
    center[0],
    center[1],
    c="blue",
    s=50
)

# Outward contact normals

for point, normal in [
    (p1, best["n1"]),
    (p2, best["n2"])
]:

    axs[1].quiver(
        point[0],
        point[1],
        normal[0] * 8,
        normal[1] * 8,
        angles="xy",
        scale_units="xy",
        scale=1,
        color="blue"
    )

# Illustrative gripper fingers
# These are NOT measured hardware dimensions.

finger_length = 18.0
finger_thickness = 5.0

tangent = np.array([-g[1], g[0]])

for sign in [-1, 1]:

    inner = center + sign * g * best["opening"] / 2
    outer = inner + sign * g * finger_thickness

    corners = np.array([
        inner - tangent * finger_length / 2,
        inner + tangent * finger_length / 2,
        outer + tangent * finger_length / 2,
        outer - tangent * finger_length / 2
    ])

    axs[1].fill(
        corners[:, 0],
        corners[:, 1],
        color="orange",
        alpha=0.55
    )

axs[1].set_title(
    f"Best grasp | Score: {best['score']:.3f}\n"
    f"Contact width: {best['width']:.2f} mm | "
    f"Opening: {best['opening']:.2f} mm"
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "grasp_candidates.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 8. Save results
# ==================================================

np.savez(
    OUTPUT / "grasp_candidates.npz",

    contact_pairs_mm=np.array([
        [c["p1"], c["p2"]] for c in selected
    ]),

    centers_mm=np.array([
        c["center"] for c in selected
    ]),

    directions=np.array([
        c["direction"] for c in selected
    ]),

    widths_mm=np.array([
        c["width"] for c in selected
    ]),

    openings_mm=np.array([
        c["opening"] for c in selected
    ]),

    scores=np.array([
        c["score"] for c in selected
    ]),

    best_center_camera=center_camera,
    best_closing_camera=closing_camera,
    best_approach_camera=approach_camera,
    T_camera_grasp=T_camera_grasp,
    frame_id=frame_id
)

# ==================================================
# 9. Report results
# ==================================================

print("\nRanked grasp candidates:")

for rank, c in enumerate(selected, start=1):

    print(
        f"#{rank:02d} | "
        f"Score: {c['score']:.4f} | "
        f"Width: {c['width']:.2f} mm | "
        f"Opening: {c['opening']:.2f} mm | "
        f"Center: {np.round(c['center'], 2)} mm"
    )

print("\nBest grasp:")
print("Frame:", frame_id)
print("Contact 1 (mm):", best["p1"])
print("Contact 2 (mm):", best["p2"])
print("Grasp center in camera frame (m):")
print(center_camera)

print("\nClosing direction:")
print(closing_camera)

print("\nApproach direction:")
print(approach_camera)

print("\nCandidate grasp transformation:")
print(T_camera_grasp)

print("\nSaved:")
print(OUTPUT / "grasp_candidates.png")
print(OUTPUT / "grasp_candidates.npz")
