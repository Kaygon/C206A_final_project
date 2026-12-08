
import os
import numpy as np
import yaml

import calib_common as cc
from calib_wrist_handeye import solve

# Configuration
ARM = "arm_a"
OLD_SQUARE_SIZE = 0.030
NEW_SQUARE_SIZE = 0.03556

SCALE = NEW_SQUARE_SIZE / OLD_SQUARE_SIZE

camera = f"{ARM}_wrist_camera"

samples_path = os.path.join(
    cc.FOLDER,
    f"{camera}_handeye_samples.yaml"
)

corrected_path = os.path.join(
    cc.FOLDER,
    f"{camera}_handeye_corrected_samples.yaml"
)

# Load original samples
with open(samples_path) as f:
    data = yaml.safe_load(f)

samples = []

# Correct camera-to-board translation
for G, C in data:

    G = np.array(G, dtype=float)
    C = np.array(C, dtype=float)

    C[:3, 3] *= SCALE

    samples.append((G, C))

print(f"Loaded {len(samples)} samples")
print(f"Scale correction: {SCALE:.8f}")

# Save corrected samples separately
with open(corrected_path, "w") as f:
    yaml.safe_dump(
        [[G.tolist(), C.tolist()]
         for G, C in samples],
        f
    )

print("Corrected samples saved:", corrected_path)

# Load ROS configuration
config = cc.load_config()

tcp_frame = config["tcp_frame"].format(arm=ARM)

link_frame = config["camera_link_frame"].format(
    camera=camera
)

# Initialize ROS node
node = cc.make_camera_node(
    [camera],
    f"recover_handeye_{ARM}"
)

try:

    _, info = node.wait_for_camera(camera)

    optical_frame = info.header.frame_id

    # Reuse the original calibration solver
    solve(
        node,
        samples,
        tcp_frame,
        optical_frame,
        link_frame,
        camera
    )

finally:

    cc.shutdown(node)

