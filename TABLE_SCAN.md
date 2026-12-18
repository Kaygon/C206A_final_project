# Table-only wrist survey

This opt-in upgrade targets Kaygon/C206A_final_project main at `ea34b2858cc52a91d61fc777767aec78c1ef5dec`. The usual handover and `--hand` paths remain available. Use `--table-scan` only for a cover lying flat on the table with the work area clear. It never switches to hand search.

## Install and preview

On the Mac, from the directory containing the patch, copy it to the Jetson if needed.

    scp table-scan.patch foundry@10.20.2.10:~/

In each Jetson terminal run the setup line first. Run commands individually.

    cd ~/robot_starter_bimanual && source setup.bash

Check for local changes and verify the patch against this checkout. Stop if the check fails.

    git status --short

    git apply --check ~/table-scan.patch

    git apply ~/table-scan.patch

Run the offline tests from the project root.

    python3 -B -m unittest discover -s tests -p 'test_table*.py'

Follow the existing cell bring-up procedure. Inspect the fingers, camera mount and cables after the reported contact. Check both controllers and camera calibrations before any motion. Keep T1–T6 running, one place planner only. Use the usual SAM3 parameters and leave T6 in hand-tracking mode. The table observer consumes the same SAM3 cloud independently.

From the saved HOME position with B's jaw open, preview the search without any robot commands.

    python -u -m tasks.handover --table-scan --max-wrist-z 0.92

Use only the wrist ceiling validated for this cell. Table scan rejects settings above 0.920 m and respects lower limits. The preview reads calibration/home_pose.yaml on the Jetson, allows the same equivalent joint 5 turns as home_pose and rejects deviations over 1 degree. It captures a fresh overview, checks the survey, paired timing and predicted A return. The later approach and pick depend on live detections and cannot be verified by this preview.

The planner tries up to five wrist seeds for each direction and prefers 5 mm of spare height. It checks the sampled trajectory against the hard ceiling and prints the predicted peak and camera pointing error. If two views are too far apart, the preview can include a separate return to the starting wrist angles with joints 0–2 fixed. Both legs must pass their checks. A skipped corner remains unverified. The offline replay uses the repository URDF and rounded HOME angles with simulated timing and no live arm or frame checks.

## Supervised operation

This change has only been tested offline. Validate the motion envelope, camera views and clearance on the actual cell under its commissioning procedure before use. The gripper and camera sweep through space even with the first three joints fixed. The sampled checks do not cover every obstacle, cable or person. The existing pick and place routine does not perform a full collision check. Keep the cell clear and keep a hand near the E-stop.

After validation, the direct command below enables physical motion with Enter prompts. It does not automatically return HOME. The separate run_home wrapper can initiate a return even after a failed search.

    python -u -m tasks.handover --table-scan --execute --max-wrist-z 0.92

1. Review the directions and approve the paired move. If the overview already sees the cover at table height, B makes one direct wrist view of it and does not sweep the corners (the corner sweep is used only when that view cannot be planned, or when the overview sees no cover). Otherwise B searches reachable directions among the three other corners of the scene_locate work rectangle. The nearest corner to B's base is excluded from the corner list. Survey speed is limited in the plan to 0.24 rad/s (approach 0.30 rad/s). The first turn is stretched to overlap A's seat view. A's arrival signals a low-priority camera worker. Matching starts only after the paired move succeeds.
2. During seat measurement a separate overview capture is saved in the run folder as survey.yaml. Each stopped wrist view needs two recent, distinct SAM3 clouds with exact-time TF and a flat D outline of the expected size. A moving image can suggest a direction only. Search ends early on a wrist lock. A parks after capture. A fresh overview must confirm both cover and engine before approach.
3. Approve the staged camera approach. Each step plans toward the latest stable centre, moving the optical centre by up to 14 cm between goals and predicting that the target stays within 25 degrees of the optical axis. Only small position corrections are followed. Each step requires renewed agreement. Tracking updates between segments, not inside a running segment. Loss of lock prevents the next step. Keep the plate stationary and never reach into the cell.
4. B watches from above while the seat match finishes. The original pick routine requires a valid SAM3 grasp, including the configured clearance check. It rejects grasps over 15 mm from the lock and checks the cover again after its own Enter prompt (6 mm and 8 degrees). The frozen pick and descent have no visual steering. The overview agreement threshold of 60 mm is for coarse association only. These thresholds are initial settings for evaluation, not placement accuracy claims.

If a check fails, inspect the printed reason and the latest survey and scene images. Do not relax the frame, arm-gap, wrist, feedback or grasp checks. After a failed search a running seat worker may still complete its calibration update before the command exits. Check the cell and use the established recovery procedure before retrying.
