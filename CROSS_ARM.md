# Arm A to Arm B seat alignment

This tool estimates a local planar rotation and translation between world poses reported by the two wrist cameras. It rotates the seat orientation by the same yaw and keeps the measured touch-off Z. This maps A observations to B observations. It does not establish that B agrees with the physical gripper, and it cannot correct a camera error that varies with wrist pose.

## Collect independent pairs

Use a stationary engine with the cover completely removed. For each ID, keep the engine fixed between the A and B photos. Use normal working viewpoints. Position the cameras one at a time using the lab procedure. The capture commands only read the camera and match the image. They never position an arm. Keep the other arm clear of the view. Neither command writes the live fixture.

From the Jetson project root after sourcing setup.bash, with A already looking at the empty seat, run

    python3 calibration/cross_arm.py capture 1 a

With B looking at the same unchanged seat, run

    python3 calibration/cross_arm.py capture 1 b

Either order works. To use a saved photo instead, append --folder calibration/captures/NAME to the corresponding command. Only reuse a photo if nothing about the seat changed between views. Each ID and side is write-once. Use new IDs if you need to repeat a pair.

Inspect rgb.png and cross_arm_match.jpg in each printed folder. Verify the exposed D-shaped rim, round end and four mounting holes. The score alone cannot detect a cover still on the seat. Reject pairs with occlusion, missing rim, matched fins or engine movement. The tool records the uncorrected world pose in calibration/captures/cross_arm/ID_SIDE.json. Keep those local.

Collect at least five pairs. Use 1, 2, 3 at widely separated, non-collinear positions spanning the intended region with at least 10 degrees of yaw variation. Use 4 and 5 at other positions inside that region, at least 10 mm from the other samples. More independent training and test pairs are preferable. Keep the camera mounts and base calibrations unchanged. If you change them, collect new pairs.

## Fit and review without motion

    python3 calibration/cross_arm.py fit --train 1 2 3 --test 4 5 --out seat_ab.json

The XY least-squares fit uses only training centres. The world yaw from every matched fixture is an independent check. The JSON stores the observations and split. Loading it recomputes the model and checks all residuals. The fit refuses duplicate paths, a poorly spread training set, large disagreements, residuals above 3 mm or 2 degrees, or no improvement in held-out XY RMS. These are initial screening values, not a guarantee of mechanical clearance. If validation fails, inspect the images and wrist extrinsics. Avoid fitting a constant offset to one trial. Output files are never overwritten.

Preview the effect on a fresh Arm A capture by replacing NAME with the capture folder name.

    python3 calibration/cross_arm.py preview seat_ab.json calibration/captures/NAME

An independent physical check of the corrected target relative to Arm B is still needed. Check for existing hand/grasp compensation that may already contain camera bias. Leave alignment disabled until the residuals are acceptable for the seat tolerances.

## Opt in for a fresh Arm A seat match

In the handover terminal only, after review, set

    export C106A_SEAT_ALIGNMENT="$PWD/seat_ab.json"

The existing tasks.seat_job passes the model to fixture_match only for Arm A. A new Arm A match is corrected once before saving place_fixture. Normal table picks keep the simultaneous approach, with no extra Arm B seat measurement before placing. The optional post-placement measurement is unchanged. The planner reads the corrected fixture from the same file. The raw Arm A measurement and model digest are stored in the fixture entry. Check the seat job output for "Cross-arm A->B". A plan-only handover does not capture the seat or exercise the correction. Never use --skip-seat to test a new calibration.

To stop applying alignment to future matches, run

    unset C106A_SEAT_ALIGNMENT

This does not undo an already saved fixture. Obtain a fresh uncorrected match before using an uncorrected workflow. A missing, invalid or out-of-region model causes the aligned Arm A job to fail. The region check uses coordinate bounds with 5 mm padding and a 100 mm nearest-sample limit. Keep use within the tested work area and viewpoints. A changed engine pose after capture invalidates the target.

Offline tests run with python3 tests/test_cross_arm.py. No robot commands are issued by the tests.
