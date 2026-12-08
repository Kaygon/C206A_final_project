#!/usr/bin/env python3
"""Backup part detector using depth and colour (no SAM 3).

Works on frames saved by save_frames.py. It only reads files and writes
pictures: no ROS, no GPU, no robot motion.

Run it on all saved frames of one camera, from the repository root:
    python3 perception/hsv_depth_detect.py

Use it from another script:
    from hsv_depth_detect import Frame, DepthColourDetector
    detector = DepthColourDetector(72, 64, 21, 4300)
    detection = detector.detect(Frame('.../frame_00'))
    if detection is None:
        print(detector.reason)
"""
import glob
import os

import cv2
import numpy as np
import yaml

# Folder of this file, so the paths work from anywhere
ROOT = os.path.dirname(os.path.abspath(__file__))

# What to run when the file is launched directly
CAMERA = 'arm_a_wrist_camera'
PART_WIDTH_MM = 72
PART_LENGTH_MM = 64
PART_HEIGHT_MM = 21
# ESTIMATE, to be measured on the first correctly exposed frame:
# the 72 x 64 rectangle (4608) less a rounded corner of about 33 mm
# radius (64 - 31 mm of straight side) and the small cut corner.
PART_AREA_MM2 = 4300

# Depth error accepted on a flat surface: the 5 mm that save_frames.py
# used to decide which points belong to the table plane.
DEPTH_ERROR_M = 0.005
# Side of the bounding rectangle: mixed pixels at a depth edge move
# each border by about 2 mm, on both sides, plus 1 mm.
SIDE_TOLERANCE_MM = 5.0
# Area: a whole part may lose its 3 holes (3%) and one grid cell all
# around its 272 mm outline (12%).
AREA_TOLERANCE = 0.15
# Grid for measuring areas on the table. A pixel covers less than
# 2 mm up to 1 m away, so a full surface leaves no empty cell.
CELL_MM = 2.0
# 8-bit images stop at 255: from 250 up the pixel is burnt out.
BURNT_GREY = 250
# Wider than the smear at a depth edge (a few pixels).
MAT_KERNEL = 9
# Far fewer pixels than the part fills at 1 m (about 2300).
MIN_PIXELS = 400


class Frame:
    """One camera snapshot: colour image, depth and camera parameters."""

    def __init__(self, stem):
        """Read one snapshot from disk.

        Input:
            stem: path without the ending, e.g. '.../frame_00'.
        """
        info = yaml.safe_load(open(stem + '_camera_info.yaml'))
        plane = info['table_plane']

        self.name = os.path.basename(stem)        # 'frame_00'
        self.bgr = cv2.imread(stem + '_rgb.png')  # colour, order B G R
        self.depth = np.load(stem + '_depth.npy')  # metres per pixel
        self.K = np.array(info['K']).reshape(3, 3)  # intrinsics
        self.frame_id = info['frame_id']          # tf frame of the image
        # Table plane: normal points to the camera, d = distance in metres
        self.normal = np.array(plane['normal'])
        self.d = plane['d']


class Detection:
    """The part found in a frame."""

    def __init__(self, mask, points, colours, frame_id):
        self.mask = mask            # True on the part's pixels
        self.points = points        # N x 3, metres, camera optical frame
        self.colours = colours      # N x 3, order R G B
        self.frame_id = frame_id    # tf frame of the points
        self.short_mm = 0.0         # measured short side
        self.long_mm = 0.0          # measured long side
        self.area_mm2 = 0.0         # measured area seen from above
        self.top_mm = 0.0           # measured height of the top face
        self.method = ''            # 'depth + colour' or 'depth only'

    def save(self, path):
        """Write the points to a .npz file read by grasp_boundary.py.

        Input:
            path: output file, e.g. '.../frame_00_cloud.npz'.
        """
        np.savez(
            path,
            object_xyz=self.points.astype(np.float32),
            object_rgb=self.colours.astype(np.uint8),
            frame_id=self.frame_id,
        )


class DepthColourDetector:
    """Finds a part of known size lying on a table."""

    def __init__(self, width_mm, length_mm, height_mm, area_mm2):
        """
        Input:
            width_mm, length_mm: the part's sides seen from above.
            height_mm: the part's height above the table.
            area_mm2: the part's area seen from above.
        """
        self.short_mm = min(width_mm, length_mm)
        self.long_mm = max(width_mm, length_mm)
        self.height_m = height_mm / 1000.0
        self.area_mm2 = area_mm2
        self.rejected = []          # refused blobs (last frame)
        self.reason = ''            # why nothing was found (last frame)
        self.mat = None             # work area (last frame)

    def detect(self, frame):
        """Look for the part in one frame.

        Input:
            frame: a Frame.
        Output:
            a Detection, or None. When None, self.reason says why:
            'overexposed', 'no table found' or 'no blob like the part'.
        """
        self.rejected = []
        self.reason = ''
        self.mat = None

        # Step 1: one 3D point per pixel
        with np.errstate(invalid='ignore'):
            xyz = self.depth_to_points(frame.depth, frame.K)
            valid = np.isfinite(frame.depth)
            valid = valid & (frame.depth > 0.05) & (frame.depth < 1.5)

        # Step 2: height above the table (0 on the table, positive above).
        # Pixels without depth stay out of the product: no overflow.
        height = np.full(frame.depth.shape, np.nan)
        height[valid] = xyz[valid] @ frame.normal + frame.d
        with np.errstate(invalid='ignore'):
            table = np.abs(height) < DEPTH_ERROR_M
            max_height = self.height_m + DEPTH_ERROR_M
            raised = (height > DEPTH_ERROR_M) & (height < max_height)

        # Step 3: work area = the mat, with what lies on it
        mat = self.work_area(table)
        if mat is None:
            self.reason = 'no table found'
            return None
        self.mat = mat

        # Step 4: pixels whose colour differs from the table's
        different = self.colour_mask(frame.bgr, table)

        # Step 5: try depth and colour together, then depth alone.
        # Depth alone is needed when table and part have the same colour.
        attempts = [
            ('depth + colour', raised & mat & different),
            ('depth only', raised & mat),
        ]
        for method, candidate in attempts:
            blob = self.best_blob(
                candidate, raised, xyz, height, frame.normal)
            if blob is None:
                continue

            # Step 6: package the part's points
            mask, short_mm, long_mm, area_mm2, top_mm = blob
            points = xyz[mask]
            colours = frame.bgr[mask][:, ::-1]      # B G R -> R G B
            detection = Detection(mask, points, colours, frame.frame_id)
            detection.short_mm = short_mm
            detection.long_mm = long_mm
            detection.area_mm2 = area_mm2
            detection.top_mm = top_mm
            detection.method = method
            return detection

        # Nothing found: say if a burnt-out picture is the cause
        if self.burnt_out(frame, mat, table):
            self.reason = 'overexposed'
        else:
            self.reason = 'no blob like the part'
        return None

    def depth_to_points(self, depth, K):
        """Turn a depth image into one 3D point per pixel.

        Input:
            depth: rows x cols, metres.
            K: 3 x 3 intrinsics.
        Output:
            rows x cols x 3 array of [X, Y, Z], camera optical frame.
        """
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        v, u = np.indices(depth.shape)      # v = row, u = column
        X = (u - cx) * depth / fx
        Y = (v - cy) * depth / fy
        return np.dstack([X, Y, depth])

    def work_area(self, table):
        """Find the mat: the biggest table region, holes filled.

        A part lying on the mat is a hole in it, so it is inside. The
        gripper, the shelves and the laptop reach in from the edge of
        the image: they are notches, not holes, so they stay outside.

        Input:
            table: True/False image, True on table pixels.
        Output:
            True/False image of the work area, or None if no table.
        """
        # Remove thin strips, then bridge thin gaps
        size = (MAT_KERNEL, MAT_KERNEL)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)
        image = table.astype(np.uint8) * 255
        image = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)

        result = cv2.connectedComponentsWithStats(image)
        count, labels, stats = result[0], result[1], result[2]
        if count < 2:
            return None
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mat = (labels == biggest).astype(np.uint8)

        # Draw the outer outline filled: this closes the holes
        contours = cv2.findContours(
            mat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        filled = np.zeros(mat.shape, np.uint8)
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
        return filled > 0

    def colour_mask(self, bgr, table):
        """Mark the pixels whose colour differs from the table's.

        The table's colour is measured in this image, so the result
        adapts to the background and the lighting.

        Input:
            bgr: colour image.
            table: True/False image, True on table pixels.
        Output:
            True/False image, True where the colour is not the table's.
        """
        # Lab: a colour space where distances match what the eye sees
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        table_colour = np.median(lab[table], axis=0)
        distance = np.linalg.norm(lab - table_colour, axis=2)

        # Margin: just above how much the table's own pixels vary
        on_table = distance[table]
        middle = np.median(on_table)
        spread = np.median(np.abs(on_table - middle))
        margin = max(12.0, middle + 9.0 * spread)
        return distance > margin

    def best_blob(self, candidate, raised, xyz, height, normal):
        """Group pixels into blobs and keep the one that is the part.

        Input:
            candidate: True/False image of possible part pixels.
            raised: True where the height is between table and top.
            xyz: 3D point per pixel.
            height: height above the table per pixel, metres.
            normal: the table's normal.
        Output:
            (mask, short_mm, long_mm, area_mm2, top_mm) of the best
            blob, or None. Refused blobs are stored in self.rejected
            as (mask, short_mm, long_mm, why).
        """
        # Clean the mask: remove specks, then fill small holes
        small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        image = candidate.astype(np.uint8) * 255
        image = cv2.morphologyEx(image, cv2.MORPH_OPEN, small)
        image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, large)

        # Give a number to each group of touching pixels (0 = background)
        result = cv2.connectedComponentsWithStats(image)
        count, labels = result[0], result[1]

        self.rejected = []
        best = None
        best_error = 0.0
        for i in range(1, count):
            # Filled holes may hold table pixels: keep raised ones only
            mask = (labels == i) & raised
            points = xyz[mask]
            if len(points) < MIN_PIXELS:
                continue

            short_mm, long_mm = self.size_on_table(points, normal)
            area_mm2 = self.area_on_table(points, normal)
            # Top face = the highest tenth of the blob
            top_mm = np.percentile(height[mask], 90) * 1000.0

            why = self.check(short_mm, long_mm, area_mm2, top_mm)
            if why != '':
                self.rejected.append((mask, short_mm, long_mm, why))
                continue

            # Several blobs pass: keep the one closest to the part's size
            short_error = abs(short_mm - self.short_mm)
            long_error = abs(long_mm - self.long_mm)
            error = max(short_error, long_error)
            if best is None or error < best_error:
                best = (mask, short_mm, long_mm, area_mm2, top_mm)
                best_error = error
        return best

    def check(self, short_mm, long_mm, area_mm2, top_mm):
        """Compare a blob's measurements with the part.

        Input:
            short_mm, long_mm: sides of the rectangle around the blob.
            area_mm2: the blob's area seen from above.
            top_mm: the height of the blob's top face.
        Output:
            '' if the blob can be the whole part, else the reason:
            'size', 'area' or 'height'.
        """
        if abs(short_mm - self.short_mm) > SIDE_TOLERANCE_MM:
            return 'size'
        if abs(long_mm - self.long_mm) > SIDE_TOLERANCE_MM:
            return 'size'
        # A rim or half a face has the wrong area
        if abs(area_mm2 / self.area_mm2 - 1.0) > AREA_TOLERANCE:
            return 'area'
        height_mm = self.height_m * 1000.0
        if abs(top_mm - height_mm) > DEPTH_ERROR_M * 1000.0:
            return 'height'
        return ''

    def flatten(self, points, normal):
        """Flatten 3D points onto the table, as seen from above.

        Input:
            points: N x 3, metres.
            normal: the table's normal.
        Output:
            N x 2 array, millimetres, in the table plane.
        """
        # Two perpendicular directions lying in the table plane
        e1 = np.cross(normal, [0.0, 1.0, 0.0])
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(normal, e1)

        centred = points - points.mean(axis=0)
        return np.column_stack([centred @ e1, centred @ e2]) * 1000.0

    def size_on_table(self, points, normal):
        """Measure a blob as seen from straight above the table.

        Input:
            points: N x 3, the blob's 3D points.
            normal: the table's normal.
        Output:
            (short_mm, long_mm) of the smallest rectangle around it.
        """
        points = points[::max(1, len(points) // 5000)]   # keep ~5000
        flat = self.flatten(points, normal)
        rectangle = cv2.minAreaRect(flat.astype(np.float32))
        width, length = rectangle[1]
        return min(width, length), max(width, length)

    def area_on_table(self, points, normal):
        """Measure the area a blob covers, seen from above the table.

        Input:
            points: N x 3, the blob's 3D points.
            normal: the table's normal.
        Output:
            area in mm2: the grid cells holding at least one point.
        """
        flat = self.flatten(points, normal)
        cells = np.floor(flat / CELL_MM).astype(np.int64)
        cells = cells - cells.min(axis=0)       # start the grid at 0
        rows = cells[:, 0].max() + 1
        cols = cells[:, 1].max() + 1
        grid = np.zeros((rows, cols), np.uint8)
        grid[cells[:, 0], cells[:, 1]] = 1
        return float(grid.sum()) * CELL_MM * CELL_MM

    def expected_pixels(self, frame, u, v):
        """Pixels the part's top face should fill at an image position.

        Uses the table plane, not the depth image.

        Input:
            frame: a Frame.
            u, v: pixel (column, row) at the middle of the part.
        Output:
            number of pixels.
        """
        K = frame.K
        x = (u - K[0, 2]) / K[0, 0]
        y = (v - K[1, 2]) / K[1, 1]
        ray = np.array([x, y, 1.0])
        # Where this pixel's ray meets the plane of the top face
        Z = (self.height_m - frame.d) / (ray @ frame.normal)
        unit = ray / np.linalg.norm(ray)
        cos_view = abs(unit @ frame.normal)     # 1 = straight down
        cos_axis = unit[2]                      # 1 = image centre
        area_m2 = self.area_mm2 / 1.0e6
        return area_m2 * cos_view * K[0, 0] ** 2 / (Z ** 2 * cos_axis)

    def burnt_out(self, frame, mat, table):
        """Tell if a burnt-out object lies on the mat.

        The camera driver gives no depth on burnt-out pixels. If they
        hide more of the part than the area check allows, the part
        cannot be found whole.

        Input:
            frame: a Frame.
            mat: True/False image of the work area.
            table: True/False image of the table pixels.
        Output:
            True if one burnt-out patch is big enough to be the cause.
        """
        grey = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        burnt = (grey >= BURNT_GREY) & mat & ~table
        result = cv2.connectedComponentsWithStats(burnt.astype(np.uint8))
        count, stats, centres = result[0], result[2], result[3]
        for i in range(1, count):
            u, v = centres[i]
            limit = AREA_TOLERANCE * self.expected_pixels(frame, u, v)
            if stats[i, cv2.CC_STAT_AREA] > limit:
                return True
        return False

    def draw(self, frame, detection):
        """Draw the result on the colour image, to check it by eye.

        Input:
            frame: the analysed Frame.
            detection: what detect() returned (may be None).
        Output:
            image with the work area in blue, the kept blob in green
            and the refused blobs in red.
        """
        image = frame.bgr.copy()
        red, green, blue = (0, 0, 255), (0, 255, 0), (255, 0, 0)
        if self.mat is not None:
            contours = cv2.findContours(
                self.mat.astype(np.uint8), cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(image, contours, -1, blue, 3)
        for mask, short_mm, long_mm, why in self.rejected:
            self.draw_blob(image, mask, short_mm, long_mm, why, red)
        if self.reason != '':
            font = cv2.FONT_HERSHEY_SIMPLEX
            text = 'not found: ' + self.reason
            cv2.putText(image, text, (40, 80), font, 2.0, red, 4)
        if detection is not None:
            d = detection
            self.draw_blob(
                image, d.mask, d.short_mm, d.long_mm, 'kept', green)
        return image

    def draw_blob(self, image, mask, short_mm, long_mm, note, colour):
        """Draw one blob's outline, its size in mm and a note.

        Input:
            image: picture to draw on (changed in place).
            mask: True/False image of the blob.
            short_mm, long_mm: the blob's measured sides.
            note: short text, e.g. 'kept' or why it was refused.
            colour: (B, G, R).
        Output:
            nothing.
        """
        contours = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(image, contours, -1, colour, 3)
        x, y = contours[0][0][0]
        text = str(round(short_mm)) + ' x ' + str(round(long_mm))
        text = text + ' mm ' + note
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(image, text, (x, max(30, y - 10)), font, 1.0, colour, 2)


def main():
    """Run the detector on every saved frame and print a summary."""
    frames_dir = os.path.join(ROOT, 'eval', 'frames', CAMERA)
    out_dir = os.path.join(ROOT, 'eval', 'depth_colour', CAMERA)
    os.makedirs(out_dir, exist_ok=True)

    images = sorted(glob.glob(os.path.join(frames_dir, '*_rgb.png')))
    if len(images) == 0:
        print('no frames found in', frames_dir)
        return

    detector = DepthColourDetector(
        PART_WIDTH_MM, PART_LENGTH_MM, PART_HEIGHT_MM, PART_AREA_MM2)
    found = 0
    for image_path in images:
        stem = image_path.replace('_rgb.png', '')
        frame = Frame(stem)
        detection = detector.detect(frame)

        # Check picture, half size
        picture = detector.draw(frame, detection)
        picture = cv2.resize(picture, None, fx=0.5, fy=0.5)
        cv2.imwrite(os.path.join(out_dir, frame.name + '_overlay.png'),
                    picture)

        if detection is None:
            blobs = []
            for mask, short_mm, long_mm, why in detector.rejected:
                blobs.append((round(short_mm), round(long_mm), why))
            print(frame.name, 'not found:', detector.reason,
                  '  refused blobs (mm, why):', blobs)
            continue

        found = found + 1
        detection.save(os.path.join(out_dir, frame.name + '_cloud.npz'))
        print(frame.name, 'found with', detection.method,
              '  size', round(detection.short_mm), 'x',
              round(detection.long_mm), 'mm',
              '  area', round(detection.area_mm2), 'mm2',
              '  top', round(detection.top_mm, 1), 'mm',
              '  points', len(detection.points))

    print()
    print('found in', found, 'of', len(images), 'frames')
    print('pictures and clouds saved in', out_dir)


if __name__ == '__main__':
    main()
