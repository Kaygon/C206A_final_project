#!/usr/bin/env python3
"""Diagnose the depth + colour detector on the saved frames.

For each frame it prints how flat the table reads and what the depth
says at the cover and at its edge, and saves height pictures. The box
around the cover is the cover-sized hole in the table pixels on the
mat; inside it the cover is located from the colour image, so the
numbers do not depend on the detector's blobs being right.

It only reads the saved frames and writes pictures: no ROS, no robot.

Run it from the repository root, on the detector's camera folder or
on a folder of perception/eval/frames given by name:
    python3 perception/eval/hsv_depth/diagnose_depth_colour.py
    python3 perception/eval/hsv_depth/diagnose_depth_colour.py \
        arm_a_wrist_camera_exp30

Pictures go to perception/eval/hsv_depth/diagnose/<folder>/
    frame_XX_height.png       whole image, half size
    frame_XX_height_zoom.png  box around the cover, 3 times
    light blue = table (0 mm)      orange       = about 21 mm
    dark blue  = -10 mm or lower   dark red     = 30 mm or higher
    white      = no usable depth   magenta line = cover seen by colour
"""
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# This file is in perception/eval/hsv_depth: go up two folders
PERCEPTION = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PERCEPTION)

import hsv_depth_detect as detect_file  # noqa: E402
from hsv_depth_detect import Frame, DepthColourDetector  # noqa: E402

# Folder under perception/eval/frames: the detector's camera, or the
# name given on the command line.
FOLDER = detect_file.CAMERA
if len(sys.argv) > 1:
    FOLDER = sys.argv[1]

# Same part as the detector, so both always agree
PART_WIDTH_MM = detect_file.PART_WIDTH_MM
PART_LENGTH_MM = detect_file.PART_LENGTH_MM
PART_HEIGHT_MM = detect_file.PART_HEIGHT_MM
PART_AREA_MM2 = detect_file.PART_AREA_MM2

# Room kept around the cover when its box is found, in pixels
BOX_MARGIN = 40

# Same limits as DepthColourDetector.detect, to see what it sees
TABLE_LIMIT_M = detect_file.DEPTH_ERROR_M
RAISED_LOW_M = detect_file.DEPTH_ERROR_M
RAISED_HIGH_M = PART_HEIGHT_MM / 1000.0 + detect_file.DEPTH_ERROR_M


def cover_from_colour(bgr, box):
    """Find the cover inside its box from brightness only.

    Input:
        bgr: colour image.
        box: (left, top, right, bottom) around the cover, from
            find_box.
    Output:
        (cover, outline): two True/False images. cover is shrunk by
        4 pixels to stay off the edges; outline is the full blob.
    """
    left, top, right, bottom = box
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    patch = grey[top:bottom, left:right]

    # Otsu: picks the level that best splits bright cover / dark mat
    method = cv2.THRESH_BINARY + cv2.THRESH_OTSU
    bright = cv2.threshold(patch, 0, 255, method)[1]

    result = cv2.connectedComponentsWithStats(bright)
    count, labels, stats = result[0], result[1], result[2]
    outline = np.zeros(grey.shape, np.uint8)
    if count < 2:
        return outline > 0, outline > 0
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    outline[top:bottom, left:right] = (labels == biggest) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cover = cv2.erode(outline, kernel)
    return cover > 0, outline > 0


def grow(mask, pixels):
    """Make a True/False image bigger by a number of pixels.

    Input:
        mask: True/False image.
        pixels: how far to grow it.
    Output:
        the grown True/False image.
    """
    size = 2 * pixels + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def percent(part, whole):
    """Share of part in whole, as text.

    Input:
        part, whole: two counts.
    Output:
        text such as ' 42.0%'.
    """
    return '%5.1f%%' % (100.0 * part / max(1, whole))


def percentiles_mm(values_m, levels):
    """Percentiles of some heights, as text in millimetres.

    Input:
        values_m: heights in metres.
        levels: list of percentiles, e.g. [5, 50, 95].
    Output:
        text such as 'p05  -1.2  p50  +0.1  p95  +1.4'.
    """
    if len(values_m) == 0:
        return 'no values'
    parts = []
    for level in levels:
        value = np.percentile(values_m, level) * 1000.0
        parts.append('p%02d %+6.1f' % (level, value))
    return '  '.join(parts)


def print_depth_kinds(depth, mask):
    """Print what kind of depth values a region holds.

    Input:
        depth: depth image, metres.
        mask: True/False image of the region.
    Output:
        nothing, prints one line.
    """
    values = depth[mask]
    total = len(values)
    finite = np.isfinite(values)
    usable = finite & (values > 0.05) & (values < 1.5)
    print('    depth: usable', percent(usable.sum(), total),
          ' NaN', percent(np.isnan(values).sum(), total),
          ' +inf', percent(np.isposinf(values).sum(), total),
          ' -inf', percent(np.isneginf(values).sum(), total),
          ' other', percent((finite & ~usable).sum(), total))


def print_grid(height, table):
    """Print the median table height in a 3 x 3 grid of the image.

    Input:
        height: height above the table per pixel, metres.
        table: True/False image of the table pixels.
    Output:
        nothing, prints three lines in millimetres.
    """
    rows, cols = height.shape
    for i in range(3):
        cells = []
        for j in range(3):
            r0, r1 = rows * i // 3, rows * (i + 1) // 3
            c0, c1 = cols * j // 3, cols * (j + 1) // 3
            chosen = table[r0:r1, c0:c1]
            if chosen.sum() < 500:
                cells.append('   --')
                continue
            values = height[r0:r1, c0:c1][chosen]
            cells.append('%+5.1f' % (np.median(values) * 1000.0))
        print('      ' + '   '.join(cells))


def height_picture(height, valid, outline, box):
    """Draw the height above the table as colours.

    Input:
        height: height per pixel, metres (NaN where no depth).
        valid: True where depth is usable.
        outline: True/False image of the cover seen by colour.
        box: the box around the cover, from find_box.
    Output:
        (overview, zoom): the whole image at half size, and the box
        around the cover at 3 times.
    """
    low, high = -0.010, 0.030
    scaled = (np.nan_to_num(height) - low) / (high - low)
    grey = (np.clip(scaled, 0.0, 1.0) * 255).astype(np.uint8)
    picture = cv2.applyColorMap(grey, cv2.COLORMAP_JET)
    picture[~valid] = (255, 255, 255)

    magenta = (255, 0, 255)
    contours = cv2.findContours(
        outline.astype(np.uint8), cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE)[0]
    left, top, right, bottom = box

    # Zoom: thin line, no smoothing, so each edge pixel stays visible
    zoom = picture.copy()
    cv2.drawContours(zoom, contours, -1, magenta, 1)
    zoom = cv2.resize(zoom[top:bottom, left:right], None, fx=3, fy=3,
                      interpolation=cv2.INTER_NEAREST)

    cv2.drawContours(picture, contours, -1, magenta, 2)
    cv2.rectangle(picture, (left, top), (right, bottom), magenta, 1)
    return cv2.resize(picture, None, fx=0.5, fy=0.5), zoom


def find_box(frame, detector, valid, height):
    """Find a box around the cover without typing it by hand.

    Objects lying on the mat are holes in the table pixels. The cover
    is the hole whose pixel count is closest to what the top face
    should fill there. Depth on the cover is not used, so this also
    works when the cover is burnt out.

    Input:
        frame: a Frame.
        detector: a DepthColourDetector (for its helper methods).
        valid: True where depth is usable.
        height: height above the table per pixel, metres.
    Output:
        (left, top, right, bottom) in pixels, or None if no hole has
        between half and twice the expected pixels.
    """
    table = valid & (np.abs(height) < TABLE_LIMIT_M)
    mat = detector.work_area(table)
    if mat is None:
        return None
    holes = (mat & ~table).astype(np.uint8)
    result = cv2.connectedComponentsWithStats(holes)
    count, stats, centres = result[0], result[2], result[3]

    best = None
    best_ratio = 2.0
    for i in range(1, count):
        u, v = centres[i]
        expected = detector.expected_pixels(frame, u, v)
        ratio = stats[i, cv2.CC_STAT_AREA] / expected
        ratio = max(ratio, 1.0 / ratio)
        if ratio < best_ratio:
            best = i
            best_ratio = ratio
    if best is None:
        return None

    rows, cols = height.shape
    left = int(stats[best, cv2.CC_STAT_LEFT])
    top = int(stats[best, cv2.CC_STAT_TOP])
    right = left + int(stats[best, cv2.CC_STAT_WIDTH])
    bottom = top + int(stats[best, cv2.CC_STAT_HEIGHT])
    return (max(0, left - BOX_MARGIN), max(0, top - BOX_MARGIN),
            min(cols, right + BOX_MARGIN), min(rows, bottom + BOX_MARGIN))


def print_edge(detector, frame, xyz, outline, valid, height):
    """Print how the depth behaves at the cover's edge.

    First the height in rings outside the outline seen by colour: a
    sharp edge drops to 0 mm at once, a smeared edge shows heights in
    between. Then the size of the raised points around the cover for
    several lowest heights: if the extra millimetres come from heights
    in between, the size falls to the part's as the limit rises.

    Input:
        detector: a DepthColourDetector (for its helper methods).
        frame: a Frame.
        xyz: 3D point per pixel.
        outline: True/False image of the cover seen by colour.
        valid: True where depth is usable.
        height: height above the table per pixel, metres.
    Output:
        nothing, prints two tables.
    """
    outside = (~outline).astype(np.uint8)
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
    print('  EDGE (rings outside the colour outline, in pixels)')
    for near, far in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 24)]:
        ring = (distance > near) & (distance <= far)
        print('    %2d to %2d: usable' % (near, far),
              percent((ring & valid).sum(), ring.sum()),
              ' height mm:',
              percentiles_mm(height[ring & valid], [10, 50, 90]))

    print('  SIZE of the raised points around the cover,'
          ' by lowest height kept')
    around = grow(outline, BOX_MARGIN) & valid
    around = around & (height < RAISED_HIGH_M)
    top_low = PART_HEIGHT_MM / 1000.0 - detect_file.DEPTH_ERROR_M
    for low in [RAISED_LOW_M, 0.010, top_low]:
        points = xyz[around & (height > low)]
        if len(points) < detect_file.MIN_PIXELS:
            print('    above %2.0f mm: too few points' % (low * 1000.0))
            continue
        short_mm, long_mm = detector.size_on_table(points, frame.normal)
        area_mm2 = detector.area_on_table(points, frame.normal)
        print('    above %2.0f mm: %3.0f x %3.0f mm   area %5.0f mm2'
              % (low * 1000.0, short_mm, long_mm, area_mm2))


def report(frame, detector, out_dir):
    """Print the diagnosis of one frame and save its height picture.

    Input:
        frame: a Frame.
        detector: a DepthColourDetector (for its helper methods).
        out_dir: folder for the picture.
    Output:
        nothing.
    """
    depth = frame.depth
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 1.5)
    with np.errstate(invalid='ignore'):
        xyz = detector.depth_to_points(depth, frame.K)
    # Only pixels with usable depth enter the product (no overflow)
    height = np.full(depth.shape, np.nan)
    height[valid] = xyz[valid] @ frame.normal + frame.d

    box = find_box(frame, detector, valid, height)
    if box is None:
        print()
        print('=====', frame.name, '=====')
        print('  no cover-sized object on the mat: cut by the image'
              ' edge, or outside the mat')
        return
    cover, outline = cover_from_colour(frame.bgr, box)
    near_cover = grow(outline, 60)
    ring = near_cover & ~grow(outline, 20)      # mat just around it

    print()
    print('=====', frame.name, '=====')
    print('  whole image: usable depth', percent(valid.sum(), valid.size))

    # Table: everything within 30 mm of the plane, away from the cover
    band = valid & (np.abs(height) < 0.030) & ~near_cover
    levels = [1, 5, 25, 50, 75, 95, 99]
    print('  TABLE (pixels within 30 mm of the plane, cover excluded)')
    print('    share of usable pixels', percent(band.sum(), valid.sum()))
    print('    height mm:', percentiles_mm(height[band], levels))
    inside = (np.abs(height[band]) < TABLE_LIMIT_M).sum()
    above = (height[band] > RAISED_LOW_M).sum()
    limit_mm = TABLE_LIMIT_M * 1000.0
    print('    within %.0f mm' % limit_mm, percent(inside, band.sum()),
          '  above %.0f mm' % limit_mm, percent(above, band.sum()))
    print('    median height mm in a 3 x 3 grid of the image:')
    print_grid(height, band)

    print('  MAT RING around the cover (20 to 60 pixels outside it)')
    print_depth_kinds(depth, ring)
    print('    height mm:',
          percentiles_mm(height[ring & valid], [5, 25, 50, 75, 95]))

    print('  COVER (seen by colour, 4 pixels off its edge)')
    if cover.sum() == 0:
        print('    not found by colour in the box')
    else:
        rows, cols = np.nonzero(outline)
        pixels = detector.expected_pixels(
            frame, cols.mean(), rows.mean())
        # The colour outline also holds the visible side wall
        print('    pixels by colour', int(outline.sum()),
              '  expected for the top face', int(pixels))
        grey = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        burnt = (grey[cover] >= 250).sum()
        print('    burnt-out pixels (grey 250 or more)',
              percent(burnt, cover.sum()))
        print('    grey level: p50 %3.0f   p99 %3.0f   (255 = burnt out)'
              % (np.percentile(grey[cover], 50),
                 np.percentile(grey[cover], 99)))
        print_depth_kinds(depth, cover)
        print('    height mm:',
              percentiles_mm(height[cover & valid], [5, 25, 50, 75, 95]))

        raised = valid & (height > RAISED_LOW_M) & (height < RAISED_HIGH_M)
        in_band = (cover & raised).sum()
        print('    in the detector height band (%.0f to %.0f mm)'
              % (RAISED_LOW_M * 1000.0, RAISED_HIGH_M * 1000.0),
              percent(in_band, cover.sum()))

        table = valid & (np.abs(height) < TABLE_LIMIT_M)
        if table.sum() > 0:
            different = detector.colour_mask(frame.bgr, table)
            coloured = (cover & different).sum()
            both = (cover & different & raised).sum()
            print('    colour differs from the table',
                  percent(coloured, cover.sum()),
                  '  height and colour together',
                  percent(both, cover.sum()))
        else:
            print('    no table pixels: colour test skipped')
        print_edge(detector, frame, xyz, outline, valid, height)

    overview, zoom = height_picture(height, valid, outline, box)
    cv2.imwrite(os.path.join(out_dir, frame.name + '_height.png'),
                overview)
    cv2.imwrite(os.path.join(out_dir, frame.name + '_height_zoom.png'),
                zoom)


def main():
    """Run the diagnosis on every saved frame of the folder."""
    frames_dir = os.path.join(PERCEPTION, 'eval', 'frames', FOLDER)
    out_dir = os.path.join(HERE, 'diagnose', FOLDER)
    os.makedirs(out_dir, exist_ok=True)

    images = sorted(glob.glob(os.path.join(frames_dir, '*_rgb.png')))
    if len(images) == 0:
        print('no frames found in', frames_dir)
        return

    detector = DepthColourDetector(
        PART_WIDTH_MM, PART_LENGTH_MM, PART_HEIGHT_MM, PART_AREA_MM2)
    for image_path in images:
        frame = Frame(image_path.replace('_rgb.png', ''))
        report(frame, detector, out_dir)

    print()
    print('height pictures saved in', out_dir)


if __name__ == '__main__':
    main()
