#!/usr/bin/env python3
"""Make a printable US Letter PDF of the table markers (IDs 0-3, labeled corners) for the
overview camera calibration.
Print at 100% / "Actual size" (no "fit to page"), then check the 100 mm ruler line."""
import os

import cv2
from PIL import Image, ImageDraw, ImageFont

import calib_common as cc

DPI = 600
PAGE_MM = (215.9, 279.4)


def mm(value):
    return int(round(value / 25.4 * DPI))


def marker_image(dictionary, marker_id, size_px):
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    return cv2.aruco.drawMarker(dictionary, marker_id, size_px)


def font(size_mm):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]:
        if os.path.exists(path):
            return ImageFont.truetype(path, mm(size_mm))
    return ImageFont.load_default()


def new_page():
    page = Image.new("L", (mm(PAGE_MM[0]), mm(PAGE_MM[1])), 255)
    return page, ImageDraw.Draw(page)


def ruler(draw, x_mm, y_mm):
    draw.line([(mm(x_mm), mm(y_mm)), (mm(x_mm + 100), mm(y_mm))], fill=0, width=mm(0.4))
    for end in (x_mm, x_mm + 100):
        draw.line([(mm(end), mm(y_mm - 3)), (mm(end), mm(y_mm + 3))], fill=0, width=mm(0.4))
    draw.text((mm(x_mm + 102), mm(y_mm - 2.5)), "100 mm: check after printing", fill=0, font=font(3.5))


def table_markers(config, dictionary):
    size = config["overview_marker_size_m"] * 1000
    pages = []
    for first in (0, 2):
        page, draw = new_page()
        for slot, marker_id in enumerate((first, first + 1)):
            x0 = (PAGE_MM[0] - size) / 2
            y0 = 22 + slot * (size + 28)
            page.paste(Image.fromarray(marker_image(dictionary, marker_id, mm(size))), (mm(x0), mm(y0)))
            corner_xy = [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)]
            offsets = [(-7, -7), (3, -7), (3, 2), (-7, 2)]
            for corner, ((cx, cy), (dx, dy)) in enumerate(zip(corner_xy, offsets)):
                draw.text((mm(cx + dx), mm(cy + dy)), str(corner), fill=0, font=font(5))
            draw.text((mm(x0 + size + 8), mm(y0 + size / 2 - 3)), f"ID {marker_id}", fill=0, font=font(6))
        ruler(draw, 20, PAGE_MM[1] - 14)
        draw.text((mm(20), mm(8)), f"Table markers, {config['dictionary']}, {size:.0f} mm. "
                  "Corner numbers = ArUco corner order.", fill=0, font=font(3.5))
        pages.append(page)
    return pages


def save(pages, name):
    path = os.path.join(cc.FOLDER, name)
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=DPI)
    print(f"wrote {path}")


def main():
    config = cc.load_config()
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config["dictionary"]))
    save(table_markers(config, dictionary), "print_table_markers.pdf")


if __name__ == "__main__":
    main()
