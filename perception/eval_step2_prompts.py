#!/usr/bin/env python3
"""Step 2: which text prompt makes SAM3 return the ignition cover, and only the ignition cover?

Reads the frames saved by save_frames.py (Step 1). For every frame and every prompt it runs SAM3
on the FULL frame, then decides for each returned mask:

    gripper  more than --gripper-overlap of the mask lies in the fixed gripper region (bottom
             centre of the image), or the mask is mostly neon yellow            -> rejected
    shape    the mask is not one compact blob (solidity = area / convex hull area) -> rejected
    size     the footprint in millimetres does not match --size-mm within --size-tol -> rejected
    kept     everything else

The part is a 74 x 98 mm shell, 14 mm tall. Seen from the side, its outline in the image is the
top face PLUS the visible side wall, so one plane is not enough to measure it:
    outline put on the top plane (table + height)  = top face + wall  -> too big by height*tan(view)
    outline put on the table                       = base + "shadow" of the top -> too big the other way
    the part common to both                        = the footprint (exact for a straight-walled part
                                                     whose mask includes the wall)
If SAM3 masks only the top face, the top-plane outline is the right one instead. The script cannot
know which case it is, so the size test passes when the real size lies between the two numbers
(footprint .. top outline), each widened by --size-tol. In a top-down view both numbers are equal.
Height above the table from the depth image is printed only, never used to decide.

Per frame and prompt the report gives:
    cover    yes = at least one mask is kept; the kept mask with the best score is taken as the cover
    score    SAM3 score of that mask
    FP       every other mask SAM3 returned (gripper, background, ...), before the filters
    FP kept  the false positives that also pass the filters (these would reach the robot)
"cover = yes" is decided by size and shape, not by a hand label: check the overlays once.

Offline: reads files, uses the GPU, no ROS, does not talk to cameras or arms.

Every frame uses its OWN camera_info.yaml (K and table plane), so the camera may move between
frames. The gripper region is per camera (GRIPPER_POLYGONS).

Usage (from the repository root):
    python3 perception/eval_step2_prompts.py
    python3 perception/eval_step2_prompts.py --tiles      # only if the full frame fails
    (defaults: --camera arm_a_wrist_camera --size-mm 74 98 --height-mm 14, prompts = DEFAULT_PROMPTS)
Output: perception/eval/step2/<camera>/<full|tiles>/  (overlays, detections.csv)
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from huggingface_hub import hf_hub_download
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPTS = ["metal cover with mounting holes", "metal cover", "metal plate"]
STEEP_TILT_DEG = 40.0  # frames tilted more than this are marked * and counted separately

# Gripper region (fingers + housing) per camera, in pixels of a 1920x1200 image, read off the
# saved frames. The gripper does NOT sit at the same pixels on the two arms. Each polygon is drawn
# in blue on every overlay: check it there.
GRIPPER_POLYGONS = {
    # from perception/eval/frames/arm_a_wrist_camera frames 00, 05, 08
    "arm_a_wrist_camera": [[975, 780], [1150, 785], [1380, 935], [1450, 990], [1590, 1010], [1650, 1090],
                           [1720, 1200], [770, 1200], [800, 1040], [860, 1000], [880, 940]],
    # from the (now deleted) arm_b frames
    "arm_b_wrist_camera": [[940, 840], [1130, 845], [1380, 1000], [1560, 1080], [1600, 1200],
                           [750, 1200], [790, 1060], [820, 1010]],
}


def load_frames(folder):
    frames = []
    for rgb_path in sorted(folder.glob("frame_*_rgb.png")):
        stem = rgb_path.name[: -len("_rgb.png")]
        with open(folder / f"{stem}_camera_info.yaml") as f:
            info = yaml.safe_load(f)
        frames.append({
            "stem": stem,
            "bgr": cv2.imread(str(rgb_path), cv2.IMREAD_COLOR),
            "depth": np.load(folder / f"{stem}_depth.npy"),
            "K": np.array(info["K"], dtype=np.float64),
            "plane": info.get("table_plane"),
            "size": (info["width"], info["height"]),
        })
    return frames


def run_sam(processor, pil_image, prompts):
    """-> ({prompt: [(mask bool HxW, score)]}, encode seconds, mean seconds per prompt)"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    state = processor.set_image(pil_image)
    torch.cuda.synchronize()
    t_encode = time.perf_counter() - t0
    results, t_prompts = {}, []
    for prompt in prompts:
        if hasattr(processor, "reset_all_prompts"):
            processor.reset_all_prompts(state)
        t0 = time.perf_counter()
        output = processor.set_text_prompt(state=state, prompt=prompt)
        torch.cuda.synchronize()
        t_prompts.append(time.perf_counter() - t0)
        masks = (output["masks"] > 0.5).cpu().numpy()
        scores = output["scores"].detach().float().cpu().numpy()
        results[prompt] = [(np.squeeze(m).astype(bool), float(s)) for m, s in zip(masks, scores)]
    return results, t_encode, float(np.mean(t_prompts))


def run_sam_tiled(processor, pil_image, prompts, fraction=0.6):
    """2 x 2 overlapping tiles. A mask cut by an inner tile edge is dropped: the neighbouring
    tile sees that object whole as long as it is smaller than the overlap."""
    W, H = pil_image.size
    tw, th = int(W * fraction), int(H * fraction)
    results = {p: [] for p in prompts}
    t_encode = t_prompt = 0.0
    for x0 in (0, W - tw):
        for y0 in (0, H - th):
            tile_results, te, tp = run_sam(processor, pil_image.crop((x0, y0, x0 + tw, y0 + th)), prompts)
            t_encode += te
            t_prompt += tp
            for prompt, detections in tile_results.items():
                for mask, score in detections:
                    cut = ((x0 > 0 and mask[:, :2].any()) or (x0 + tw < W and mask[:, -2:].any())
                           or (y0 > 0 and mask[:2].any()) or (y0 + th < H and mask[-2:].any()))
                    if cut:
                        continue
                    full = np.zeros((H, W), dtype=bool)
                    full[y0 : y0 + th, x0 : x0 + tw] = mask
                    results[prompt].append((full, score))
    return results, t_encode, t_prompt


def drop_duplicates(detections, iou_limit=0.7):
    kept = []
    for mask, score in sorted(detections, key=lambda d: -d[1]):
        area = mask.sum()
        if area == 0:
            continue
        if all((mask & other).sum() / max(1, (mask | other).sum()) < iou_limit for other, _ in kept):
            kept.append((mask, score))
    return kept


def pixels_to_plane_mm(uv, K, plane, lift_m=0.0):
    """Intersect pixel rays with the plane lift_m above the table (towards the camera);
    return 2-D coordinates in that plane, in mm."""
    normal, d = np.array(plane["normal"]), plane["d"]
    rays = np.column_stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))])
    points = rays * ((lift_m - d) / (rays @ normal))[:, None]
    e1 = np.cross(normal, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    return 1000.0 * np.column_stack([points @ e1, points @ e2])


def rect_sides(points):
    (_, _), (side_a, side_b), _ = cv2.minAreaRect(points)
    return float(min(side_a, side_b)), float(max(side_a, side_b))


def measure(mask, frame, gripper_mask, yellow_mask, height_m):
    pixels = int(mask.sum())
    vs, us = np.nonzero(mask)
    m = {
        "pixels": pixels,
        "u": float(us.mean()), "v": float(vs.mean()),
        "gripper_frac": float((mask & gripper_mask).sum() / pixels),
        "yellow_frac": float((mask & yellow_mask).sum() / pixels),
        "short_mm": np.nan, "long_mm": np.nan, "top_short_mm": np.nan, "top_long_mm": np.nan,
        "area_mm2": np.nan, "solidity": np.nan, "height_mm": np.nan, "view_deg": np.nan,
        "main_blob_frac": np.nan,
    }
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    m["main_blob_frac"] = float(cv2.contourArea(contour) / max(1.0, sum(cv2.contourArea(c) for c in contours)))
    plane = frame["plane"]
    if plane is None or len(contour) < 5:
        return m
    K, normal = frame["K"], np.array(plane["normal"])
    # Angle between the line of sight to the mask centre and the table normal (0 = straight down).
    ray = np.array([(m["u"] - K[0, 2]) / K[0, 0], (m["v"] - K[1, 2]) / K[1, 1], 1.0])
    m["view_deg"] = float(np.degrees(np.arccos(abs(ray @ normal) / np.linalg.norm(ray))))

    uv = contour[:, 0, :].astype(np.float64)
    on_top = pixels_to_plane_mm(uv, K, plane, height_m).astype(np.float32)
    hull_top = cv2.convexHull(on_top)
    area, hull_area = float(cv2.contourArea(on_top)), float(cv2.contourArea(hull_top))
    m["solidity"] = area / hull_area if hull_area > 0 else np.nan
    m["top_short_mm"], m["top_long_mm"] = rect_sides(on_top)
    m["short_mm"], m["long_mm"], m["area_mm2"] = m["top_short_mm"], m["top_long_mm"], hull_area
    if height_m > 0:
        # Footprint = what the outline on the top plane and the outline on the table have in common.
        hull_table = cv2.convexHull(pixels_to_plane_mm(uv, K, plane, 0.0).astype(np.float32))
        common_area, common = cv2.intersectConvexConvex(hull_table, hull_top)
        if common is not None and len(common) >= 3 and common_area > 0:
            m["short_mm"], m["long_mm"] = rect_sides(common)
            m["area_mm2"] = float(common_area)
    # Height above the table from the depth image (information only).
    z = frame["depth"][vs, us]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() > 20:
        z = z[ok].astype(np.float64)
        points = np.column_stack([(us[ok] - K[0, 2]) * z / K[0, 0], (vs[ok] - K[1, 2]) * z / K[1, 1], z])
        m["height_mm"] = float(1000.0 * np.median(points @ normal + plane["d"]))
    return m


def verdict(m, args):
    if m["gripper_frac"] > args.gripper_overlap or m["yellow_frac"] > 0.05:
        return "gripper"
    if not np.isfinite(m["solidity"]):
        return "no_plane"
    if m["solidity"] < args.min_solidity or m["main_blob_frac"] < 0.9:
        return "shape"
    if not args.no_size_filter:
        for real, low, high in zip(sorted(args.size_mm), (m["short_mm"], m["long_mm"]),
                                   (m["top_short_mm"], m["top_long_mm"])):
            if not (min(low, high) - args.size_tol * real <= real <= max(low, high) + args.size_tol * real):
                return "size"
    return "kept"


def size_text(m):
    """'74 x 98' or, when footprint and top outline differ, '74-86 x 97-99'."""
    def one(low, high):
        return f"{low:.0f}" if round(low) == round(high) else f"{low:.0f}-{high:.0f}"
    if not np.isfinite(m["short_mm"]):
        return "?"
    return f"{one(m['short_mm'], m['top_short_mm'])} x {one(m['long_mm'], m['top_long_mm'])}"


def save_overlay(path, frame, rows, masks, gripper_polygon):
    image = frame["bgr"].copy()
    for row, mask in zip(rows, masks):
        colour = np.array((0, 220, 0) if row["verdict"] == "kept" else (0, 0, 255))
        image[mask] = (0.5 * image[mask] + 0.5 * colour).astype(np.uint8)
    cv2.polylines(image, [gripper_polygon], True, (255, 120, 0), 2)
    for row in rows:
        text = f"{row['verdict']} {row['score']:.2f} {size_text(row)} mm"
        colour = (0, 220, 0) if row["verdict"] == "kept" else (0, 0, 255)
        position = (int(row["u"]) - 120, int(row["v"]))
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])


def med(values):
    values = [v for v in values if np.isfinite(v)]
    return float(np.median(values)) if values else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-root", default=str(HERE / "eval" / "frames"))
    parser.add_argument("--camera", default="arm_a_wrist_camera", choices=sorted(GRIPPER_POLYGONS),
                        help="selects the gripper polygon and, unless --set is given, the frame folder")
    parser.add_argument("--set", default=None, help="frame folder under --frames-root (default: the camera name)")
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument("--threshold", type=float, default=0.3, help="SAM3 confidence threshold")
    parser.add_argument("--size-mm", nargs=2, type=float, default=[74.0, 98.0], metavar=("W", "L"),
                        help="real footprint of the part")
    parser.add_argument("--height-mm", "--thickness-mm", dest="height_mm", type=float, default=14.0,
                        help="real height of the part above the table")
    parser.add_argument("--no-size-filter", action="store_true", help="only check gripper and shape")
    parser.add_argument("--size-tol", type=float, default=0.15, help="allowed relative error per side")
    parser.add_argument("--min-solidity", type=float, default=0.90)
    parser.add_argument("--gripper-overlap", type=float, default=0.20)
    parser.add_argument("--tiles", action="store_true", help="2x2 overlapping tiles instead of the full frame")
    parser.add_argument("--out", default=str(HERE / "eval" / "step2"))
    args = parser.parse_args()

    mode = "tiles" if args.tiles else "full"
    set_names = [args.set or args.camera]
    out = Path(args.out) / set_names[0] / mode
    out.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA unavailable"
    checkpoint = hf_hub_download(repo_id="facebook/sam3", filename="sam3.pt", local_files_only=True)
    print("Loading SAM3...")
    model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device="cuda", eval_mode=True)
    processor = Sam3Processor(model, confidence_threshold=args.threshold)

    print(f"camera: {args.camera}   frames: {Path(args.frames_root) / set_names[0]}   part height: {args.height_mm} mm")
    print(f"mode: {mode}   threshold: {args.threshold}   "
          + ("SIZE FILTER OFF: only gripper and shape are checked" if args.no_size_filter else
             f"size filter: {min(args.size_mm):.0f} x {max(args.size_mm):.0f} mm +-{100 * args.size_tol:.0f}%"))

    all_rows, summary, timings, frame_info = [], {}, [], []
    for set_name in set_names:
        frames = load_frames(Path(args.frames_root) / set_name)
        if not frames:
            print(f"\n{set_name}: no frames found, skipped")
            continue
        print(f"\n=== {set_name}: {len(frames)} frames ===")
        for frame in frames:
            h, w = frame["bgr"].shape[:2]
            if (w, h) != tuple(frame["size"]):
                print(f"WARNING {frame['stem']}: image is {w}x{h} but camera_info says {frame['size']}; mm values are wrong")
            polygon = np.round(np.array(GRIPPER_POLYGONS[args.camera]) * [w / 1920.0, h / 1200.0]).astype(np.int32)
            plane = frame["plane"]
            frame_info.append((frame["stem"], frame["K"][0, 0], plane))
            print(f"--- {frame['stem']}: fx {frame['K'][0, 0]:.1f}  " + (
                f"table {plane['distance_m']:.3f} m  tilt {plane['tilt_deg']:.0f} deg  "
                f"plane inliers {100 * plane['inlier_fraction']:.0f}%" if plane else "NO TABLE PLANE: no mm, nothing kept"))
            gripper_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(gripper_mask, [polygon], 1)
            gripper_mask = gripper_mask.astype(bool)
            hsv = cv2.cvtColor(frame["bgr"], cv2.COLOR_BGR2HSV)
            yellow_mask = (hsv[..., 0] > 20) & (hsv[..., 0] < 40) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)

            pil = Image.fromarray(cv2.cvtColor(frame["bgr"], cv2.COLOR_BGR2RGB))
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                results, t_encode, t_prompt = (run_sam_tiled if args.tiles else run_sam)(processor, pil, args.prompts)
            timings.append((t_encode, t_prompt))

            for prompt in args.prompts:
                detections = drop_duplicates(results[prompt])
                rows = []
                for index, (mask, score) in enumerate(detections):
                    row = {"set": set_name, "frame": frame["stem"], "prompt": prompt, "index": index, "score": score}
                    row.update(measure(mask, frame, gripper_mask, yellow_mask, args.height_mm / 1000.0))
                    row["verdict"] = verdict(row, args)
                    rows.append(row)
                all_rows += rows
                summary.setdefault((set_name, prompt), []).append(rows)
                save_overlay(out / prompt.replace(" ", "_") / f"{frame['stem']}.jpg",
                             frame, rows, [mask for mask, _ in detections], polygon)
                kept = [r for r in rows if r["verdict"] == "kept"]
                rejected = Counter(r["verdict"] for r in rows if r["verdict"] != "kept")
                line = f"{frame['stem']}  {prompt:32s} raw {len(rows)}  kept {len(kept)}"
                if rejected:
                    line += "  rejected " + ", ".join(f"{n} {reason}" for reason, n in sorted(rejected.items()))
                for r in kept:
                    line += (f"  | score {r['score']:.2f}  {size_text(r)} mm  solidity {r['solidity']:.2f}  "
                             f"height {r['height_mm']:+.1f} mm  at ({r['u']:.0f},{r['v']:.0f})")
                print(line)

    if not all_rows and not summary:
        print("nothing processed")
        return

    with open(out / "detections.csv", "w", newline="") as f:
        fields = ["set", "frame", "prompt", "index", "verdict", "score", "pixels", "u", "v", "view_deg", "short_mm", "long_mm",
                  "top_short_mm", "top_long_mm", "area_mm2", "solidity", "height_mm", "main_blob_frac",
                  "gripper_frac", "yellow_frac"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    def steep(plane):
        return plane is not None and plane["tilt_deg"] >= STEEP_TILT_DEG

    print(f"\n=== PER FRAME   (* = steep view, camera tilt >= {STEEP_TILT_DEG:.0f} deg) ===")
    print("cover = a mask passes the filters (best score taken)   view = angle of sight to that mask, 0 = straight down")
    print("size = footprint..top outline, mm   FP = other masks SAM3 returned   FP kept = FP that also pass the filters")
    totals = []
    for prompt in args.prompts:
        print(f'\nprompt "{prompt}"')
        print(f"  {'frame':9s} {'tilt':>5s}  {'cover':5s} {'score':>5s} {'view':>4s}  {'size mm':15s} {'height':>6s} "
              f"{'FP':>3s} {'FP kept':>7s}  rejected masks")
        found, scores, fp_all, fp_kept_all, frames_fp_kept = [], [], 0, 0, 0
        for (stem, _, plane), rows in zip(frame_info, summary[(set_names[0], prompt)]):
            kept = sorted((r for r in rows if r["verdict"] == "kept"), key=lambda r: -r["score"])
            rejected = Counter(r["verdict"] for r in rows if r["verdict"] != "kept")
            fp, fp_kept = len(rows) - bool(kept), max(0, len(kept) - 1)
            tilt = f"{plane['tilt_deg']:4.0f}{'*' if steep(plane) else ' '}" if plane else "    -"
            cover = (f"{'yes':5s} {kept[0]['score']:5.2f} {kept[0]['view_deg']:4.0f}  {size_text(kept[0]):15s} "
                     f"{kept[0]['height_mm']:+6.1f}" if kept else f"{'NO':5s} {'-':>5s} {'-':>4s}  {'-':15s} {'-':>6s}")
            print(f"  {stem:9s} {tilt}  {cover} {fp:3d} {fp_kept:7d}  "
                  + ", ".join(f"{n} {reason}" for reason, n in sorted(rejected.items())))
            found.append((bool(kept), steep(plane)))
            scores += [kept[0]["score"]] if kept else []
            fp_all, fp_kept_all, frames_fp_kept = fp_all + fp, fp_kept_all + fp_kept, frames_fp_kept + (fp_kept > 0)
        totals.append((prompt, found, scores, fp_all, fp_kept_all, frames_fp_kept))

    print("\n=== COMPARISON ===")
    print(f"{'prompt':32s} {'cover found':>11s} {'steep*':>6s} {'score median':>12s} {'score min':>9s} "
          f"{'FP total':>8s} {'FP kept':>7s} {'frames with FP kept':>19s}")
    good = []
    for prompt, found, scores, fp_all, fp_kept_all, frames_fp_kept in totals:
        n, n_steep = len(found), sum(s for _, s in found)
        print(f"{prompt:32s} {f'{sum(f for f, _ in found)}/{n}':>11s} "
              f"{f'{sum(f and s for f, s in found)}/{n_steep}':>6s} "
              f"{med(scores):12.2f} {min(scores) if scores else float('nan'):9.2f} "
              f"{fp_all:8d} {fp_kept_all:7d} {frames_fp_kept:19d}")
        if all(f for f, _ in found) and fp_kept_all == 0:
            good.append(prompt)

    encode, per_prompt = np.mean(timings, axis=0)
    print(f"\ntime per frame: image encoding {encode:.2f} s, each prompt {per_prompt:.3f} s"
          + ("  (sum over 4 tiles)" if args.tiles else ""))
    print("prompts with the cover found in EVERY frame and no FP kept:", ", ".join(good) if good else "none")
    if args.no_size_filter:
        print("NOTE: size filter off, so 'cover = yes' only means: not the gripper, and one compact blob.")
    if not good and not args.tiles:
        print("No prompt passed on the full frame. Look at the overlays first; then rerun with --tiles.")
    print("overlays and detections.csv:", out)


if __name__ == "__main__":
    main()
