"""IRIS Dissection — run vehicle detection and empty-spot detection
INDEPENDENTLY, on the same image, with totally different mechanisms.

If both detectors are correct, every parking spot in the image is either:
   (a) a vehicle the vehicle-detector found, or
   (b) an empty stall the empty-detector found.

If they disagree, we've isolated where the mistake is:
   • vehicle detector misses a car           → image has a "phantom empty"
   • vehicle detector hallucinates           → image has a "phantom vehicle"
   • empty detector misses a real empty      → coverage gap, no green polygon
   • empty detector hallucinates             → green polygon over the asphalt

Each detector is intentionally simple and uses a DIFFERENT signal so they fail
in different ways — that's what makes the comparison informative.

  Vehicle Detector:  YOLO11m-seg instance segmentation (learned model)
  Empty-Spot Detector: Canny edges → Hough lines → pair stripes into quads
                       (classical computer vision, no learning)

Usage:
    python3 dissect.py samples/test1.jpg
    python3 dissect.py samples/MVI_0002_midframe.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from iris import (
    Vehicle,
    detect_vehicles,
    load_segmentation_model,
    pick_device,
)
from brain import Brain


# ---------------------------------------------------------------------------
# Detector B — empty-spot detection via Hough lines (no learning)
# ---------------------------------------------------------------------------

def detect_empty_spots(
    image_bgr: np.ndarray,
    vehicle_masks: list[np.ndarray],
    ground_top_frac: float = 0.30,
    min_stall_w_frac: float = 0.03,
    max_stall_w_frac: float = 0.18,
    min_line_len: int = 25,
    max_angle_from_vertical: float = 50.0,
    lot_boundary_norm: list | None = None,
) -> tuple[list[np.ndarray], list[tuple]]:
    """Find empty parking stalls by detecting their painted stripes.

    Returns:
        empty_stalls — list of 4-corner polygons (int32 arrays)
        diagnostic_lines — every Hough line we considered, for the viz
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Subtract vehicle pixels from the search area — empty stalls live where
    # the model said no car exists.
    car_mask = np.zeros((h, w), dtype=np.uint8)
    for m in vehicle_masks:
        car_mask = np.maximum(car_mask, m)

    edges = cv2.Canny(gray, 50, 150)
    edges[car_mask > 0] = 0                               # ignore car interiors

    # If the operator gave us a lot polygon, that REPLACES the crude
    # "ignore the top 30%" rule. We only look inside the polygon.
    if lot_boundary_norm:
        boundary_px = np.array(
            [[int(p[0] * w), int(p[1] * h)] for p in lot_boundary_norm],
            dtype=np.int32)
        boundary_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(boundary_mask, [boundary_px], 1)
        edges[boundary_mask == 0] = 0
    else:
        edges[: int(h * ground_top_frac)] = 0             # fallback

    lines_raw = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=60, minLineLength=min_line_len, maxLineGap=15)
    if lines_raw is None:
        return [], []

    stall_lines: list[tuple] = []
    for x1, y1, x2, y2 in lines_raw.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_line_len: continue
        # angle from VERTICAL (stall stripes are roughly vertical in image space)
        angle_from_vert = float(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-6)))
        if angle_from_vert > max_angle_from_vertical: continue
        stall_lines.append((int(x1), int(y1), int(x2), int(y2), length))

    if len(stall_lines) < 2:
        return [], stall_lines

    # Sort left-to-right by mid-x and pair adjacent stripes into stall quads
    stall_lines.sort(key=lambda l: (l[0] + l[2]) / 2)
    empty_stalls: list[np.ndarray] = []
    min_w_px = w * min_stall_w_frac
    max_w_px = w * max_stall_w_frac

    for i in range(len(stall_lines) - 1):
        l1, l2 = stall_lines[i], stall_lines[i + 1]
        mx1 = (l1[0] + l1[2]) / 2
        mx2 = (l2[0] + l2[2]) / 2
        stall_w = mx2 - mx1
        if not (min_w_px <= stall_w <= max_w_px):
            continue
        # Build a quad from the two lines' endpoints
        quad = np.array([
            [l1[0], l1[1]], [l2[0], l2[1]],
            [l2[2], l2[3]], [l1[2], l1[3]],
        ], dtype=np.int32)
        # Final check: don't propose a stall over a vehicle
        stall_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(stall_mask, [quad], 1)
        overlap = int(np.logical_and(stall_mask, car_mask).sum())
        if overlap > 0.3 * stall_mask.sum():
            continue
        empty_stalls.append(quad)
    return empty_stalls, stall_lines


# ---------------------------------------------------------------------------
# Side-by-side rendering
# ---------------------------------------------------------------------------

PURPLE = (181, 126, 255)
RED    = (40, 60, 230)
GREEN  = (60, 200, 80)
YELLOW = (60, 230, 240)
WHITE  = (255, 255, 255)
HUD_BG = (24, 24, 28)


def render_vehicles_only(image: np.ndarray, vehicles: list[Vehicle]) -> np.ndarray:
    out = image.copy()
    overlay = out.copy()
    for v in vehicles:
        overlay[v.mask > 0] = PURPLE
    cv2.addWeighted(overlay, 0.40, out, 0.60, 0, dst=out)
    for i, v in enumerate(vehicles):
        x1, y1, x2, y2 = v.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
        cv2.putText(out, f"V{i+1} {v.label} {v.score:.2f}",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, RED, 1, cv2.LINE_AA)
    # HUD
    h, w = out.shape[:2]
    cv2.rectangle(out, (16, 16), (440, 78), HUD_BG, -1)
    cv2.rectangle(out, (16, 16), (440, 78), (90, 90, 100), 1)
    cv2.putText(out, "VEHICLE DETECTOR ONLY",
                (28, 44), cv2.FONT_HERSHEY_DUPLEX, 0.7, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(out, f"{len(vehicles)} vehicles found (YOLO11m-seg)",
                (28, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return out


def render_empties_only(image: np.ndarray, empty_stalls: list[np.ndarray],
                          all_lines: list[tuple]) -> np.ndarray:
    out = image.copy()
    # Draw every candidate Hough line faintly (diagnostic)
    for x1, y1, x2, y2, _ in all_lines:
        cv2.line(out, (x1, y1), (x2, y2), YELLOW, 1, cv2.LINE_AA)
    overlay = out.copy()
    for q in empty_stalls:
        cv2.fillPoly(overlay, [q], GREEN)
    cv2.addWeighted(overlay, 0.35, out, 0.65, 0, dst=out)
    for i, q in enumerate(empty_stalls):
        cv2.polylines(out, [q], True, GREEN, 2, cv2.LINE_AA)
        cx = int(q[:, 0].mean()); cy = int(q[:, 1].mean())
        cv2.circle(out, (cx, cy), 14, (0, 0, 0), -1)
        cv2.circle(out, (cx, cy), 14, GREEN, 2)
        cv2.putText(out, f"E{i+1}", (cx - 10, cy + 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    h, w = out.shape[:2]
    cv2.rectangle(out, (16, 16), (520, 78), HUD_BG, -1)
    cv2.rectangle(out, (16, 16), (520, 78), (90, 90, 100), 1)
    cv2.putText(out, "EMPTY-SPOT DETECTOR ONLY",
                (28, 44), cv2.FONT_HERSHEY_DUPLEX, 0.7, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(out, f"{len(empty_stalls)} empties found (Hough line pairs)",
                (28, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return out


def render_combined(image: np.ndarray, vehicles: list[Vehicle],
                      empty_stalls: list[np.ndarray]) -> np.ndarray:
    out = image.copy()
    overlay = out.copy()
    for v in vehicles:
        overlay[v.mask > 0] = PURPLE
    cv2.addWeighted(overlay, 0.40, out, 0.60, 0, dst=out)

    overlay2 = out.copy()
    for q in empty_stalls:
        cv2.fillPoly(overlay2, [q], GREEN)
    cv2.addWeighted(overlay2, 0.35, out, 0.65, 0, dst=out)
    for q in empty_stalls:
        cv2.polylines(out, [q], True, GREEN, 2, cv2.LINE_AA)
    for v in vehicles:
        x1, y1, x2, y2 = v.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
    total = len(vehicles) + len(empty_stalls)
    cv2.rectangle(out, (16, 16), (560, 100), HUD_BG, -1)
    cv2.rectangle(out, (16, 16), (560, 100), (90, 90, 100), 1)
    cv2.putText(out, "BOTH DETECTORS COMBINED",
                (28, 44), cv2.FONT_HERSHEY_DUPLEX, 0.7, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(out, f"{len(vehicles)} vehicles + {len(empty_stalls)} empties = {total} spots",
                (28, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    cv2.putText(out, "(any disagreement between the two = root cause of detection mistakes)",
                (28, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description="IRIS dissection — independent detectors")
    p.add_argument("image", type=Path)
    p.add_argument("--out-prefix", default=None,
                    help="Output prefix (default: <stem>_dissect)")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--camera-id", default=None,
                    help="If set, look up this camera's lot boundary from the brain")
    p.add_argument("--brain", default="iris.db")
    args = p.parse_args()
    if not args.image.exists():
        print(f"not found: {args.image}", file=sys.stderr); return 1
    img = cv2.imread(str(args.image))
    if img is None:
        print(f"could not decode: {args.image}", file=sys.stderr); return 1

    stem = args.out_prefix or f"{args.image.stem}_dissect"
    out_dir = args.image.parent

    print(f"image: {args.image.name}  ({img.shape[1]}x{img.shape[0]})")
    boundary = None
    if args.camera_id:
        b = Brain(args.brain)
        boundary = b.get_camera_boundary(args.camera_id)
        if boundary:
            print(f"lot boundary loaded for {args.camera_id!r}: {len(boundary)} vertices")
        else:
            print(f"WARNING: camera {args.camera_id!r} has no boundary set")
    device = pick_device()
    print(f"loading detector on {device}...")
    model = load_segmentation_model(device, kind="yolo-seg")

    # === Detector A — Vehicles ===
    vehicles = detect_vehicles(model, img, device, args.conf,
                                  lot_boundary_norm=boundary)
    print(f"\n[VEHICLE DETECTOR]  found {len(vehicles)} vehicles")
    for i, v in enumerate(vehicles):
        x1, y1, x2, y2 = v.bbox
        print(f"  V{i+1:>2d}  {v.label:<10s}  conf={v.score:.2f}  "
              f"bbox=({x1},{y1})→({x2},{y2})  {x2-x1}x{y2-y1}px")

    # === Detector B — Empties (independent, Hough-based) ===
    empties, all_lines = detect_empty_spots(img, [v.mask for v in vehicles],
                                                lot_boundary_norm=boundary)
    print(f"\n[EMPTY-SPOT DETECTOR]  found {len(empties)} empty stalls "
          f"({len(all_lines)} candidate stripes considered)")
    for i, q in enumerate(empties):
        cx = int(q[:, 0].mean()); cy = int(q[:, 1].mean())
        w = q[:, 0].max() - q[:, 0].min()
        h = q[:, 1].max() - q[:, 1].min()
        print(f"  E{i+1:>2d}  center=({cx},{cy})  size={w}x{h}px")

    # === Render three outputs ===
    out_v = out_dir / f"{stem}_vehicles.jpg"
    out_e = out_dir / f"{stem}_empties.jpg"
    out_c = out_dir / f"{stem}_combined.jpg"
    cv2.imwrite(str(out_v), render_vehicles_only(img, vehicles))
    cv2.imwrite(str(out_e), render_empties_only(img, empties, all_lines))
    cv2.imwrite(str(out_c), render_combined(img, vehicles, empties))

    print()
    print(f"  → {out_v.name}")
    print(f"  → {out_e.name}")
    print(f"  → {out_c.name}")
    print()
    print(f"summary: {len(vehicles)} vehicles + {len(empties)} empties "
          f"= {len(vehicles) + len(empties)} spots accounted for")
    print()
    print("if either detector found something the other one disagrees with,")
    print("that's the root cause to investigate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
