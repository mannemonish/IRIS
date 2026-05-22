"""IRIS · Layer 4 — hybrid spot proposer.

Two methods that fail in different ways:

  Method A — line-based:
      Canny edges → probabilistic Hough lines, filtered for ground-plane
      orientation. Good when stall paint is fresh. Bad when paint is faded,
      shadows are heavy, or the lot is unmarked.

  Method B — car-based:
      For every detected car (reusing Layer 2), propose a stall rectangle
      slightly larger than the bbox. Captures occupied stalls reliably; only
      proposes empty stalls when a car is parked nearby.

We run both. Where the proposals AGREE (IoU > 0.30 between an A-quad and a
B-rect) we tag the merged proposal "both" — high confidence. Single-method
proposals are tagged "line" or "car" and shown in the corrector with their
own colors so the human knows which evidence the system has.

Output: <image_stem>_proposals.json
    [
      {"label": "P1", "points_normalized": [[x,y], ...],
       "source": "both" | "car" | "line",
       "confidence": 0.0..1.0,
       "evidence": {"car_score": ..., "line_count": ...}},
      ...
    ]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from detect import load_model, pick_device, run_detection


# ---------------------------------------------------------------------------
# Method A — line-based proposer
# ---------------------------------------------------------------------------

def propose_from_lines(image_bgr: np.ndarray, ground_top_frac: float = 0.35
                        ) -> list[dict]:
    """Hough-line stall candidates on the ground plane.

    Returns a list of {polygon (4 pts), confidence, lines}.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # Restrict to the ground plane (bottom (1 - ground_top_frac) of the image)
    edges[: int(h * ground_top_frac)] = 0

    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180,
                              threshold=70, minLineLength=40, maxLineGap=12)
    if lines is None:
        return []

    # Filter lines to those roughly aligned with stall stripes — i.e. not
    # near-horizontal (those are usually curbs/aisle edges), but not perfectly
    # vertical either (since cameras tilt). Keep lines whose angle from vertical
    # is < 45°.
    stall_lines = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 30:
            continue
        # Angle from vertical (0° = straight up/down).
        angle_from_vert = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
        if angle_from_vert > 55:
            continue
        stall_lines.append((x1, y1, x2, y2, length))

    if len(stall_lines) < 2:
        return []

    # Pair adjacent stall-lines into quads: sort by mid-x, then walk neighbours.
    stall_lines.sort(key=lambda l: (l[0] + l[2]) / 2)
    proposals: list[dict] = []
    for i in range(len(stall_lines) - 1):
        l1 = stall_lines[i]
        l2 = stall_lines[i + 1]
        mx1 = (l1[0] + l1[2]) / 2
        mx2 = (l2[0] + l2[2]) / 2
        gap = mx2 - mx1
        # Plausible stall width: between 5% and 18% of image width
        if not (w * 0.05 <= gap <= w * 0.18):
            continue
        # Build quad: top-left, top-right, bottom-right, bottom-left
        poly = [
            [int(l1[0]), int(l1[1])],
            [int(l2[0]), int(l2[1])],
            [int(l2[2]), int(l2[3])],
            [int(l1[2]), int(l1[3])],
        ]
        proposals.append({
            "polygon": poly,
            "confidence": min(1.0, (l1[4] + l2[4]) / (2 * 100)),  # longer lines → more confident
            "source_lines": 2,
        })
    return proposals


# ---------------------------------------------------------------------------
# Method B — car-based proposer
# ---------------------------------------------------------------------------

def propose_from_cars(detections: list[dict], image_shape: tuple[int, int],
                       pad_frac: float = 0.06) -> list[dict]:
    """One stall proposal per detected car bbox."""
    h, w = image_shape
    proposals: list[dict] = []
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        bw, bh = x2 - x1, y2 - y1
        px = int(bw * pad_frac); py = int(bh * pad_frac)
        x1p, y1p = max(0, x1 - px), max(0, y1 - py)
        x2p, y2p = min(w, x2 + px), min(h, y2 + py)
        poly = [[x1p, y1p], [x2p, y1p], [x2p, y2p], [x1p, y2p]]
        proposals.append({
            "polygon": poly,
            "confidence": float(d["score"]),
            "car_score": float(d["score"]),
        })
    return proposals


# ---------------------------------------------------------------------------
# Hybrid merge — IoU between A-proposals and B-proposals
# ---------------------------------------------------------------------------

def _poly_to_mask(poly: list[list[int]], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [np.array(poly, dtype=np.int32)], 1)
    return m


def _iou(maskA: np.ndarray, maskB: np.ndarray) -> float:
    inter = int(np.logical_and(maskA, maskB).sum())
    union = int(np.logical_or (maskA, maskB).sum())
    return inter / max(1, union)


def merge_proposals(line_props: list[dict], car_props: list[dict],
                     image_shape: tuple[int, int],
                     iou_threshold: float = 0.30) -> list[dict]:
    h, w = image_shape
    line_masks = [_poly_to_mask(p["polygon"], h, w) for p in line_props]
    car_masks  = [_poly_to_mask(p["polygon"], h, w) for p in car_props]

    used_lines: set[int] = set()
    used_cars:  set[int] = set()
    merged: list[dict] = []

    # Find car+line agreement
    for ci, cm in enumerate(car_masks):
        best_li, best_iou = -1, 0.0
        for li, lm in enumerate(line_masks):
            if li in used_lines: continue
            iou = _iou(cm, lm)
            if iou > best_iou: best_iou, best_li = iou, li
        if best_li >= 0 and best_iou >= iou_threshold:
            used_cars.add(ci)
            used_lines.add(best_li)
            merged.append({
                "polygon": car_props[ci]["polygon"],  # prefer the tighter car-shaped quad
                "source": "both",
                "confidence": round(0.5 * car_props[ci]["confidence"] + 0.5 * line_props[best_li]["confidence"] + 0.10, 3),
                "evidence": {
                    "car_score": round(car_props[ci]["confidence"], 3),
                    "line_score": round(line_props[best_li]["confidence"], 3),
                    "iou": round(best_iou, 3),
                },
            })

    # Car-only leftovers
    for ci, p in enumerate(car_props):
        if ci in used_cars: continue
        merged.append({
            "polygon": p["polygon"],
            "source": "car",
            "confidence": round(p["confidence"], 3),
            "evidence": {"car_score": round(p["confidence"], 3)},
        })

    # Line-only leftovers
    for li, p in enumerate(line_props):
        if li in used_lines: continue
        merged.append({
            "polygon": p["polygon"],
            "source": "line",
            "confidence": round(p["confidence"], 3),
            "evidence": {"line_score": round(p["confidence"], 3)},
        })

    return merged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description="IRIS · Layer 4 hybrid proposer")
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, default=None,
                    help="Output proposals JSON (default: <name>_proposals.json)")
    p.add_argument("--conf", type=float, default=0.55,
                    help="Min car detection confidence (forwarded to Layer 2)")
    p.add_argument("--no-lines", action="store_true",
                    help="Skip Method A (line detection) — useful for unmarked lots")
    args = p.parse_args()

    if not args.image.exists():
        print(f"image not found: {args.image}", file=sys.stderr); return 1
    img = cv2.imread(str(args.image))
    if img is None:
        print(f"could not decode: {args.image}", file=sys.stderr); return 1
    H, W = img.shape[:2]
    out_path = args.out or args.image.with_name(f"{args.image.stem}_proposals.json")

    print(f"image: {args.image.name}  ({W}x{H})")

    # Method A
    if args.no_lines:
        line_props = []
        print("method A: skipped (--no-lines)")
    else:
        t0 = time.time()
        line_props = propose_from_lines(img)
        print(f"method A (lines): {len(line_props):>3} proposals  ({time.time()-t0:.1f}s)")

    # Method B
    device = pick_device()
    print(f"device: {device}")
    print("loading Faster R-CNN...")
    t0 = time.time(); model = load_model(device)
    print(f"  ready in {time.time()-t0:.1f}s")
    print("running detection...")
    t0 = time.time(); detections = run_detection(model, img, device, args.conf)
    print(f"  done in {time.time()-t0:.1f}s — {len(detections)} cars")
    car_props = propose_from_cars(detections, img.shape[:2])
    print(f"method B (cars):  {len(car_props):>3} proposals")

    # Merge
    merged = merge_proposals(line_props, car_props, img.shape[:2])

    # Normalize coords + label
    out_records = []
    for i, m in enumerate(merged):
        pts_norm = [[round(x / W, 6), round(y / H, 6)] for x, y in m["polygon"]]
        out_records.append({
            "label": f"P{i+1}",
            "points_normalized": pts_norm,
            "source": m["source"],
            "confidence": m["confidence"],
            "evidence": m["evidence"],
        })

    out_path.write_text(json.dumps(out_records, indent=2))

    # Summary
    counts = {"both": 0, "car": 0, "line": 0}
    for r in out_records: counts[r["source"]] += 1
    print()
    print(f"  total proposals: {len(out_records)}")
    print(f"    both:  {counts['both']:>3}   ← high confidence (car AND line agree)")
    print(f"    car:   {counts['car']:>3}   ← car detected, no line evidence")
    print(f"    line:  {counts['line']:>3}   ← line detected, no car evidence")
    print(f"  saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
