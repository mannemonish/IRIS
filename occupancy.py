"""IRIS · Layer 3 — spot occupancy.

Inputs:
    image        a still photo of a parking lot
    --spots      JSON of polygons drawn with annotate.html
                 (a list of {label, points_normalized: [[x,y], ...]})

Output:
    annotated image (red = occupied, green = open)
    occupancy.json (per-spot state + coverage fraction)

Logic:
    1. Run Layer 2 detection (Faster R-CNN) on the image.
    2. Rasterize every car bbox into a binary "car-pixels" mask.
    3. For each spot polygon, compute mask coverage = car_pixels_inside_polygon / polygon_area.
    4. Above the threshold → occupied.

Usage:
    python3 occupancy.py samples/test1.jpg --spots samples/test1_spots.json
    python3 occupancy.py photo.jpg --spots spots.json --coverage 0.25 --conf 0.5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Reuse Layer 2 — same project, same folder
from detect import load_model, pick_device, run_detection


GREEN = (60, 200, 80)
RED   = (40, 60, 230)
WHITE = (255, 255, 255)
HUD_BG = (24, 24, 28)


def load_spots(path: Path, w: int, h: int) -> list[dict]:
    """Load + rasterize spot polygons against the image's pixel grid."""
    raw = json.loads(path.read_text())
    spots = []
    for s in raw:
        pts_norm = s["points_normalized"]
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in pts_norm],
                        dtype=np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        area = int(mask.sum())
        if area == 0:
            print(f"  warning: spot {s['label']!r} has zero area, skipping", file=sys.stderr)
            continue
        spots.append({
            "label": str(s["label"]),
            "polygon": pts,
            "mask": mask,
            "area": area,
        })
    return spots


def compute_occupancy(spots: list[dict], detections: list[dict],
                       img_shape: tuple[int, int], coverage_threshold: float) -> list[dict]:
    """For each spot, compute coverage fraction and decide occupied/open."""
    h, w = img_shape
    car_mask = np.zeros((h, w), dtype=np.uint8)
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        car_mask[y1:y2, x1:x2] = 1

    results = []
    for s in spots:
        overlap = int((car_mask & s["mask"]).sum())
        coverage = overlap / s["area"]
        results.append({
            "spot_id": s["label"],
            "occupied": bool(coverage >= coverage_threshold),
            "coverage": round(float(coverage), 3),
        })
    return results


def annotate(image_bgr: np.ndarray, spots: list[dict],
              results: list[dict], detections: list[dict]) -> np.ndarray:
    out = image_bgr.copy()
    h, w = out.shape[:2]

    # Translucent polygon fills
    for spot, r in zip(spots, results):
        color = RED if r["occupied"] else GREEN
        layer = out.copy()
        cv2.fillPoly(layer, [spot["polygon"]], color)
        out = cv2.addWeighted(layer, 0.32, out, 0.68, 0)
        cv2.polylines(out, [spot["polygon"]], True, color, 2, cv2.LINE_AA)

    # Faint car bboxes for context (so you see what the detector saw)
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)

    # Per-spot badge + coverage %
    for spot, r in zip(spots, results):
        color = RED if r["occupied"] else GREEN
        cx = int(spot["polygon"][:, 0].mean())
        cy = int(spot["polygon"][:, 1].mean())
        cv2.circle(out, (cx, cy), 18, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 18, color, 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(spot["label"], cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
        cv2.putText(out, spot["label"], (cx - tw // 2, cy + th // 2 - 2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        if r["occupied"]:
            pct = f"{int(r['coverage'] * 100)}%"
            (pw, _), _ = cv2.getTextSize(pct, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
            cv2.putText(out, pct, (cx - pw // 2, cy + 38),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, WHITE, 2, cv2.LINE_AA)

    # HUD
    occ = sum(1 for r in results if r["occupied"])
    opn = len(results) - occ
    cv2.rectangle(out, (16, 16), (430, 90), HUD_BG, -1)
    cv2.rectangle(out, (16, 16), (430, 90), (90, 90, 100), 1)
    cv2.putText(out, f"IRIS  |  {opn} open / {occ} taken", (28, 50),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, WHITE, 2, cv2.LINE_AA)
    cv2.putText(out, f"{len(detections)} cars detected  |  {len(spots)} spots monitored",
                (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="IRIS · Layer 3 spot occupancy")
    p.add_argument("image", type=Path, help="Image to analyze")
    p.add_argument("--spots", type=Path, required=True,
                    help="spots.json from annotate.html")
    p.add_argument("--conf", type=float, default=0.6,
                    help="Min detection confidence (forwarded to Layer 2)")
    p.add_argument("--coverage", type=float, default=0.20,
                    help="Min coverage fraction to call a spot occupied")
    p.add_argument("--out", type=Path, default=None,
                    help="Annotated image (default: <name>_iris_occupancy.jpg)")
    args = p.parse_args()

    if not args.image.exists():
        print(f"image not found: {args.image}", file=sys.stderr); return 1
    if not args.spots.exists():
        print(f"spots json not found: {args.spots}", file=sys.stderr); return 1

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"could not decode image: {args.image}", file=sys.stderr); return 1
    H, W = img.shape[:2]

    spots = load_spots(args.spots, W, H)
    if not spots:
        print("no valid spots in JSON — bailing", file=sys.stderr); return 1
    print(f"image:  {args.image.name}  ({W}x{H})")
    print(f"spots:  {len(spots)} loaded from {args.spots.name}")

    device = pick_device()
    print(f"device: {device}")
    print("loading Faster R-CNN ResNet50 FPN (pretrained on COCO)...")
    t0 = time.time(); model = load_model(device)
    print(f"  ready in {time.time() - t0:.1f}s")

    print("running detection...")
    t0 = time.time(); detections = run_detection(model, img, device, args.conf)
    print(f"  done in {time.time() - t0:.1f}s — {len(detections)} vehicles")

    results = compute_occupancy(spots, detections, img.shape[:2], args.coverage)
    occ = sum(1 for r in results if r["occupied"])
    opn = len(results) - occ

    annotated = annotate(img, spots, results, detections)
    out_path  = args.out or args.image.with_name(f"{args.image.stem}_iris_occupancy.jpg")
    json_path = out_path.with_suffix(".json")
    cv2.imwrite(str(out_path), annotated)
    json_path.write_text(json.dumps({
        "image": str(args.image),
        "spots_file": str(args.spots),
        "coverage_threshold": args.coverage,
        "confidence_threshold": args.conf,
        "summary": {"open": opn, "occupied": occ, "total": len(results)},
        "results": results,
    }, indent=2))

    print()
    print(f"  {opn:>2} open  /  {occ:>2} taken  /  {len(results):>2} total")
    print()
    print("per-spot:")
    for r in results:
        state = "TAKEN" if r["occupied"] else "OPEN "
        bar = "█" * int(r["coverage"] * 20)
        print(f"  {r['spot_id']:<6s}  {state}  cov={r['coverage']:.2f}  {bar}")
    print()
    print(f"  image: {out_path}")
    print(f"  json:  {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
