"""IRIS · Layer 2 — dumb baseline.

Load one image. Run a pretrained detector. Draw a box around every car-like
thing it finds. Save the result. That's it.

No parking spots. No occupancy logic. No learning. This is the foundation
the rest of IRIS will be built on top of, one layer at a time.

Usage:
    python3 detect.py path/to/photo.jpg
    python3 detect.py path/to/photo.jpg --conf 0.5 --out annotated.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision


# torchvision's COCO indices (91-class scheme — NOT the YOLO 80-class).
# 1=person, 2=bicycle, 3=car, 4=motorcycle, 6=bus, 8=truck.
VEHICLE_CLASSES = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(device: str):
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    model.eval().to(device)
    return model


def run_detection(model, image_bgr: np.ndarray, device: str,
                   confidence: float) -> list[dict]:
    """Return a list of {bbox, label, score} for every vehicle above threshold."""
    rgb = image_bgr[:, :, ::-1].copy()
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
    tensor = tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)[0]
    boxes  = out["boxes"].detach().cpu().numpy()
    scores = out["scores"].detach().cpu().numpy()
    labels = out["labels"].detach().cpu().numpy()

    detections = []
    for box, score, label in zip(boxes, scores, labels):
        if score < confidence:
            continue
        if int(label) not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "label": VEHICLE_CLASSES[int(label)],
            "score": float(score),
        })
    return detections


def annotate(image_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = image_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (60, 220, 80), 2, cv2.LINE_AA)
        text = f"{d['label']} {d['score']:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), (60, 220, 80), -1)
        cv2.putText(out, text, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # HUD
    count = len(detections)
    cv2.rectangle(out, (12, 12), (260, 56), (24, 24, 28), -1)
    cv2.rectangle(out, (12, 12), (260, 56), (90, 90, 100), 1)
    cv2.putText(out, f"IRIS  |  {count} vehicles", (22, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="IRIS · Layer 2 baseline car detection")
    p.add_argument("image", type=Path, help="Path to a single image")
    p.add_argument("--out", type=Path, default=None,
                    help="Output annotated image (default: <name>_iris.jpg next to input)")
    p.add_argument("--conf", type=float, default=0.6,
                    help="Minimum detection confidence (0..1)")
    args = p.parse_args()

    if not args.image.exists():
        print(f"image not found: {args.image}", file=sys.stderr)
        return 1

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"could not decode image: {args.image}", file=sys.stderr)
        return 1
    H, W = img.shape[:2]
    out_path = args.out or args.image.with_name(f"{args.image.stem}_iris.jpg")

    device = pick_device()
    print(f"device: {device}")
    print(f"image:  {args.image.name}  ({W}x{H})")
    print(f"conf:   {args.conf}")

    print("loading Faster R-CNN ResNet50 FPN (pretrained on COCO)...")
    t0 = time.time()
    model = load_model(device)
    print(f"  ready in {time.time() - t0:.1f}s")

    print("running detection...")
    t0 = time.time()
    detections = run_detection(model, img, device, args.conf)
    print(f"  done in {time.time() - t0:.1f}s")

    annotated = annotate(img, detections)
    cv2.imwrite(str(out_path), annotated)

    print()
    print(f"found {len(detections)} vehicle(s) at conf >= {args.conf}:")
    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d["bbox"]
        w, h = x2 - x1, y2 - y1
        print(f"  [{i+1:>2}] {d['label']:<10s} conf={d['score']:.2f}  "
              f"bbox=({x1},{y1})→({x2},{y2})  {w}x{h}px")
    print()
    print(f"saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
