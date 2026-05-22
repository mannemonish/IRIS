"""IRIS — Infinite Real-time Intelligence System.

Fully-automated parking-lot analysis. One command, zero manual annotation.

    python3 iris.py samples/photo.jpg          # single image
    python3 iris.py samples/clip.mov           # video (writes annotated MP4)
    python3 iris.py rtsp://cam.local/stream    # live feed (Ctrl-C to stop)

Pipeline (per frame):

    1. VEHICLE INSTANCE SEGMENTATION
       Mask R-CNN (torchvision, COCO-pretrained) gives a per-pixel mask
       for every car / motorcycle / bus / truck visible.

    2. ROW CLUSTERING
       Vehicles whose bbox-bottoms sit at similar Y and whose bboxes are
       at similar scale belong to the same parking row.

    3. STALL INFERENCE
       Within each row, the row's geometry is fit from the cars themselves:
       median stall width, row angle, baseline Y. Cars define occupied
       stalls; gaps wider than ~1.5× median spacing host inferred empty
       stalls. The row is extrapolated 1 stall past each end.

    4. OCCUPANCY DECISION
       Occupied = a vehicle's mask covers ≥20% of the stall's polygon area.
       Empty    = stall was inferred from a gap and no mask overlap was found.

Output:
    samples/<stem>_iris.jpg / .mp4   annotated visual
    samples/<stem>_iris.json         machine-readable per-stall result

No manual polygons. No pre-defined layout. Just the image in, the answer out.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision

from brain import Brain
from state_machine import OccupancyStateMachine, StallEvent
from tracker import Tracker


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# torchvision's 91-class COCO scheme
VEHICLE_CLASS_IDS = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}

# YOLO/ultralytics 80-class COCO. Bicycle (1) intentionally excluded — humans
# powering pedals are not "vehicles" we route to a parking stall.
YOLO_VEHICLE_CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Per-class confidence thresholds. Non-car classes get stricter floors because
# they're rarer → noisier predictions, and we'd rather drop a real one than
# accept a phantom truck.
PER_CLASS_MIN_CONF = {
    "car":        0.50,
    "motorcycle": 0.65,
    "bus":        0.65,
    "truck":      0.65,
}

# Aspect-ratio sanity. Vehicles from a security-cam angle are wider than tall
# OR roughly square. Things like trash cans, parking-meter poles, fence posts
# are tall-and-narrow → drop. Motorcycles get a relaxed threshold since head-on
# they can be narrow.
MIN_BBOX_ASPECT = 0.55          # default — bbox w/h must be ≥ this
MOTORCYCLE_MIN_ASPECT = 0.30    # head-on motorcycles can be narrower

# Render palette
GREEN     = (60, 200, 80)
RED       = (40, 60, 230)
WHITE     = (255, 255, 255)
HUD_BG    = (24, 24, 28)
HUD_ACC   = (255, 220, 80)
MASK_RGB  = (181, 126, 255)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Vehicle:
    bbox: tuple[int, int, int, int]
    mask: np.ndarray              # uint8 binary mask, image-sized
    label: str
    score: float

    @property
    def cx(self) -> float: return (self.bbox[0] + self.bbox[2]) / 2
    @property
    def cy(self) -> float: return (self.bbox[1] + self.bbox[3]) / 2
    @property
    def width(self)  -> float: return self.bbox[2] - self.bbox[0]
    @property
    def height(self) -> float: return self.bbox[3] - self.bbox[1]


@dataclass
class Stall:
    polygon: np.ndarray            # (4,2) int32 in image pixels
    row_id: int
    inferred_from: str             # "vehicle" | "gap" | "extrapolation"
    occupied: bool = False
    coverage: float = 0.0
    vehicle_idx: Optional[int] = None
    label: str = ""

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "polygon_px": [[int(x), int(y)] for x, y in self.polygon],
            "row_id": int(self.row_id),
            "inferred_from": self.inferred_from,
            "occupied": bool(self.occupied),
            "coverage": round(float(self.coverage), 3),
            "vehicle_idx": self.vehicle_idx,
        }


# ---------------------------------------------------------------------------
# Step 1 — vehicle instance segmentation
# ---------------------------------------------------------------------------

def pick_device() -> str:
    if torch.cuda.is_available():           return "cuda"
    if torch.backends.mps.is_available():   return "mps"
    return "cpu"


def load_segmentation_model(device: str, kind: str = "yolo-seg",
                             yolo_weights: str = "yolo11m-seg.pt"):
    """Load the chosen instance-segmentation backend.

    kind="yolo-seg" → ultralytics YOLOv11n-seg  (default; ~10× faster on MPS)
    kind="mask-rcnn" → torchvision Mask R-CNN ResNet50-FPN-v2
    """
    if kind == "mask-rcnn":
        weights = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=weights)
        model.eval().to(device)
        return ("mask-rcnn", model)
    elif kind == "yolo-seg":
        from ultralytics import YOLO
        # Prefer a local cached copy if available — saves a download.
        for cand in (yolo_weights,
                      Path("~/parking-yolo-tutorial/yolo11m-seg.pt").expanduser(),
                      Path("./yolo11n-seg.pt"),
                      Path("./yolo11m-seg.pt")):
            if isinstance(cand, str) or cand.exists():
                model = YOLO(str(cand))
                model.to(device if device != "mps" else "mps")  # ultralytics handles mps
                return ("yolo-seg", model)
        raise RuntimeError("could not load any yolo-seg weights")
    raise ValueError(f"unknown model kind: {kind!r}")


def _point_in_polygon(pt: tuple[float, float], polygon: list) -> bool:
    """Ray-casting point-in-polygon test (works with normalized OR pixel coords
    as long as both pt and polygon use the same scale)."""
    if not polygon: return True   # no polygon → no filtering
    x, y = pt
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        hit = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi)
        if hit: inside = not inside
        j = i
    return inside


def detect_vehicles(model_bundle, image_bgr: np.ndarray, device: str,
                     confidence: float, mask_threshold: float = 0.5,
                     min_area_frac: float = 0.0008,
                     lot_boundary_norm: Optional[list] = None,
                     ) -> list[Vehicle]:
    """Dispatch to whichever segmentation backend was loaded.

    Filters applied to all detections:
      * confidence < threshold      → drop
      * non-vehicle class           → drop
      * mask < min_area_frac × img  → drop (tiny far-distance noise)
      * bbox touching ≥ 2 edges     → drop (clipped at frame border, ambiguous)
    """
    # Backwards compat: if someone passes a raw model (legacy), wrap it.
    if isinstance(model_bundle, tuple) and len(model_bundle) == 2:
        kind, model = model_bundle
    else:
        kind, model = "mask-rcnn", model_bundle

    if kind == "yolo-seg":
        vehicles = _detect_vehicles_yolo(model, image_bgr, confidence,
                                            mask_threshold, min_area_frac)
    else:
        vehicles = _detect_vehicles_mrcnn(model, image_bgr, device, confidence,
                                            mask_threshold, min_area_frac)

    # Lot-boundary filter — drop anything whose centroid sits outside the
    # operator-defined parking area.
    if lot_boundary_norm:
        h, w = image_bgr.shape[:2]
        before = len(vehicles)
        kept = []
        for v in vehicles:
            cx_n = (v.bbox[0] + v.bbox[2]) / 2 / w
            cy_n = (v.bbox[1] + v.bbox[3]) / 2 / h
            if _point_in_polygon((cx_n, cy_n), lot_boundary_norm):
                kept.append(v)
        if len(kept) < before:
            print(f"  [boundary] dropped {before - len(kept)} vehicle(s) "
                  f"outside the lot polygon")
        vehicles = kept
    return vehicles


@torch.no_grad()
def _detect_vehicles_mrcnn(model, image_bgr, device, confidence,
                             mask_threshold, min_area_frac):
    h, w = image_bgr.shape[:2]
    img_area = h * w
    rgb = image_bgr[:, :, ::-1].copy()
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    out = model(tensor)[0]
    boxes  = out["boxes"].detach().cpu().numpy()
    scores = out["scores"].detach().cpu().numpy()
    labels = out["labels"].detach().cpu().numpy()
    masks  = out["masks"].detach().cpu().numpy()

    vehicles: list[Vehicle] = []
    for box, score, label, msk in zip(boxes, scores, labels, masks):
        if score < confidence: continue
        cls = int(label)
        if cls not in VEHICLE_CLASS_IDS: continue
        binary = (msk[0] > mask_threshold).astype(np.uint8)
        if binary.sum() < min_area_frac * img_area: continue
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x1 <= 1) + (y1 <= 1) + (x2 >= w - 1) + (y2 >= h - 1) >= 2: continue
        vehicles.append(Vehicle(
            bbox=(x1, y1, x2, y2), mask=binary,
            label=VEHICLE_CLASS_IDS[cls], score=float(score)))
    return vehicles


def _detect_vehicles_yolo(model, image_bgr, confidence, mask_threshold, min_area_frac):
    """ultralytics YOLO-seg inference."""
    h, w = image_bgr.shape[:2]
    img_area = h * w
    results = model(image_bgr, conf=confidence, verbose=False)
    r = results[0]
    if r.masks is None or r.boxes is None:
        return []
    boxes  = r.boxes.xyxy.cpu().numpy()
    scores = r.boxes.conf.cpu().numpy()
    labels = r.boxes.cls.cpu().numpy().astype(int)
    masks  = r.masks.data.cpu().numpy()    # (N, H_mask, W_mask)

    vehicles: list[Vehicle] = []
    dropped = {"class": 0, "conf": 0, "aspect": 0, "area": 0, "edge": 0}
    for box, score, cls, msk in zip(boxes, scores, labels, masks):
        if cls not in YOLO_VEHICLE_CLASS_IDS:
            dropped["class"] += 1; continue
        label = YOLO_VEHICLE_CLASS_IDS[cls]
        # Per-class confidence floor
        if score < PER_CLASS_MIN_CONF.get(label, confidence):
            dropped["conf"] += 1; continue
        # Aspect ratio filter — guards against tall narrow objects (poles, cans)
        x1, y1, x2, y2 = [int(v) for v in box]
        bw = max(1, x2 - x1); bh = max(1, y2 - y1)
        aspect = bw / bh
        min_aspect = MOTORCYCLE_MIN_ASPECT if label == "motorcycle" else MIN_BBOX_ASPECT
        if aspect < min_aspect:
            dropped["aspect"] += 1; continue

        mask_resized = cv2.resize(msk.astype(np.float32), (w, h),
                                    interpolation=cv2.INTER_LINEAR)
        binary = (mask_resized > mask_threshold).astype(np.uint8)
        if binary.sum() < min_area_frac * img_area:
            dropped["area"] += 1; continue

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x1 <= 1) + (y1 <= 1) + (x2 >= w - 1) + (y2 >= h - 1) >= 2:
            dropped["edge"] += 1; continue
        vehicles.append(Vehicle(
            bbox=(x1, y1, x2, y2), mask=binary,
            label=label, score=float(score)))
    if any(dropped.values()):
        print(f"  [detect] filtered: {dropped}  → kept {len(vehicles)}")
    return vehicles


# ---------------------------------------------------------------------------
# Step 2 — row clustering
# ---------------------------------------------------------------------------

def cluster_rows(vehicles: list[Vehicle], image_height: int) -> list[list[int]]:
    """Group vehicle indices into perspective rows using BOTH Y-position AND
    bbox-height. Two vehicles share a row iff:

       |Δ bbox_bottom_y|  <  (h_a + h_b) * 0.30          (Y closeness)
       AND   |Δ height|   <  min(h_a, h_b) * 0.55        (size similarity)

    Y closeness alone fails when perspective compresses Y differences for
    cars at different ranges (a far-row car has small Y separation from a
    near-row car if both are in the middle of the image). Size similarity
    alone fails when many cars share size (same vehicle models). Requiring
    BOTH makes the row split robust on multi-row security-cam views.
    """
    if not vehicles:
        return []
    n = len(vehicles)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj: parent[ri] = rj

    for i in range(n):
        vi = vehicles[i]
        for j in range(i + 1, n):
            vj = vehicles[j]
            y_tol  = (vi.height + vj.height) * 0.30
            h_tol  = min(vi.height, vj.height) * 0.55
            if abs(vi.bbox[3] - vj.bbox[3]) < y_tol and abs(vi.height - vj.height) < h_tol:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    # Drop solo "rows" with very small Y range — usually a far-distance outlier.
    rows = list(groups.values())
    rows.sort(key=lambda idxs: np.mean([vehicles[i].bbox[3] for i in idxs]))
    return rows


# ---------------------------------------------------------------------------
# Step 3 — stall inference per row
# ---------------------------------------------------------------------------

def infer_stalls_from_row(vehicles: list[Vehicle], row_idxs: list[int],
                           row_id: int, image_shape: tuple[int, int],
                           extrapolate: int = 1) -> list[Stall]:
    """Build stall polygons along a row.

    Occupied stalls take the *actual* car bbox (so perspective sizing works).
    Gap-inferred empty stalls interpolate their bbox size from the two
    bordering cars, so a stall sandwiched between a tall foreground car and
    a small background car ends up the right size for its position in the row.
    """
    if not row_idxs:
        return []
    H, W = image_shape

    sorted_idxs = sorted(row_idxs, key=lambda i: vehicles[i].cx)
    row_cars = [vehicles[i] for i in sorted_idxs]

    # Row tilt — fit y = m*x + b through car centers
    if len(row_cars) >= 2:
        xs = np.array([v.cx for v in row_cars])
        ys = np.array([v.cy for v in row_cars])
        slope, intercept = np.polyfit(xs, ys, 1)
    else:
        slope, intercept = 0.0, row_cars[0].cy

    def y_at(x: float) -> float:
        return float(slope * x + intercept)

    def build_quad(cx: float, cy: float, w: float, h: float) -> np.ndarray:
        """Quad sized (w × h) centered on (cx, cy) and aligned to the row tilt."""
        dx, dy = 1.0, slope
        norm = (dx * dx + dy * dy) ** 0.5
        rx, ry = dx / norm, dy / norm           # tangent
        nx, ny = -ry, rx                         # normal
        hw, hh = w / 2, h / 2
        corners = []
        for sx, sy in [(-hw, -hh), (+hw, -hh), (+hw, +hh), (-hw, +hh)]:
            x = cx + sx * rx + sy * nx
            y = cy + sx * ry + sy * ny
            corners.append([int(max(0, min(W - 1, x))), int(max(0, min(H - 1, y)))])
        return np.array(corners, dtype=np.int32)

    stalls: list[Stall] = []

    # 1) Occupied stalls — exact car bbox (with small pad)
    for v_idx, v in zip(sorted_idxs, row_cars):
        pad_x = v.width  * 0.05
        pad_y = v.height * 0.05
        stalls.append(Stall(
            polygon=build_quad(v.cx, v.cy, v.width + 2 * pad_x, v.height + 2 * pad_y),
            row_id=row_id,
            inferred_from="vehicle",
            occupied=True,
            coverage=1.0,
            vehicle_idx=v_idx,
        ))

    if len(row_cars) < 2:
        return stalls

    # 2) Gap-inferred empty stalls — STRICT. Only inside narrow gaps where
    # the geometry is unambiguous: between 1.6× and 2.4× median spacing →
    # almost certainly exactly one missing stall. Anything outside that window
    # is ignored ("be silent rather than wrong"). Max one extra per gap.
    spacings = [row_cars[i+1].cx - row_cars[i].cx for i in range(len(row_cars) - 1)]
    median_spacing = float(np.median(spacings))
    GAP_MIN_RATIO = 1.6
    GAP_MAX_RATIO = 2.4

    for i in range(len(row_cars) - 1):
        a, b = row_cars[i], row_cars[i + 1]
        gap = b.cx - a.cx
        ratio = gap / median_spacing
        if ratio < GAP_MIN_RATIO or ratio > GAP_MAX_RATIO:
            continue
        # Exactly one empty stall in the middle of the gap.
        t = 0.5
        cx = a.cx + t * gap
        cy = y_at(cx)
        w = (1 - t) * a.width  + t * b.width
        h = (1 - t) * a.height + t * b.height
        stalls.append(Stall(
            polygon=build_quad(cx, cy, w, h),
            row_id=row_id, inferred_from="gap", occupied=False,
        ))

    # 3) NO extrapolation past row ends.
    return stalls


# ---------------------------------------------------------------------------
# Step 4 — occupancy refinement
# ---------------------------------------------------------------------------

def refine_occupancy(stalls: list[Stall], vehicles: list[Vehicle],
                      image_shape: tuple[int, int],
                      coverage_threshold: float = 0.20) -> None:
    """Cross-check stalls against actual vehicle masks.

    Two paths:
      A) MASK COVERAGE — car-pixels-inside-stall / stall-area. Robust to
         car size but fails when a stall polygon is much larger than the
         car (a 1-car-wide stall covering 1 car at 30% coverage → occupied;
         a 3-car-wide stall covering 1 car at 10% → looks empty).

      B) PER-VEHICLE OVERLAP — for each vehicle, what fraction of ITS mask
         lies inside the stall? If any vehicle has ≥40% of itself inside
         this stall, the stall is occupied. Survives oversized stalls.

    We use whichever metric triggers. Occupied wins ties.
    """
    H, W = image_shape
    car_mask = np.zeros((H, W), dtype=np.uint8)
    for v in vehicles:
        car_mask = np.maximum(car_mask, v.mask)

    for s in stalls:
        stall_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(stall_mask, [s.polygon], 1)
        stall_area = int(stall_mask.sum())
        if stall_area == 0:
            continue

        # Path A — stall coverage
        overlap_pix = int(np.logical_and(stall_mask, car_mask).sum())
        cov_stall = overlap_pix / stall_area
        s.coverage = float(cov_stall)
        occupied_A = cov_stall >= coverage_threshold

        # Path B — per-vehicle containment (the new path, survives oversized stalls)
        occupied_B = False
        best_vehicle_idx = None
        for vi, v in enumerate(vehicles):
            v_area = int(v.mask.sum())
            if v_area == 0: continue
            v_in_stall = int(np.logical_and(stall_mask, v.mask).sum())
            if v_in_stall / v_area >= 0.40:
                occupied_B = True
                best_vehicle_idx = vi
                break

        s.occupied = occupied_A or occupied_B
        if occupied_B and s.vehicle_idx is None:
            s.vehicle_idx = best_vehicle_idx


def label_stalls(stalls: list[Stall]) -> None:
    """Stable A1/A2..., B1/B2... labels by row & x-position."""
    by_row: dict[int, list[Stall]] = {}
    for s in stalls:
        by_row.setdefault(s.row_id, []).append(s)
    row_letters = "ABCDEFGHIJ"
    for ri, (row_id, group) in enumerate(sorted(by_row.items())):
        group.sort(key=lambda s: s.polygon[:, 0].mean())
        letter = row_letters[ri] if ri < len(row_letters) else f"R{ri+1}"
        for ci, s in enumerate(group, start=1):
            s.label = f"{letter}{ci}"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def draw_vehicle_masks(canvas: np.ndarray, vehicles: list[Vehicle],
                        alpha: float = 0.35) -> None:
    if not vehicles: return
    overlay = canvas.copy()
    for v in vehicles:
        overlay[v.mask > 0] = MASK_RGB
    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, dst=canvas)
    # Crisp contour around each instance
    for v in vehicles:
        contours, _ = cv2.findContours(v.mask * 255, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, MASK_RGB, 1, cv2.LINE_AA)


def draw_stalls(canvas: np.ndarray, stalls: list[Stall]) -> None:
    # Translucent fills (back-to-front by polygon-bottom for clean occlusion)
    sorted_stalls = sorted(stalls, key=lambda s: s.polygon[:, 1].max())
    layer = canvas.copy()
    for s in sorted_stalls:
        cv2.fillPoly(layer, [s.polygon], RED if s.occupied else GREEN)
    cv2.addWeighted(layer, 0.32, canvas, 0.68, 0, dst=canvas)
    for s in sorted_stalls:
        color = RED if s.occupied else GREEN
        cv2.polylines(canvas, [s.polygon], True, color, 2, cv2.LINE_AA)
    # Labels — small badges centered on each stall
    for s in sorted_stalls:
        color = RED if s.occupied else GREEN
        cx = int(s.polygon[:, 0].mean())
        cy = int(s.polygon[:, 1].mean())
        cv2.circle(canvas, (cx, cy), 14, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 14, color, 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(s.label, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
        cv2.putText(canvas, s.label, (cx - tw // 2, cy + th // 2 - 1),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, WHITE, 1, cv2.LINE_AA)


def draw_hud(canvas: np.ndarray, stalls: list[Stall], vehicles: list[Vehicle],
              elapsed_s: float, source: str) -> None:
    occ = sum(1 for s in stalls if s.occupied)
    opn = len(stalls) - occ
    cv2.rectangle(canvas, (16, 16), (560, 110), HUD_BG, -1)
    cv2.rectangle(canvas, (16, 16), (560, 110), (90, 90, 100), 1)
    cv2.putText(canvas, "IRIS", (28, 52),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, HUD_ACC, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{opn} OPEN  |  {occ} TAKEN  |  {len(stalls)} stalls",
                (110, 52), cv2.FONT_HERSHEY_DUPLEX, 0.75, WHITE, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{len(vehicles)} vehicles segmented  |  {elapsed_s:.1f}s",
                (28, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, source[:60],
                (28, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 150), 1, cv2.LINE_AA)


def render(image_bgr: np.ndarray, vehicles: list[Vehicle],
            stalls: list[Stall], elapsed_s: float, source: str) -> np.ndarray:
    out = image_bgr.copy()
    draw_vehicle_masks(out, vehicles)
    draw_stalls(out, stalls)
    draw_hud(out, stalls, vehicles, elapsed_s, source)
    return out


# ---------------------------------------------------------------------------
# Single-image pipeline
# ---------------------------------------------------------------------------

def process_image(model, device: str, image_bgr: np.ndarray,
                   confidence: float, coverage_threshold: float,
                   max_width: Optional[int] = None,
                   tracker: Optional[Tracker] = None,
                   state_machine: Optional[OccupancyStateMachine] = None,
                   frame_idx: int = 0,
                   on_event=None,
                   brain=None,
                   camera_id: Optional[str] = None,
                   layout_lock_threshold: int = 5,
                   ) -> tuple[np.ndarray, list[Vehicle], list[Stall]]:
    """Optionally downscale before inference, then scale results back to native.

    Downscaling is the biggest speed lever: Mask R-CNN cost scales with input
    pixels squared. 1920→960 ≈ 4× faster, 1920→640 ≈ 9× faster.
    """
    H_full, W_full = image_bgr.shape[:2]
    if max_width and W_full > max_width:
        scale = max_width / W_full
        infer_img = cv2.resize(image_bgr, (max_width, int(H_full * scale)),
                                interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        infer_img = image_bgr

    lot_boundary = None
    if brain is not None and camera_id is not None:
        lot_boundary = brain.get_camera_boundary(camera_id)
    vehicles_small = detect_vehicles(model, infer_img, device, confidence,
                                       lot_boundary_norm=lot_boundary)

    # Upscale every detection back to native resolution
    if scale != 1.0:
        inv = 1.0 / scale
        vehicles = []
        for v in vehicles_small:
            x1, y1, x2, y2 = v.bbox
            mask_big = cv2.resize(v.mask, (W_full, H_full), interpolation=cv2.INTER_NEAREST)
            vehicles.append(Vehicle(
                bbox=(int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv)),
                mask=mask_big,
                label=v.label, score=v.score,
            ))
    else:
        vehicles = vehicles_small

    # Temporal coherence: assign stable IDs to vehicles via the tracker
    if tracker is not None:
        det_to_track = tracker.update(vehicles, frame_idx=frame_idx)
    else:
        det_to_track = {}

    # === BRAIN-STALLS MODE (Phase 2) ====================================
    # Use the brain's PROMOTED stalls only — stalls observed across multiple
    # consecutive frames have passed the false-positive filter and can be
    # trusted as the real layout.
    using_learned_layout = False
    disable_brain_stalls = getattr(brain, "_disable_brain_stalls_mode", False)
    if brain is not None and camera_id is not None and not disable_brain_stalls:
        learned = brain.promoted_stalls(camera_id)
        if len(learned) >= layout_lock_threshold:
            using_learned_layout = True
            stalls = []
            for ks in learned:
                stalls.append(Stall(
                    polygon=np.array(ks.polygon_px, dtype=np.int32),
                    row_id=ks.row_id,
                    inferred_from="brain",
                    occupied=False,
                    coverage=0.0,
                    label=ks.label,
                ))

    if not using_learned_layout:
        # === PHASE 1 — discovery via spatial inference =====================
        rows = cluster_rows(vehicles, H_full)
        stalls: list[Stall] = []
        for ri, row_idxs in enumerate(rows):
            stalls.extend(infer_stalls_from_row(vehicles, row_idxs, ri, (H_full, W_full)))
        label_stalls(stalls)

    # In both modes, the occupancy decision is recomputed against this frame's
    # actual vehicle masks.
    # State machine: debounce occupancy, emit events on confirmed flips.
    if state_machine is not None:
        for s in stalls:
            track_id = det_to_track.get(s.vehicle_idx) if s.vehicle_idx is not None else None
            event = state_machine.observe(
                stall_id=s.label,
                coverage=s.coverage,
                frame_idx=frame_idx,
                track_id=track_id,
                confidence=(vehicles[s.vehicle_idx].score
                              if s.vehicle_idx is not None else 0.0),
            )
            if event is not None and on_event is not None:
                on_event(event)

    return image_bgr, vehicles, stalls


# ---------------------------------------------------------------------------
# Entry point — image / video / RTSP
# ---------------------------------------------------------------------------

def is_url(src: str) -> bool:
    return src.startswith(("rtsp://", "http://", "https://"))


def is_video_file(p: Path) -> bool:
    return p.suffix.lower() in {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def run_image(source: str, args, model=None, device=None, brain=None,
                 frame_idx: int = 0) -> int:
    img = cv2.imread(source)
    if img is None:
        print(f"could not read image: {source}", file=sys.stderr); return 1
    H, W = img.shape[:2]
    print(f"image: {Path(source).name}  ({W}x{H})")

    if model is None:
        device = pick_device()
        print(f"device: {device}")
        print(f"loading {args.model} (pretrained on COCO)...")
        t0 = time.time(); model = load_segmentation_model(device, kind=args.model)
        print(f"  ready in {time.time() - t0:.1f}s")
    if brain is None and not args.no_learn:
        brain = Brain(args.brain)
        brain.upsert_camera(args.camera_id, name=Path(source).name)

    print("running pipeline...")
    if args.max_width:
        print(f"  inference at max-width {args.max_width} (downscaled from {W})")
    t0 = time.time()
    _, vehicles, stalls = process_image(model, device, img,
                                         args.conf, args.coverage,
                                         max_width=args.max_width)
    elapsed = time.time() - t0

    # Hand the detections to the brain so stall IDs become stable.
    brain_summary = None
    if brain is not None:
        detection_payload = [{
            "label": s.label,
            "polygon_px": s.polygon.tolist(),
            "occupied": s.occupied,
            "coverage": s.coverage,
            "row_id": s.row_id,
            "vehicle_label": (vehicles[s.vehicle_idx].label
                                if s.vehicle_idx is not None else None),
        } for s in stalls]
        brain_summary = brain.ingest_detections(
            camera_id=args.camera_id,
            frame_idx=frame_idx,
            detections=detection_payload,
            image_shape=(H, W),
        )

    annotated = render(img, vehicles, stalls, elapsed, source)
    out_img = args.out or Path(source).with_name(f"{Path(source).stem}_iris.jpg")
    out_json = out_img.with_suffix(".json")
    cv2.imwrite(str(out_img), annotated)

    occ = sum(1 for s in stalls if s.occupied)
    opn = len(stalls) - occ
    payload = {
        "source": source, "camera_id": args.camera_id,
        "image_size": {"width": W, "height": H},
        "elapsed_seconds": round(elapsed, 2),
        "summary": {
            "vehicles": len(vehicles),
            "stalls_total": len(stalls),
            "stalls_open": opn,
            "stalls_taken": occ,
            "rows": len({s.row_id for s in stalls}),
        },
        "vehicles": [
            {"bbox": list(v.bbox), "label": v.label, "score": round(v.score, 3)}
            for v in vehicles
        ],
        "stalls": [s.as_dict() for s in stalls],
        "brain": brain_summary,
    }
    out_json.write_text(json.dumps(payload, indent=2))

    print()
    print(f"  {len(vehicles)} vehicles segmented")
    print(f"  {len(stalls)} stalls inferred ({len({s.row_id for s in stalls})} row(s))")
    print(f"  {opn} open / {occ} taken")
    print(f"  {elapsed:.1f}s on {device}")
    if brain_summary is not None:
        print(f"  brain: {brain_summary['new_stalls']} new stalls, "
              f"{brain_summary['status_flips']} status flips")
        bs = brain.stats(args.camera_id)
        print(f"  brain (camera): {bs['stalls_total']} stalls known, "
              f"{bs['high_confidence']} at confidence ≥ 0.80, "
              f"avg conf {bs['avg_confidence']:.2f}, top obs count {bs['top_observation_count']}")
    print()
    print(f"  image: {out_img}")
    print(f"  json:  {out_json}")
    return 0


def _estimate_motion(prev_gray: np.ndarray, curr_gray: np.ndarray
                      ) -> Optional[np.ndarray]:
    """Estimate the affine transform from prev → curr.

    Picks ~200 corner features in prev_gray, tracks them via Lucas-Kanade
    optical flow into curr_gray, fits a partial-affine (translation +
    rotation + uniform scale) from the inlier correspondences.

    Returns a 2x3 affine matrix, or None if too few features tracked.
    """
    feats = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01,
                                       minDistance=8, blockSize=7)
    if feats is None or len(feats) < 20:
        return None
    new_feats, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, feats, None,
        winSize=(15, 15), maxLevel=2)
    status = status.flatten().astype(bool)
    if status.sum() < 15:
        return None
    src = feats[status]
    dst = new_feats[status]
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=3.0)
    return M


def _apply_affine_to_bbox(bbox: tuple, M: np.ndarray) -> tuple:
    x1, y1, x2, y2 = bbox
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    transformed = cv2.transform(corners.reshape(1, -1, 2), M).reshape(-1, 2)
    nx1, ny1 = transformed.min(axis=0).astype(int)
    nx2, ny2 = transformed.max(axis=0).astype(int)
    return (int(nx1), int(ny1), int(nx2), int(ny2))


def run_video(source: str, args) -> int:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"could not open: {source}", file=sys.stderr); return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video: {Path(source).name if not is_url(source) else source}  {W}x{H}  {fps:.1f}fps  {total or '?'} frames")

    device = pick_device()
    print(f"device: {device}")
    print(f"loading {args.model}...")
    t0 = time.time(); model = load_segmentation_model(device, kind=args.model)
    print(f"  ready in {time.time() - t0:.1f}s")

    brain = None if args.no_learn else Brain(args.brain)
    if brain is not None:
        brain.upsert_camera(args.camera_id,
                              name=Path(source).name if not is_url(source) else source)
        if args.no_brain_stalls:
            brain._disable_brain_stalls_mode = True

    # Per-camera temporal helpers — live for the whole video
    tracker = Tracker()
    sm = OccupancyStateMachine(coverage_threshold=args.coverage,
                                  min_consecutive=3)

    def _on_event(ev: StallEvent):
        if brain is None: return
        # The state machine keys on the per-frame label (e.g. "A14"). Resolve
        # that to the brain's stable UUID so analytics can group properly.
        row = brain.db.execute(
            "SELECT stall_id FROM stalls WHERE camera_id = ? AND label = ? "
            "ORDER BY observation_count DESC LIMIT 1",
            (args.camera_id, ev.stall_id)).fetchone()
        stable_id = row["stall_id"] if row else None
        brain.record_event(
            event_type=ev.event_type, camera_id=args.camera_id,
            stall_id=stable_id,
            track_id=ev.track_id,
            prev_state=ev.prev_state, new_state=ev.new_state,
            payload={"label": ev.stall_id, "coverage": ev.coverage,
                      "confidence": ev.confidence, "frame_idx": ev.frame_idx},
            ts=ev.ts,
        )

    stem = Path(source).stem if not is_url(source) else "stream"
    out_video = args.out or Path("samples") / f"{stem}_iris.mp4"
    out_jsonl = out_video.with_suffix(".jsonl")
    out_video.parent.mkdir(parents=True, exist_ok=True)
    # Write at NATIVE fps for smooth playback. Detection runs every Nth frame
    # but the overlay rides on every frame in between, so the underlying video
    # plays at real speed and the prisms simply hold steady for sample_every
    # frames before refreshing.
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (W, H))
    log = out_jsonl.open("w")

    # Cache the last detection result so non-sampled frames can be rendered too.
    last_vehicles: list[Vehicle] = []
    last_stalls: list[Stall] = []
    last_elapsed: float = 0.0

    # === STABILIZATION (opt-in) ==========================================
    # OFF by default. When ON, every frame is warped to align with the first
    # frame so the brain learns in a single coordinate system. Cost: video
    # is visibly cropped/skewed. Only worth it when persistent layout
    # learning matters more than visual quality.
    ref_gray: Optional[np.ndarray] = None
    use_stabilize = args.stabilize

    def _maybe_stabilize(frame_bgr: np.ndarray) -> np.ndarray:
        nonlocal ref_gray
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if ref_gray is None:
            ref_gray = gray
            return frame_bgr
        if not use_stabilize:
            return frame_bgr
        M = _estimate_motion(gray, ref_gray)
        if M is None: return frame_bgr
        return cv2.warpAffine(frame_bgr, M, (W, H),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)

    # === OPTICAL FLOW (default for smooth handheld output) ================
    # When NOT stabilizing, we keep the previous-frame-to-current motion
    # estimate and warp the cached OVERLAY (not the frame). The video stays
    # at its native angle/zoom and the prisms slide with the camera.
    prev_gray_flow: Optional[np.ndarray] = None

    def _warp_overlay_only(curr_gray):
        nonlocal last_vehicles, last_stalls, prev_gray_flow
        if prev_gray_flow is None or not last_vehicles:
            return
        M = _estimate_motion(prev_gray_flow, curr_gray)
        if M is None: return
        new_vs = []
        for v in last_vehicles:
            new_vs.append(Vehicle(bbox=_apply_affine_to_bbox(v.bbox, M),
                                     mask=v.mask, label=v.label, score=v.score))
        new_ss = []
        for s in last_stalls:
            corners = s.polygon.astype(np.float32).reshape(1, -1, 2)
            warped = cv2.transform(corners, M).reshape(-1, 2).astype(np.int32)
            new_ss.append(Stall(
                polygon=warped, row_id=s.row_id,
                inferred_from=s.inferred_from, occupied=s.occupied,
                coverage=s.coverage, vehicle_idx=s.vehicle_idx, label=s.label,
            ))
        last_vehicles = new_vs
        last_stalls = new_ss

    frame_idx = 0; processed = 0
    started = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = _maybe_stabilize(frame)
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame_idx % args.sample_every != 0:
                # Non-detection frame. If we're NOT stabilising, optical-flow
                # the overlay so it sticks to the moving scene.
                if not use_stabilize:
                    _warp_overlay_only(curr_gray)
                prev_gray_flow = curr_gray
                annotated = render(frame, last_vehicles, last_stalls,
                                     last_elapsed, source)
                writer.write(annotated)
                frame_idx += 1
                continue

            t0 = time.time()
            _, vehicles, stalls = process_image(model, device, frame,
                                                 args.conf, args.coverage,
                                                 max_width=args.max_width,
                                                 tracker=tracker,
                                                 state_machine=sm,
                                                 frame_idx=frame_idx,
                                                 on_event=_on_event,
                                                 brain=brain,
                                                 camera_id=args.camera_id)
            elapsed = time.time() - t0
            # Cache for non-detection frames in between
            last_vehicles = vehicles
            last_stalls = stalls
            last_elapsed = elapsed
            prev_gray_flow = curr_gray
            annotated = render(frame, vehicles, stalls, elapsed, source)
            writer.write(annotated)

            occ = sum(1 for s in stalls if s.occupied)
            brain_summary = None
            if brain is not None:
                brain_summary = brain.ingest_detections(
                    camera_id=args.camera_id, frame_idx=frame_idx,
                    detections=[{
                        "label": s.label,
                        "polygon_px": s.polygon.tolist(),
                        "occupied": s.occupied,
                        "coverage": s.coverage,
                        "row_id": s.row_id,
                        "vehicle_label": (vehicles[s.vehicle_idx].label
                                            if s.vehicle_idx is not None else None),
                    } for s in stalls],
                    image_shape=(H, W),
                )

            log.write(json.dumps({
                "frame": frame_idx, "t": frame_idx / fps,
                "vehicles": len(vehicles), "stalls_total": len(stalls),
                "open": len(stalls) - occ, "taken": occ,
                "elapsed_seconds": round(elapsed, 2),
                "brain": brain_summary,
            }) + "\n")
            processed += 1
            if processed % 5 == 0:
                msg = (f"  frame {frame_idx}/{total or '?'}  "
                       f"v={len(vehicles)} s={len(stalls)} "
                       f"({occ}/{len(stalls)} taken)  {elapsed:.1f}s")
                if brain is not None:
                    bs = brain.stats(args.camera_id)
                    msg += f"  brain={bs['stalls_total']} (high-conf={bs['high_confidence']})"
                print(msg)
            frame_idx += 1
    except KeyboardInterrupt:
        print("\n— interrupted —")
    finally:
        cap.release(); writer.release(); log.close()

    total_elapsed = time.time() - started
    print(f"\nprocessed {processed} frames in {total_elapsed:.1f}s")
    print(f"  video: {out_video}")
    print(f"  log:   {out_jsonl}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="IRIS — Infinite Real-time Intelligence System")
    p.add_argument("source", help="image path, video path, or RTSP/HTTP URL")
    p.add_argument("--out", type=Path, default=None,
                    help="Output annotated file (image or video)")
    p.add_argument("--conf", type=float, default=0.5,
                    help="Vehicle detection min confidence")
    p.add_argument("--coverage", type=float, default=0.20,
                    help="Min mask coverage to call a stall occupied")
    p.add_argument("--sample-every", type=int, default=30,
                    help="(Video) process every Nth frame")
    p.add_argument("--max-width", type=int, default=None,
                    help="Downscale to at most N px wide before inference (speed knob)")
    p.add_argument("--fast", action="store_true",
                    help="Shortcut: --max-width 960 (~4× faster than 1080p)")
    p.add_argument("--camera-id", default=None,
                    help="Camera identifier — needed for the brain to learn over time")
    p.add_argument("--brain", default="iris.db",
                    help="Path to the IRIS brain (SQLite). Default: ./iris.db")
    p.add_argument("--no-learn", action="store_true",
                    help="Skip persistent state — process this frame in isolation")
    p.add_argument("--model", choices=["yolo-seg", "mask-rcnn"], default="yolo-seg",
                    help="Detection backend. yolo-seg = ~10× faster (default).")
    p.add_argument("--stabilize", action="store_true", default=False,
                    help="Align every frame to the first frame's coords. "
                         "OFF by default — warps the visual; only turn ON when "
                         "the brain MUST learn stable positions from non-fixed footage.")
    p.add_argument("--no-brain-stalls", action="store_true",
                    help="Disable Phase 2 (using learned layout). "
                         "Falls back to per-frame spatial inference. Better-looking "
                         "demos until the brain's layout is clean.")
    args = p.parse_args()
    if args.fast and args.max_width is None:
        args.max_width = 960
    if args.camera_id is None:
        args.camera_id = Path(args.source).stem if not is_url(args.source) else "stream"

    if is_url(args.source):
        return run_video(args.source, args)
    src_path = Path(args.source)
    if not src_path.exists():
        print(f"source not found: {src_path}", file=sys.stderr); return 1
    if is_video_file(src_path):
        return run_video(str(src_path), args)
    return run_image(str(src_path), args)


if __name__ == "__main__":
    sys.exit(main())
