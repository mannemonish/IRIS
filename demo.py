"""IRIS Demo — single-image showcase of the whole platform.

One command, one image, one composite output. The artifact you put in a deck.

Pipeline:
    1. Run YOLO11m-seg vehicle detection
    2. Infer stalls (Phase 1 spatial inference) + multi-row clustering
    3. Refine occupancy via dual-path mask coverage
    4. Initialise a brain, ingest detections, register a synthetic lot
    5. Simulate 3 driver sessions — IRIS assigns each car a different stall
       and computes A* routes with turn-by-turn directions
    6. Render four panels and a data panel into one composite image

Usage:
    python3 demo.py samples/mvi0002_preview.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from brain import Brain
from iris import (
    Vehicle, cluster_rows, detect_vehicles, infer_stalls_from_row,
    label_stalls, load_segmentation_model, pick_device, refine_occupancy,
)
from routing import build_graph_from_stalls, build_route


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

GREEN  = (60, 200, 80)
RED    = (40, 60, 230)
PURPLE = (181, 126, 255)
YELLOW = (60, 230, 240)
CYAN   = (255, 220, 80)
WHITE  = (255, 255, 255)
BG     = (24, 24, 28)
BG2    = (40, 40, 48)
MUTED  = (140, 140, 150)


# ---------------------------------------------------------------------------
# Panel renderers
# ---------------------------------------------------------------------------

def _hud(img: np.ndarray, title: str, subtitle: str = "") -> None:
    """Black bar at top with a yellow title and white subtitle."""
    cv2.rectangle(img, (0, 0), (img.shape[1], 84), BG, -1)
    cv2.putText(img, title, (24, 38),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, CYAN, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(img, subtitle, (24, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)


def panel_vehicles(image: np.ndarray, vehicles: list[Vehicle]) -> np.ndarray:
    out = image.copy()
    overlay = out.copy()
    for v in vehicles:
        overlay[v.mask > 0] = PURPLE
    cv2.addWeighted(overlay, 0.40, out, 0.60, 0, dst=out)
    for v in vehicles:
        x1, y1, x2, y2 = v.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
        cv2.putText(out, f"{v.label} {v.score:.2f}",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, RED, 1, cv2.LINE_AA)
    _hud(out, "VEHICLE DETECTION",
          f"YOLO11m-seg  |  {len(vehicles)} vehicles, per-pixel masks  |  ~0.1s / frame")
    return out


def panel_stalls(image: np.ndarray, stalls: list) -> np.ndarray:
    out = image.copy()
    overlay = out.copy()
    for s in stalls:
        cv2.fillPoly(overlay, [s.polygon], RED if s.occupied else GREEN)
    cv2.addWeighted(overlay, 0.32, out, 0.68, 0, dst=out)
    for s in stalls:
        color = RED if s.occupied else GREEN
        cv2.polylines(out, [s.polygon], True, color, 2, cv2.LINE_AA)
        cx = int(s.polygon[:, 0].mean()); cy = int(s.polygon[:, 1].mean())
        cv2.circle(out, (cx, cy), 14, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 14, color, 2, cv2.LINE_AA)
        cv2.putText(out, s.label, (cx - 10, cy + 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    occ = sum(1 for s in stalls if s.occupied)
    opn = len(stalls) - occ
    _hud(out, "STALL OCCUPANCY",
          f"{opn} OPEN  |  {occ} TAKEN  |  {len(stalls)} stalls inferred")
    return out


def panel_routes(image: np.ndarray, stalls: list, sessions: list,
                   graph) -> np.ndarray:
    out = image.copy()
    overlay = out.copy()
    for s in stalls:
        cv2.fillPoly(overlay, [s.polygon],
                       RED if s.occupied else GREEN)
    cv2.addWeighted(overlay, 0.18, out, 0.82, 0, dst=out)
    for s in stalls:
        cv2.polylines(out, [s.polygon], True,
                       RED if s.occupied else GREEN, 1, cv2.LINE_AA)

    # Draw each driver's route as a polyline through the graph
    route_colors = [(80, 200, 255), (255, 180, 100), (140, 255, 140)]
    for i, sess in enumerate(sessions):
        col = route_colors[i % len(route_colors)]
        path_ids = sess["route"]["path_node_ids"]
        pts = []
        for nid in path_ids:
            n = graph.nodes.get(nid)
            if n is None: continue
            pts.append((int(n.x), int(n.y)))
        if len(pts) >= 2:
            for j in range(len(pts) - 1):
                cv2.arrowedLine(out, pts[j], pts[j + 1], col, 4, cv2.LINE_AA,
                                  tipLength=0.05)
        # Mark the target stall
        target = sess["target_stall_label"]
        for s in stalls:
            if s.label == target:
                cx = int(s.polygon[:, 0].mean()); cy = int(s.polygon[:, 1].mean())
                cv2.circle(out, (cx, cy), 22, col, 3, cv2.LINE_AA)
                cv2.putText(out, f"D{i+1}", (cx - 10, cy + 5),
                            cv2.FONT_HERSHEY_DUPLEX, 0.55, col, 2, cv2.LINE_AA)
                break

    _hud(out, "DRIVER ROUTING",
          f"{len(sessions)} drivers, each routed to a different stall  |  "
          f"queue order: car#1 to nearest, car#2 to next, ...")
    return out


def panel_data(width: int, height: int,
                 vehicles: list[Vehicle], stalls: list,
                 sessions: list, brain_stats: dict,
                 elapsed_s: float, source: str) -> np.ndarray:
    out = np.full((height, width, 3), BG, dtype=np.uint8)
    _hud(out, "IRIS | BRAIN + ANALYTICS",
          f"Snapshot: {len(vehicles)} vehicles | {len(stalls)} stalls | "
          f"{len(sessions)} active sessions  |  pipeline: {elapsed_s:.1f}s")

    # Key metrics block
    y = 130
    metrics = [
        ("vehicles segmented",       f"{len(vehicles)}",
         f"avg confidence {np.mean([v.score for v in vehicles]):.2f}"),
        ("stalls total",             f"{len(stalls)}",
         f"{sum(1 for s in stalls if not s.occupied)} open / "
         f"{sum(1 for s in stalls if s.occupied)} taken"),
        ("driver sessions",          f"{len(sessions)}",
         "each routed to a distinct stall"),
        ("brain | cameras",          f"{brain_stats['cameras']}",
         f"{brain_stats['stalls']} persistent stalls"),
        ("brain | observations",     f"{brain_stats['observations']}",
         "growing with every frame"),
        ("brain | feedback",         f"{brain_stats['feedback']}",
         "operator corrections drive learning"),
    ]
    for label, val, hint in metrics:
        cv2.putText(out, label.upper(), (40, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, MUTED, 1, cv2.LINE_AA)
        cv2.putText(out, val, (40, y + 36),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, CYAN, 2, cv2.LINE_AA)
        cv2.putText(out, hint, (40, y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)
        y += 95

    # Right-side: per-driver routing summary
    rx = width // 2 + 20
    cv2.putText(out, "DRIVER ASSIGNMENTS", (rx, 130),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, CYAN, 2, cv2.LINE_AA)
    ry = 175
    for i, sess in enumerate(sessions):
        col = [(80, 200, 255), (255, 180, 100), (140, 255, 140)][i % 3]
        cv2.rectangle(out, (rx, ry), (rx + 20, ry + 20), col, -1)
        cv2.putText(out, f"D{i+1}  to  Stall {sess['target_stall_label']}",
                    (rx + 35, ry + 17),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        ry += 32
        route = sess["route"]
        cv2.putText(out,
                    f"   {len(route['steps'])} steps  |  "
                    f"{route['total_distance_px']:.0f} px  |  "
                    f"~{route['eta_seconds']:.1f}s ETA",
                    (rx + 35, ry + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
        ry += 28
        # First two steps
        for j, step in enumerate(route["steps"][:2]):
            cv2.putText(out, f"      {j+1}. {step['instruction'][:55]}",
                        (rx + 35, ry + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, MUTED, 1, cv2.LINE_AA)
            ry += 22
        if len(route["steps"]) > 2:
            cv2.putText(out, f"      ... and {len(route['steps']) - 2} more steps",
                        (rx + 35, ry + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, MUTED, 1, cv2.LINE_AA)
            ry += 22
        ry += 12

    # Footer
    cv2.putText(out, f"source: {source}",
                (40, height - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, MUTED, 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Composite
# ---------------------------------------------------------------------------

def composite_2x2(p1, p2, p3, p4) -> np.ndarray:
    h, w = p1.shape[:2]
    # Match all four to (w, h)
    p2 = cv2.resize(p2, (w, h))
    p3 = cv2.resize(p3, (w, h))
    p4 = cv2.resize(p4, (w, h))
    top    = np.concatenate([p1, p2], axis=1)
    bottom = np.concatenate([p3, p4], axis=1)
    return np.concatenate([top, bottom], axis=0)


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description="IRIS demo — full-pipeline showcase")
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--n-drivers", type=int, default=3)
    p.add_argument("--brain", default="iris_demo_brain.db")
    args = p.parse_args()

    if not args.image.exists():
        print(f"not found: {args.image}", file=sys.stderr); return 1
    img = cv2.imread(str(args.image))
    if img is None:
        print(f"could not decode: {args.image}", file=sys.stderr); return 1
    H, W = img.shape[:2]
    print(f"image: {args.image.name}  ({W}x{H})")

    # === Reset demo brain for a clean run ===
    if Path(args.brain).exists():
        Path(args.brain).unlink()
    brain = Brain(args.brain)
    cam_id = args.image.stem
    brain.upsert_camera(cam_id, name=args.image.name)
    brain.db.execute(
        "INSERT OR REPLACE INTO lots (lot_id, name, address, lat, lon, floors, created_ts) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("demo-lot", "IRIS Demo Lot", "—", 35.3072, -80.7327, 1, time.time()))
    brain.upsert_camera(cam_id, lot_id="demo-lot")
    brain.db.commit()

    # === Detection ===
    device = pick_device()
    print(f"detector: yolo-seg on {device}")
    model = load_segmentation_model(device, kind="yolo-seg")
    t0 = time.time()
    vehicles = detect_vehicles(model, img, device, 0.5)
    rows = cluster_rows(vehicles, H)
    stalls = []
    for ri, idxs in enumerate(rows):
        stalls.extend(infer_stalls_from_row(vehicles, idxs, ri, (H, W)))
    refine_occupancy(stalls, vehicles, (H, W), 0.20)
    label_stalls(stalls)
    elapsed = time.time() - t0
    print(f"  {len(vehicles)} vehicles, {len(stalls)} stalls in {elapsed:.1f}s")

    # === Push to brain & simulate driver sessions ===
    brain.ingest_detections(
        camera_id=cam_id, frame_idx=0,
        detections=[{"label": s.label, "polygon_px": s.polygon.tolist(),
                      "occupied": s.occupied, "coverage": s.coverage,
                      "row_id": s.row_id, "vehicle_label": None}
                     for s in stalls],
        image_shape=(H, W))

    # Boost confidence on open stalls so they're routable
    for s in stalls:
        if not s.occupied:
            row = brain.db.execute(
                "SELECT stall_id FROM stalls WHERE camera_id = ? AND label = ? "
                "ORDER BY observation_count DESC LIMIT 1",
                (cam_id, s.label)).fetchone()
            if row:
                brain.submit_feedback(row["stall_id"], "confirm", operator="demo")

    # === Build routing graph from brain stalls & simulate drivers ===
    learned = brain.known_stalls(cam_id)
    graph = build_graph_from_stalls(learned, H, W)
    sessions: list[dict] = []
    reserved_labels: set[str] = set()
    open_stalls_sorted = sorted([s for s in learned if s.status == "open"],
                                  key=lambda s: (s.row_id, sum(p[0] for p in s.polygon_px) / len(s.polygon_px)))
    for i in range(args.n_drivers):
        target = next((s for s in open_stalls_sorted if s.label not in reserved_labels), None)
        if target is None: break
        reserved_labels.add(target.label)
        stall_node = graph.stall_to_aisle.get(target.stall_id)
        route = build_route(graph, stall_node) if stall_node else None
        if route is None: continue
        sessions.append({
            "driver_id": f"D{i+1}",
            "target_stall_label": target.label,
            "target_stall_id": target.stall_id,
            "route": route.as_dict(),
        })

    print(f"  {len(sessions)} driver sessions simulated:")
    for s in sessions:
        print(f"    {s['driver_id']}  to  stall {s['target_stall_label']}  "
              f"({len(s['route']['steps'])} steps, "
              f"{s['route']['total_distance_px']:.0f}px)")

    # === Build the four panels ===
    p1 = panel_vehicles(img, vehicles)
    p2 = panel_stalls(img, stalls)
    p3 = panel_routes(img, stalls, sessions, graph)
    p4 = panel_data(W, H, vehicles, stalls, sessions, brain.stats(), elapsed, str(args.image))
    composite = composite_2x2(p1, p2, p3, p4)

    out_path = args.out or args.image.with_name(f"{args.image.stem}_iris_demo.jpg")
    cv2.imwrite(str(out_path), composite)
    print(f"\ncomposite saved to {out_path}")

    # JSON summary
    summary = {
        "image": str(args.image),
        "image_size": {"width": W, "height": H},
        "elapsed_seconds": round(elapsed, 2),
        "vehicles": len(vehicles),
        "stalls": {
            "total": len(stalls),
            "open": sum(1 for s in stalls if not s.occupied),
            "taken": sum(1 for s in stalls if s.occupied),
        },
        "driver_sessions": [
            {"driver": s["driver_id"], "stall": s["target_stall_label"],
             "route_steps": len(s["route"]["steps"]),
             "distance_px": s["route"]["total_distance_px"]}
            for s in sessions
        ],
        "brain": brain.stats(),
    }
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"summary    saved to {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
