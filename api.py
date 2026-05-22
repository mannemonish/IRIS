"""IRIS API — HTTP layer exposing the brain.

This is what turns IRIS from "tool on my laptop" into "platform for Sightline."

Endpoints (all JSON):

    GET  /health                              brain stats + model state
    GET  /cameras                             list every registered camera
    POST /cameras                             register a new camera (+ optional RTSP url)
    GET  /cameras/<camera_id>                 current per-camera state
    POST /cameras/<camera_id>/observe         upload an image, run detection, update brain
    POST /cameras/<camera_id>/observe_url     pull one frame from camera's RTSP/HTTP url

    GET  /lots                                list lots
    POST /lots                                create a lot
    GET  /lots/<lot_id>/availability          aggregated availability across the lot's cameras

    POST /find-parking                        driver query: pick best lot near destination
    POST /sessions                            driver starts a session → IRIS assigns a stall
    GET  /sessions/<session_id>               session state
    DELETE /sessions/<session_id>             driver parked / abandoned → release reservation

    POST /feedback                            operator correction (confirm / reject / edit)

    GET  /                                    serves the operator dashboard (dashboard.html)
    GET  /driver                              serves the driver UI (driver.html if present)

Run:
    python3 api.py                       # 0.0.0.0:8100, loads ./iris.db
    python3 api.py --port 9000 --brain ./mybrain.db
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from brain import Brain
from iris import (
    cluster_rows,
    detect_vehicles,
    infer_stalls_from_row,
    label_stalls,
    load_segmentation_model,
    pick_device,
    refine_occupancy,
)
from routing import route_to_stall


# ---------------------------------------------------------------------------
# Pydantic schemas (clear request/response shapes)
# ---------------------------------------------------------------------------

class CameraIn(BaseModel):
    camera_id: str
    name: Optional[str] = None
    lot_id: Optional[str] = None
    stream_url: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None


class LotIn(BaseModel):
    lot_id: str
    name: str
    address: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    floors: int = 1
    rate_per_hour: Optional[float] = None


class FindParkingIn(BaseModel):
    lat: float
    lon: float
    top_k: int = 3


class SessionIn(BaseModel):
    lot_id: str
    driver_id: Optional[str] = None
    preferred_camera_id: Optional[str] = None


class FeedbackIn(BaseModel):
    stall_id: str
    kind: str                                    # "confirm" | "reject" | "edit_polygon" | "reassign_label"
    payload: Optional[dict] = None
    operator: Optional[str] = ""


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(brain_path: str = "iris.db", conf: float = 0.5,
                coverage: float = 0.20, max_width: Optional[int] = 960) -> FastAPI:
    app = FastAPI(title="IRIS API", version="0.1.0",
                   description="The HTTP layer for IRIS — the brain that powers Sightline.")

    # Shared, lazy-loaded model + brain
    app.state.brain = Brain(brain_path)
    app.state.model = None
    app.state.device = None
    app.state.conf = conf
    app.state.coverage = coverage
    app.state.max_width = max_width

    def get_model():
        if app.state.model is None:
            app.state.device = pick_device()
            print(f"[api] loading Mask R-CNN on {app.state.device}...")
            t0 = time.time()
            app.state.model = load_segmentation_model(app.state.device)
            print(f"[api] model ready in {time.time() - t0:.1f}s")
        return app.state.model, app.state.device

    # --------------------------------------------------------------- health
    @app.get("/health")
    def health():
        stats = app.state.brain.stats()
        return {
            "ok": True,
            "model_loaded": app.state.model is not None,
            "device": app.state.device,
            "brain": stats,
        }

    # -------------------------------------------------------------- cameras
    @app.get("/cameras")
    def list_cameras():
        rows = app.state.brain.db.execute(
            "SELECT camera_id, name, lot_id, last_seen_ts, frame_count, metadata_json "
            "FROM cameras ORDER BY last_seen_ts DESC NULLS LAST").fetchall()
        return {"cameras": [_camera_to_dict(r) for r in rows]}

    @app.post("/cameras", status_code=201)
    def create_camera(c: CameraIn):
        meta = {}
        if c.lat is not None: meta["lat"] = c.lat
        if c.lon is not None: meta["lon"] = c.lon
        if c.stream_url:      meta["stream_url"] = c.stream_url
        app.state.brain.upsert_camera(c.camera_id, name=c.name,
                                          lot_id=c.lot_id, metadata=meta)
        return {"camera_id": c.camera_id, "metadata": meta}

    @app.get("/cameras/{camera_id}")
    def get_camera(camera_id: str):
        row = app.state.brain.db.execute(
            "SELECT * FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"camera {camera_id!r} not found")
        stalls = app.state.brain.known_stalls(camera_id)
        cam_stats = app.state.brain.stats(camera_id)
        return {
            "camera": _camera_to_dict(row),
            "stats": cam_stats,
            "stalls": [s.as_dict() for s in stalls],
        }

    @app.post("/cameras/{camera_id}/observe")
    async def observe(camera_id: str, file: UploadFile = File(...),
                       frame_idx: int = 0):
        data = await file.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "could not decode upload as an image")
        model, device = get_model()
        H, W = img.shape[:2]
        app.state.brain.upsert_camera(camera_id, name=file.filename)
        return _run_detection_and_ingest(app, camera_id, img, model, device, frame_idx)

    @app.post("/cameras/{camera_id}/observe_url")
    def observe_url(camera_id: str, frame_idx: int = 0):
        """Pull a single frame from the camera's registered stream_url and process it."""
        row = app.state.brain.db.execute(
            "SELECT metadata_json FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"camera {camera_id!r} not found")
        meta = json.loads(row["metadata_json"] or "{}")
        url = meta.get("stream_url")
        if not url:
            raise HTTPException(400, "camera has no stream_url registered")
        cap = cv2.VideoCapture(url)
        ok, frame = cap.read(); cap.release()
        if not ok or frame is None:
            raise HTTPException(502, f"could not read frame from {url}")
        model, device = get_model()
        return _run_detection_and_ingest(app, camera_id, frame, model, device, frame_idx)

    # ----------------------------------------------------------------- lots
    @app.get("/lots")
    def list_lots():
        rows = app.state.brain.db.execute(
            "SELECT * FROM lots ORDER BY name").fetchall()
        return {"lots": [_lot_to_dict(r, app.state.brain) for r in rows]}

    @app.post("/lots", status_code=201)
    def create_lot(l: LotIn):
        now = time.time()
        rate_json = json.dumps({"per_hour": l.rate_per_hour}) if l.rate_per_hour else None
        app.state.brain.db.execute(
            "INSERT OR REPLACE INTO lots (lot_id, name, address, lat, lon, floors, rate_json, created_ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (l.lot_id, l.name, l.address, l.lat, l.lon, l.floors, rate_json, now))
        app.state.brain.db.commit()
        return {"lot_id": l.lot_id, "created_ts": now}

    @app.get("/lots/{lot_id}/availability")
    def lot_availability(lot_id: str):
        row = app.state.brain.db.execute(
            "SELECT * FROM lots WHERE lot_id = ?", (lot_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"lot {lot_id!r} not found")
        cameras = app.state.brain.db.execute(
            "SELECT camera_id FROM cameras WHERE lot_id = ?", (lot_id,)).fetchall()
        cam_ids = [c["camera_id"] for c in cameras]
        per_cam = []
        total_stalls = total_open = total_taken = total_high_conf = 0
        for cid in cam_ids:
            st = app.state.brain.stats(cid)
            per_cam.append(st)
            total_stalls    += st["stalls_total"]
            total_open      += st["open"]
            total_taken     += st["taken"]
            total_high_conf += st["high_confidence"]
        reserved = _reserved_stalls_for_lot(app, lot_id)
        # Effective open = open AND not reserved
        return {
            "lot": _lot_to_dict(row, app.state.brain),
            "summary": {
                "stalls_total":  total_stalls,
                "taken":         total_taken,
                "open":          total_open,
                "reserved":      len(reserved),
                "open_effective": max(0, total_open - len(reserved)),
                "high_confidence": total_high_conf,
            },
            "per_camera": per_cam,
            "active_sessions": len(reserved),
        }

    # -------------------------------------------------------- find parking
    @app.post("/find-parking")
    def find_parking(q: FindParkingIn):
        """Rank lots by (availability, distance). Returns up to top_k."""
        rows = app.state.brain.db.execute("SELECT * FROM lots").fetchall()
        candidates = []
        for r in rows:
            if r["lat"] is None or r["lon"] is None:
                continue
            avail = lot_availability(r["lot_id"])
            d_m = _haversine_meters(q.lat, q.lon, r["lat"], r["lon"])
            open_eff = avail["summary"]["open_effective"]
            # Simple score: heavy availability weight, distance penalty
            score = (open_eff * 50) - d_m
            candidates.append({
                "lot": avail["lot"],
                "distance_m": round(d_m, 1),
                "availability": avail["summary"],
                "score": round(score, 2),
            })
        candidates.sort(key=lambda c: -c["score"])
        return {"results": candidates[: q.top_k]}

    # ------------------------------------------------------------- sessions
    @app.post("/sessions", status_code=201)
    def start_session(s: SessionIn):
        """Driver starts a session — IRIS assigns the closest open high-confidence stall.

        Stalls already targeted by another active session are excluded → so the
        car behind you gets the second-nearest spot, not yours.
        """
        # Find cameras in this lot
        cams = app.state.brain.db.execute(
            "SELECT camera_id FROM cameras WHERE lot_id = ?", (s.lot_id,)).fetchall()
        if not cams:
            raise HTTPException(404, f"lot {s.lot_id!r} has no cameras")
        reserved = _reserved_stalls_for_lot(app, s.lot_id)
        # Walk every camera, take the best open high-confidence stall
        best = None
        for cam in cams:
            stalls = app.state.brain.known_stalls(cam["camera_id"])
            for st in stalls:
                if st.status != "open":            continue
                if st.confidence < 0.15:            continue   # accept any observed stall
                if st.stall_id in reserved:         continue
                # "Nearest" proxy: row first (closer to entrance), then x-position
                priority = (st.row_id, sum(p[0] for p in st.polygon_px) / len(st.polygon_px))
                if best is None or priority < best[0]:
                    best = (priority, st)
        if best is None:
            raise HTTPException(409, "no open high-confidence stalls available right now")
        chosen = best[1]

        # Synthesize a graph from this camera's stalls and route to the chosen stall
        route = route_to_stall(app.state.brain, chosen.camera_id, chosen.stall_id)

        session_id = str(uuid.uuid4())
        now = time.time()
        app.state.brain.db.execute(
            "INSERT INTO sessions (session_id, driver_id, lot_id, target_stall_id, state, created_ts, last_update_ts) "
            "VALUES (?, ?, ?, ?, 'active', ?, ?)",
            (session_id, s.driver_id, s.lot_id, chosen.stall_id, now, now))
        app.state.brain.db.commit()
        queue_position = 1 + len(reserved)
        return {
            "session_id": session_id,
            "lot_id": s.lot_id,
            "target_stall": chosen.as_dict(),
            "queue_position": queue_position,
            "created_ts": now,
            "route": route.as_dict() if route else None,
        }

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str):
        row = app.state.brain.db.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"session {session_id!r} not found")
        stall = None
        if row["target_stall_id"]:
            st_row = app.state.brain.db.execute(
                "SELECT * FROM stalls WHERE stall_id = ?", (row["target_stall_id"],)).fetchone()
            if st_row:
                stall = app.state.brain._row_to_stall(st_row).as_dict()
        return {"session": dict(row), "target_stall": stall}

    @app.delete("/sessions/{session_id}")
    def end_session(session_id: str):
        row = app.state.brain.db.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"session {session_id!r} not found")
        app.state.brain.db.execute(
            "UPDATE sessions SET state = 'parked', last_update_ts = ? WHERE session_id = ?",
            (time.time(), session_id))
        app.state.brain.db.commit()
        return {"session_id": session_id, "state": "parked"}

    # ------------------------------------------------------------- feedback
    @app.post("/feedback")
    def feedback(f: FeedbackIn):
        app.state.brain.submit_feedback(f.stall_id, f.kind,
                                            payload=f.payload, operator=f.operator or "")
        return {"ok": True}

    # ------------------------------------------------------- events stream
    @app.get("/events")
    def list_events(camera_id: Optional[str] = None,
                     lot_id: Optional[str] = None,
                     event_type: Optional[str] = None,
                     since_seconds: Optional[int] = None,
                     limit: int = 50):
        since_ts = time.time() - since_seconds if since_seconds else None
        events = app.state.brain.recent_events(
            camera_id=camera_id, lot_id=lot_id, event_type=event_type,
            since_ts=since_ts, limit=limit)
        return {"count": len(events), "events": events}

    @app.get("/lots/{lot_id}/events")
    def lot_events(lot_id: str, since_seconds: int = 3600, limit: int = 100):
        events = app.state.brain.recent_events(
            lot_id=lot_id, since_ts=time.time() - since_seconds, limit=limit)
        return {"lot_id": lot_id, "since_seconds": since_seconds,
                "count": len(events), "events": events}

    # ----------------------------------------------------------- analytics
    @app.get("/lots/{lot_id}/analytics")
    def lot_analytics(lot_id: str, days_back: int = 7):
        return app.state.brain.analytics_lot(lot_id, days_back=days_back)

    @app.get("/lots/{lot_id}/forecast")
    def lot_forecast(lot_id: str, hour_of_day: Optional[int] = None,
                       days_back: int = 14):
        return app.state.brain.forecast_lot(lot_id, hour_of_day=hour_of_day,
                                                days_back=days_back)

    # ------------------------------------------------------------ alerts
    @app.get("/alerts")
    def all_alerts():
        return {"alerts": app.state.brain.anomalies()}

    @app.get("/lots/{lot_id}/alerts")
    def lot_alerts(lot_id: str):
        return {"lot_id": lot_id,
                "alerts": app.state.brain.anomalies(lot_id=lot_id)}

    # ------------------------------------------------------ review queue
    @app.get("/review-queue")
    def review_queue_all(limit: int = 20):
        return {"queue": app.state.brain.review_queue(limit=limit)}

    @app.get("/lots/{lot_id}/review-queue")
    def review_queue_lot(lot_id: str, limit: int = 20):
        return {"lot_id": lot_id,
                "queue": app.state.brain.review_queue(lot_id=lot_id, limit=limit)}

    # ---------------------------------------------------- onboarding wizard
    class OnboardingTestCamera(BaseModel):
        url: str

    class OnboardingObserveBody(BaseModel):
        image_b64: str
        lot: dict

    @app.post("/api/onboarding/test-camera")
    def onboarding_test_camera(body: OnboardingTestCamera):
        """Try to read one frame from the operator's camera URL.

        Works for RTSP, HTTP MJPEG, or video files reachable from this host.
        Returns a base64 JPEG preview the wizard can show inline.
        """
        import base64
        try:
            cap = cv2.VideoCapture(body.url)
            ok, frame = cap.read()
            cap.release()
        except Exception as e:
            return JSONResponse(status_code=502, content={"error": str(e)})
        if not ok or frame is None:
            return JSONResponse(status_code=502, content={
                "error": "couldn't pull a frame from that URL — check it's reachable from our network"})
        # Encode preview
        ok2, buf = cv2.imencode(".jpg", frame,
                                  [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok2:
            return JSONResponse(status_code=500, content={"error": "couldn't encode preview"})
        return {"image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                "width": frame.shape[1], "height": frame.shape[0]}

    @app.post("/api/onboarding/observe")
    def onboarding_observe(body: OnboardingObserveBody):
        """Run a one-frame detection on the operator's uploaded/captured image.

        Side-effects:
          - creates the lot record from body.lot
          - creates a camera record bound to the lot
          - persists the first observation to the brain
        Returns the annotated frame + summary stats.
        """
        import base64, time as _t, uuid as _uuid
        try:
            img_bytes = base64.b64decode(body.image_b64)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None: raise ValueError("bad image")
        except Exception as e:
            return JSONResponse(status_code=400, content={"error": str(e)})

        H, W = img.shape[:2]
        model, device = get_model()

        # Run detection + stall inference (reuse the pipeline)
        from iris import (Vehicle, cluster_rows, infer_stalls_from_row,
                          label_stalls, refine_occupancy, render)
        # downscale for speed
        mw = app.state.max_width
        if mw and W > mw:
            scale = mw / W
            infer = cv2.resize(img, (mw, int(H * scale)), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0; infer = img
        vehicles_small = detect_vehicles(model, infer, device, app.state.conf)
        inv = 1.0 / scale
        vehicles = []
        for v in vehicles_small:
            x1, y1, x2, y2 = v.bbox
            mask_big = cv2.resize(v.mask, (W, H), interpolation=cv2.INTER_NEAREST)
            vehicles.append(Vehicle(
                bbox=(int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv)),
                mask=mask_big, label=v.label, score=v.score,
            ))
        rows = cluster_rows(vehicles, H)
        stalls = []
        for ri, idxs in enumerate(rows):
            stalls.extend(infer_stalls_from_row(vehicles, idxs, ri, (H, W)))
        refine_occupancy(stalls, vehicles, (H, W), app.state.coverage)
        label_stalls(stalls)

        # Register the lot + camera in the brain
        lot_id = f"lot-{_uuid.uuid4().hex[:8]}"
        cam_id = f"cam-{_uuid.uuid4().hex[:8]}"
        lot = body.lot
        now = _t.time()
        rate = lot.get("rate_per_hour") or 0
        app.state.brain.db.execute(
            "INSERT OR REPLACE INTO lots (lot_id, name, address, floors, rate_json, created_ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (lot_id, lot.get("name", "My Lot"), lot.get("address", ""), 1,
             json.dumps({"per_hour": rate, "hours": lot.get("hours")}), now))
        app.state.brain.upsert_camera(cam_id,
                                          name=f"{lot.get('name', 'Camera')} — main",
                                          lot_id=lot_id)
        app.state.brain.db.commit()

        # Ingest this first observation
        app.state.brain.ingest_detections(
            camera_id=cam_id, frame_idx=0,
            detections=[{
                "label": s.label, "polygon_px": s.polygon.tolist(),
                "occupied": s.occupied, "coverage": s.coverage,
                "row_id": s.row_id,
                "vehicle_label": (vehicles[s.vehicle_idx].label
                                  if s.vehicle_idx is not None else None),
            } for s in stalls],
            image_shape=(H, W),
        )

        # Render annotated preview
        annotated = render(img, vehicles, stalls, 0.5, "onboarding")
        ok2, buf = cv2.imencode(".jpg", annotated,
                                  [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok2 else ""

        occ = sum(1 for s in stalls if s.occupied)
        return {
            "lot_id": lot_id, "camera_id": cam_id,
            "vehicles": len(vehicles),
            "stalls_total": len(stalls),
            "stalls_open": len(stalls) - occ,
            "stalls_taken": occ,
            "annotated_b64": b64,
        }

    # ---------------------------------------------------------------- pages
    static_dir = Path(__file__).parent
    if (static_dir / "onboarding.html").exists():
        @app.get("/onboard")
        def onboarding_page(): return FileResponse(static_dir / "onboarding.html")
    if (static_dir / "dashboard.html").exists():
        @app.get("/")
        def root(): return FileResponse(static_dir / "dashboard.html")
    if (static_dir / "driver.html").exists():
        @app.get("/driver")
        def driver(): return FileResponse(static_dir / "driver.html")

    return app


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _camera_to_dict(r) -> dict:
    meta = json.loads(r["metadata_json"] or "{}") if r["metadata_json"] else {}
    return {
        "camera_id": r["camera_id"],
        "name": r["name"], "lot_id": r["lot_id"],
        "last_seen_ts": r["last_seen_ts"],
        "frame_count": r["frame_count"],
        "stream_url": meta.get("stream_url"),
        "lat": meta.get("lat"), "lon": meta.get("lon"),
    }


def _lot_to_dict(r, brain: Brain) -> dict:
    return {
        "lot_id": r["lot_id"], "name": r["name"], "address": r["address"],
        "lat": r["lat"], "lon": r["lon"], "floors": r["floors"],
        "rate_per_hour": (json.loads(r["rate_json"])["per_hour"] if r["rate_json"] else None),
    }


def _reserved_stalls_for_lot(app, lot_id: str) -> set[str]:
    rows = app.state.brain.db.execute(
        "SELECT target_stall_id FROM sessions "
        "WHERE lot_id = ? AND state = 'active' AND target_stall_id IS NOT NULL",
        (lot_id,)).fetchall()
    return {r["target_stall_id"] for r in rows}


def _haversine_meters(lat1, lon1, lat2, lon2) -> float:
    R = 6_371_000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _run_detection_and_ingest(app, camera_id, img, model, device, frame_idx):
    H, W = img.shape[:2]
    # Downscale for speed
    mw = app.state.max_width
    if mw and W > mw:
        scale = mw / W
        infer = cv2.resize(img, (mw, int(H * scale)), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0; infer = img
    vehicles_small = detect_vehicles(model, infer, device, app.state.conf)
    inv = 1.0 / scale
    from iris import Vehicle  # avoid top-level circular concerns
    vehicles = []
    for v in vehicles_small:
        x1, y1, x2, y2 = v.bbox
        mask_big = cv2.resize(v.mask, (W, H), interpolation=cv2.INTER_NEAREST)
        vehicles.append(Vehicle(
            bbox=(int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv)),
            mask=mask_big, label=v.label, score=v.score,
        ))
    rows = cluster_rows(vehicles, H)
    stalls = []
    for ri, idxs in enumerate(rows):
        stalls.extend(infer_stalls_from_row(vehicles, idxs, ri, (H, W)))
    refine_occupancy(stalls, vehicles, (H, W), app.state.coverage)
    label_stalls(stalls)

    summary = app.state.brain.ingest_detections(
        camera_id=camera_id, frame_idx=frame_idx,
        detections=[{
            "label": s.label, "polygon_px": s.polygon.tolist(),
            "occupied": s.occupied, "coverage": s.coverage,
            "row_id": s.row_id,
            "vehicle_label": (vehicles[s.vehicle_idx].label
                                if s.vehicle_idx is not None else None),
        } for s in stalls],
        image_shape=(H, W),
    )
    return {
        "camera_id": camera_id,
        "image_size": {"width": W, "height": H},
        "vehicles": len(vehicles),
        "stalls": len(stalls),
        "open": sum(1 for s in stalls if not s.occupied),
        "taken": sum(1 for s in stalls if s.occupied),
        "brain": summary,
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="IRIS API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--brain", default="iris.db")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--coverage", type=float, default=0.20)
    p.add_argument("--max-width", type=int, default=960)
    args = p.parse_args()

    import uvicorn
    app = create_app(args.brain, conf=args.conf, coverage=args.coverage,
                       max_width=args.max_width)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
