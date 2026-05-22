"""IRIS Brain — persistent state that survives across runs.

Without this, IRIS is just a stateless detector. With it, IRIS learns:
  * stall IDs become STABLE across frames (S1 in frame 0 = S1 in frame 1000)
  * stalls observed consistently gain CONFIDENCE
  * operator feedback is HIGH SIGNAL and boosts confidence fast
  * cameras and lots accumulate metadata over time

Schema (SQLite, lives at ./iris.db unless overridden):

    cameras       one row per security feed
    stalls        STABLE stalls per camera (learned, not re-detected)
    observations  one row per (stall, frame) — supports occupancy history
    feedback      operator corrections — these matter more than passive obs
    lots          groups of cameras + business metadata
    sessions      driver journeys

The "learning" is in two places:
  1. _match_or_create_stall — new candidates merge into existing high-IoU
     stalls, otherwise they become new candidates. Multiple consistent
     observations promote a candidate to "stable" status.
  2. Confidence math — every observation nudges a stall's confidence toward
     the observed state. Operator feedback uses a much larger nudge.

The shape is meant to be small enough to fit in your head, but solid enough
that adding new behaviours (chat, routing, prediction) is just SQL.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    camera_id     TEXT PRIMARY KEY,
    name          TEXT,
    lot_id        TEXT,
    last_seen_ts  REAL,
    frame_count   INTEGER DEFAULT 0,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS stalls (
    stall_id        TEXT PRIMARY KEY,
    camera_id       TEXT NOT NULL,
    label           TEXT,                -- human-readable (A1, B3, …)
    row_id          INTEGER,
    polygon_json    TEXT NOT NULL,       -- list[[x,y]] in pixel coords
    polygon_norm_json TEXT,              -- same, in [0,1] coords
    confidence      REAL DEFAULT 0.10,   -- our certainty this stall is real
    observation_count INTEGER DEFAULT 0,
    status          TEXT DEFAULT 'unknown',  -- open | occupied | unknown
    last_change_ts  REAL,
    last_observed_ts REAL,
    created_ts      REAL NOT NULL,
    FOREIGN KEY (camera_id) REFERENCES cameras(camera_id)
);
CREATE INDEX IF NOT EXISTS idx_stalls_camera ON stalls(camera_id);

CREATE TABLE IF NOT EXISTS observations (
    obs_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    stall_id      TEXT NOT NULL,
    camera_id     TEXT NOT NULL,
    ts            REAL NOT NULL,
    frame_idx     INTEGER,
    occupied      INTEGER NOT NULL,     -- 0/1
    coverage      REAL,
    vehicle_label TEXT,
    confidence    REAL,
    FOREIGN KEY (stall_id) REFERENCES stalls(stall_id)
);
CREATE INDEX IF NOT EXISTS idx_obs_stall_ts ON observations(stall_id, ts);

CREATE TABLE IF NOT EXISTS feedback (
    fb_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    stall_id  TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    ts        REAL NOT NULL,
    kind      TEXT NOT NULL,             -- confirm | reject | edit_polygon | reassign_label
    payload_json TEXT,
    operator  TEXT
);

CREATE TABLE IF NOT EXISTS lots (
    lot_id     TEXT PRIMARY KEY,
    name       TEXT,
    address    TEXT,
    lat        REAL,
    lon        REAL,
    floors     INTEGER DEFAULT 1,
    rate_json  TEXT,
    hours_json TEXT,
    created_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id     TEXT PRIMARY KEY,
    driver_id      TEXT,
    lot_id         TEXT,
    target_stall_id TEXT,
    state          TEXT DEFAULT 'active', -- active | parked | abandoned | rerouted
    created_ts     REAL NOT NULL,
    last_update_ts REAL,
    metadata_json  TEXT
);

-- Suppressions: image regions where this camera should NEVER propose stalls.
-- Populated automatically when an operator rejects a stall — the region of
-- the rejected polygon becomes a no-go zone. Future detections that fall
-- inside a suppression are silently dropped. This is how IRIS actually
-- LEARNS from "you got that wrong" instead of repeating the mistake.
CREATE TABLE IF NOT EXISTS suppressions (
    suppression_id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id     TEXT NOT NULL,
    polygon_norm_json TEXT NOT NULL,        -- normalized [0,1] coords
    reason        TEXT,                      -- "operator_reject" | "auto_low_conf" | …
    created_ts    REAL NOT NULL,
    rejected_label TEXT,
    hits          INTEGER DEFAULT 0          -- how many times we've blocked a detection here
);
CREATE INDEX IF NOT EXISTS idx_suppressions_camera ON suppressions(camera_id);

-- Event stream. Every confirmed state change emits one row. Powers driver
-- app reroutes, operator alerts, and historical analytics.
CREATE TABLE IF NOT EXISTS events (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    event_type  TEXT NOT NULL,        -- stall_occupied | stall_vacated | camera_offline | session_started | ...
    camera_id   TEXT,
    stall_id    TEXT,
    session_id  TEXT,
    track_id    INTEGER,
    prev_state  TEXT,
    new_state   TEXT,
    payload_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts        ON events(ts DESC);
CREATE INDEX IF NOT EXISTS idx_events_camera_ts ON events(camera_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_events_stall_ts  ON events(stall_id, ts DESC);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iou_polygons(a_norm: list, b_norm: list) -> float:
    """Quick IoU using axis-aligned bounding box of each polygon.

    Not pixel-accurate, but good enough for matching candidates — and pure-Python
    so the Brain has no numpy/cv2 dependency.
    """
    def bbox(pts):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)
    ax1, ay1, ax2, ay2 = bbox(a_norm)
    bx1, by1, bx2, by2 = bbox(b_norm)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(1e-9, area_a + area_b - inter)


# ---------------------------------------------------------------------------
# Brain
# ---------------------------------------------------------------------------

@dataclass
class StallRecord:
    stall_id: str
    camera_id: str
    label: str
    row_id: int
    polygon_px: list           # [[x, y], …]
    polygon_norm: list         # [[x, y], …] in [0,1]
    confidence: float
    observation_count: int
    status: str                # open | occupied | unknown
    last_change_ts: Optional[float]
    last_observed_ts: Optional[float]
    created_ts: float

    def as_dict(self) -> dict:
        return {
            "stall_id": self.stall_id,
            "camera_id": self.camera_id,
            "label": self.label,
            "row_id": self.row_id,
            "polygon_px": self.polygon_px,
            "polygon_norm": self.polygon_norm,
            "confidence": round(self.confidence, 3),
            "observation_count": self.observation_count,
            "status": self.status,
            "last_change_ts": self.last_change_ts,
            "last_observed_ts": self.last_observed_ts,
            "created_ts": self.created_ts,
        }


class Brain:
    """SQLite-backed persistent state.

    Confidence math (the heart of "learning"):
      * NEW stall candidate            → confidence 0.10
      * Each consistent observation    → confidence += (1 - confidence) * 0.05
                                         (asymptotic toward 1.0; ~50 obs to hit 0.9)
      * Operator confirm               → confidence += (1 - confidence) * 0.40
      * Operator reject (delete)       → stall removed entirely
      * No observation for >30 minutes → confidence -= 0.02 (decay)
    """

    LEARN_RATE_OBSERVATION = 0.05
    LEARN_RATE_FEEDBACK    = 0.40
    DECAY_RATE             = 0.02
    DECAY_AFTER_SECONDS    = 30 * 60
    MATCH_IOU_THRESHOLD    = 0.25   # was 0.40 — too strict; caused brain bloat
    CONSOLIDATE_IOU        = 0.30   # used by consolidate() to merge near-duplicates

    def __init__(self, path: str | Path = "iris.db"):
        self.path = Path(path)
        new = not self.path.exists()
        # check_same_thread=False is safe — Python's GIL serialises us and
        # SQLite has its own locking. Lets FastAPI's worker threads share the
        # connection.
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if new:
            print(f"  [brain] created fresh state at {self.path}")
        else:
            n_cams = self.db.execute("SELECT COUNT(*) FROM cameras").fetchone()[0]
            n_stalls = self.db.execute("SELECT COUNT(*) FROM stalls").fetchone()[0]
            print(f"  [brain] loaded existing state — {n_cams} camera(s), {n_stalls} stall(s)")

    # ------------------------------------------------------------------ cameras
    def auto_set_boundary(self, camera_id: str,
                            inflate_frac: float = 0.05,
                            min_stalls: int = 4,
                            cluster_eps: float = 0.18) -> Optional[dict]:
        """Auto-discover the lot boundary from PROMOTED stall positions.

        Cluster on BBOX-HEIGHT (perspective proxy), not 2D distance.

        Why height: cars in different real-world rows project to different
        bbox heights in an image — front-row cars look bigger than back-row
        cars. Two physically separate lots almost always sit at different
        distances from the camera, so their cars have visibly different
        sizes. 2D distance clustering, by contrast, fails because the
        inter-lot gap can be smaller than the intra-row stall spacing.

        We split height-sorted stalls at any gap > 1.5× the local median,
        pick the largest cluster, and hull THAT cluster's polygons.
        """
        promoted = self.promoted_stalls(camera_id)
        if len(promoted) < min_stalls:
            return {"ok": False, "reason": f"only {len(promoted)} promoted stalls "
                     f"(need ≥ {min_stalls}) — let IRIS observe longer"}

        # 1. Compute bbox-height (perspective proxy) for each promoted stall
        records = []
        for i, s in enumerate(promoted):
            if not s.polygon_norm: continue
            ys = [pt[1] for pt in s.polygon_norm]
            height = max(ys) - min(ys)
            records.append({"idx": i, "height": height, "polygon": s.polygon_norm})
        if len(records) < min_stalls:
            return {"ok": False, "reason": "not enough usable polygons"}

        # Sort by height ascending. Split at any gap > 1.5× the previous height —
        # that's the natural break between back-row and front-row stalls.
        records.sort(key=lambda r: r["height"])
        clusters: list[list] = [[records[0]]]
        for r in records[1:]:
            prev_h = clusters[-1][-1]["height"]
            if r["height"] > prev_h * 1.5:
                clusters.append([r])
            else:
                clusters[-1].append(r)
        # Largest cluster = main lot
        main = max(clusters, key=len)
        cluster_count = len(clusters)
        main_size = len(main)

        # 2. Collect every polygon corner from stalls in the main cluster
        points: list[tuple[float, float]] = []
        for r in main:
            for pt in r["polygon"]:
                points.append((float(pt[0]), float(pt[1])))
        if len(points) < 3:
            return {"ok": False, "reason": "main cluster too small"}

        try:
            import cv2
            import numpy as np
        except ImportError:
            return {"ok": False, "reason": "cv2/numpy not available"}
        pts = np.array(points, dtype=np.float32)
        hull = cv2.convexHull(pts).reshape(-1, 2)
        centroid = hull.mean(axis=0)
        inflated = (centroid + (hull - centroid) * (1.0 + inflate_frac)).tolist()
        inflated = [[max(0.0, min(1.0, x)), max(0.0, min(1.0, y))]
                     for x, y in inflated]

        self.set_camera_boundary(camera_id, inflated)
        return {
            "ok": True,
            "vertices": len(inflated),
            "from_promoted_stalls": len(promoted),
            "spatial_clusters_found": cluster_count,
            "main_cluster_size": main_size,
            "polygon_norm": inflated,
        }

    def auto_boundary_from_vehicles(self, camera_id: str,
                                       vehicle_bboxes: list[tuple],
                                       image_shape: tuple[int, int],
                                       inflate_frac: float = 0.10
                                       ) -> Optional[dict]:
        """Derive boundary from ONE FRESH FRAME's vehicle detections.

        Bypasses the brain entirely — uses raw current-frame YOLO output, which
        is unpolluted by panning. Clusters by bbox-height (perspective rows),
        picks the largest row, and hulls those cars.

        Best run on a frame where the lot is busy (more cars = better hull).
        """
        if len(vehicle_bboxes) < 4:
            return {"ok": False, "reason": f"only {len(vehicle_bboxes)} vehicles "
                     f"in frame — need ≥ 4"}
        H, W = image_shape
        # Compute per-vehicle bbox-height and use it for row clustering
        records = []
        for bbox in vehicle_bboxes:
            x1, y1, x2, y2 = bbox
            records.append({"bbox": bbox, "height": float(y2 - y1)})
        records.sort(key=lambda r: r["height"])
        clusters: list[list] = [[records[0]]]
        for r in records[1:]:
            prev_h = clusters[-1][-1]["height"]
            if r["height"] > prev_h * 1.5:
                clusters.append([r])
            else:
                clusters[-1].append(r)
        main = max(clusters, key=len)

        # Convex hull of the main row's bboxes
        try:
            import cv2
            import numpy as np
        except ImportError:
            return {"ok": False, "reason": "cv2/numpy unavailable"}
        corners = []
        for r in main:
            x1, y1, x2, y2 = r["bbox"]
            corners.extend([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        pts = np.array(corners, dtype=np.float32)
        hull = cv2.convexHull(pts).reshape(-1, 2)
        centroid = hull.mean(axis=0)
        inflated = (centroid + (hull - centroid) * (1.0 + inflate_frac)).tolist()
        norm = [[max(0.0, min(1.0, x / W)),
                  max(0.0, min(1.0, y / H))] for x, y in inflated]
        self.set_camera_boundary(camera_id, norm)
        return {
            "ok": True,
            "vertices": len(norm),
            "from_vehicles": len(vehicle_bboxes),
            "main_row_size": len(main),
            "rows_found": len(clusters),
            "polygon_norm": norm,
        }

    def set_camera_boundary(self, camera_id: str,
                              polygon_norm: list[list[float]]) -> None:
        """Define the parking-area polygon for a camera (normalized [0,1] coords).

        Once set, every detection — vehicle or empty-spot — is filtered against
        this boundary. Anything outside is ignored. Single most impactful
        per-deployment configuration step.
        """
        row = self.db.execute(
            "SELECT metadata_json FROM cameras WHERE camera_id = ?",
            (camera_id,)).fetchone()
        meta = json.loads(row["metadata_json"] or "{}") if row else {}
        meta["lot_boundary_norm"] = polygon_norm
        self.db.execute(
            "UPDATE cameras SET metadata_json = ? WHERE camera_id = ?",
            (json.dumps(meta), camera_id))
        self.db.commit()

    def get_camera_boundary(self, camera_id: str
                              ) -> Optional[list[list[float]]]:
        row = self.db.execute(
            "SELECT metadata_json FROM cameras WHERE camera_id = ?",
            (camera_id,)).fetchone()
        if not row or not row["metadata_json"]:
            return None
        meta = json.loads(row["metadata_json"])
        return meta.get("lot_boundary_norm")

    def upsert_camera(self, camera_id: str, name: Optional[str] = None,
                       lot_id: Optional[str] = None, metadata: Optional[dict] = None
                       ) -> None:
        now = time.time()
        cur = self.db.execute("SELECT * FROM cameras WHERE camera_id = ?", (camera_id,))
        existing = cur.fetchone()
        if existing:
            # Merge in any newly-provided fields (don't blow away existing data).
            new_lot = lot_id if lot_id is not None else existing["lot_id"]
            new_name = name if name is not None else existing["name"]
            old_meta = json.loads(existing["metadata_json"] or "{}")
            if metadata:
                old_meta.update(metadata)
            new_meta = json.dumps(old_meta) if old_meta else None
            self.db.execute(
                "UPDATE cameras SET last_seen_ts=?, frame_count=frame_count+1, "
                "lot_id=?, name=?, metadata_json=? WHERE camera_id=?",
                (now, new_lot, new_name, new_meta, camera_id))
        else:
            self.db.execute(
                "INSERT INTO cameras (camera_id, name, lot_id, last_seen_ts, frame_count, metadata_json) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (camera_id, name, lot_id, now,
                 json.dumps(metadata) if metadata else None))
            print(f"  [brain] registered new camera {camera_id!r}")
        self.db.commit()

    # ------------------------------------------------------------------- stalls
    PROMOTION_MIN_OBSERVATIONS = 3
    PROMOTION_MIN_CONFIDENCE   = 0.20

    def known_stalls(self, camera_id: str) -> list[StallRecord]:
        rows = self.db.execute(
            "SELECT * FROM stalls WHERE camera_id = ? ORDER BY row_id, label",
            (camera_id,)).fetchall()
        return [self._row_to_stall(r) for r in rows]

    def promoted_stalls(self, camera_id: str,
                          min_observations: Optional[int] = None,
                          min_confidence: Optional[float] = None
                          ) -> list[StallRecord]:
        """Return only stalls that have crossed the promotion gate.

        A stall is "promoted" (i.e., a trusted member of the layout) once
        it's been observed in ≥ N consecutive detection frames AND its
        confidence has grown past the minimum threshold. Anything below is
        "probationary" — visible to debugging tools, but the production
        layout doesn't use it.

        Without this gate, every momentary YOLO false-positive leaves a
        permanent ghost in the brain.
        """
        n_obs = min_observations if min_observations is not None else self.PROMOTION_MIN_OBSERVATIONS
        m_cnf = min_confidence  if min_confidence  is not None else self.PROMOTION_MIN_CONFIDENCE
        rows = self.db.execute(
            "SELECT * FROM stalls WHERE camera_id = ? "
            "AND observation_count >= ? AND confidence >= ? "
            "ORDER BY row_id, label",
            (camera_id, n_obs, m_cnf)).fetchall()
        return [self._row_to_stall(r) for r in rows]

    def purge_probationary(self, camera_id: str,
                            min_age_seconds: float = 60.0
                            ) -> int:
        """Drop probationary stalls that have been around for a while and
        never made it past the promotion gate. Returns count of stalls removed.

        Operationally: a stall that was seen once 5 minutes ago and never
        again is a false-positive flash. Delete it so it doesn't pollute
        the layout going forward.
        """
        cutoff = time.time() - min_age_seconds
        cur = self.db.execute(
            "DELETE FROM stalls WHERE camera_id = ? "
            "AND created_ts < ? "
            "AND (observation_count < ? OR confidence < ?)",
            (camera_id, cutoff,
             self.PROMOTION_MIN_OBSERVATIONS, self.PROMOTION_MIN_CONFIDENCE))
        self.db.commit()
        return cur.rowcount

    def _row_to_stall(self, r) -> StallRecord:
        return StallRecord(
            stall_id=r["stall_id"],
            camera_id=r["camera_id"],
            label=r["label"],
            row_id=r["row_id"] or 0,
            polygon_px=json.loads(r["polygon_json"]),
            polygon_norm=json.loads(r["polygon_norm_json"] or "null") or [],
            confidence=r["confidence"],
            observation_count=r["observation_count"],
            status=r["status"],
            last_change_ts=r["last_change_ts"],
            last_observed_ts=r["last_observed_ts"],
            created_ts=r["created_ts"],
        )

    def is_suppressed(self, camera_id: str, polygon_norm: list,
                       iou_threshold: float = 0.30) -> bool:
        """Has the operator previously rejected stalls in this region?"""
        rows = self.db.execute(
            "SELECT suppression_id, polygon_norm_json FROM suppressions "
            "WHERE camera_id = ?", (camera_id,)).fetchall()
        for r in rows:
            supp_poly = json.loads(r["polygon_norm_json"])
            if _iou_polygons(supp_poly, polygon_norm) >= iou_threshold:
                # Bump the suppression's hit counter — useful for audit
                self.db.execute(
                    "UPDATE suppressions SET hits = hits + 1 WHERE suppression_id = ?",
                    (r["suppression_id"],))
                return True
        return False

    def _match_or_create_stall(self, camera_id: str, polygon_px: list,
                                 polygon_norm: list, label_hint: str,
                                 row_id: int) -> Optional[StallRecord]:
        """Find an existing stall whose polygon overlaps this one strongly.

        Returns None when the region has been rejected by the operator —
        callers should silently drop suppressed candidates.
        """
        if self.is_suppressed(camera_id, polygon_norm):
            return None
        existing = self.known_stalls(camera_id)
        for s in existing:
            if _iou_polygons(s.polygon_norm or [], polygon_norm) >= self.MATCH_IOU_THRESHOLD:
                return s

        stall_id = f"{camera_id}:{uuid.uuid4().hex[:8]}"
        now = time.time()
        self.db.execute(
            "INSERT INTO stalls (stall_id, camera_id, label, row_id, polygon_json, polygon_norm_json,"
            " confidence, observation_count, status, created_ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'unknown', ?)",
            (stall_id, camera_id, label_hint, row_id,
             json.dumps(polygon_px), json.dumps(polygon_norm), 0.10, now))
        self.db.commit()
        return StallRecord(
            stall_id=stall_id, camera_id=camera_id, label=label_hint, row_id=row_id,
            polygon_px=polygon_px, polygon_norm=polygon_norm,
            confidence=0.10, observation_count=0,
            status="unknown", last_change_ts=None,
            last_observed_ts=None, created_ts=now,
        )

    # ------------------------------------------------------- ingest a detection
    def ingest_detections(self, camera_id: str, frame_idx: int,
                           detections: Iterable[dict], image_shape: tuple[int, int]
                           ) -> dict:
        """Merge a frame's detections into the brain.

        ``detections`` items: {label, polygon_px [[x,y],...], occupied (bool),
                                 coverage (float), vehicle_label (str|None)}

        Returns a summary dict for the renderer/API.
        """
        H, W = image_shape
        now = time.time()
        matched: list[dict] = []

        for d in detections:
            polygon_norm = [[round(x / W, 6), round(y / H, 6)] for x, y in d["polygon_px"]]
            stall = self._match_or_create_stall(
                camera_id=camera_id,
                polygon_px=d["polygon_px"],
                polygon_norm=polygon_norm,
                label_hint=d.get("label", ""),
                row_id=d.get("row_id", 0),
            )
            if stall is None:
                # Suppressed region — operator already told us this isn't a stall.
                matched.append({"label": d.get("label", ""), "suppressed": True})
                continue

            # Confidence nudge — asymptotic toward 1.0
            new_conf = stall.confidence + (1 - stall.confidence) * self.LEARN_RATE_OBSERVATION
            new_status = "occupied" if d["occupied"] else "open"
            status_changed = (stall.status != new_status) and (stall.observation_count >= 2)

            self.db.execute(
                "UPDATE stalls SET confidence=?, observation_count=observation_count+1, "
                "status=?, last_change_ts=?, last_observed_ts=? WHERE stall_id=?",
                (new_conf, new_status,
                 now if status_changed else stall.last_change_ts,
                 now, stall.stall_id))

            self.db.execute(
                "INSERT INTO observations "
                "(stall_id, camera_id, ts, frame_idx, occupied, coverage, vehicle_label, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (stall.stall_id, camera_id, now, frame_idx,
                 1 if d["occupied"] else 0,
                 float(d.get("coverage", 0.0)),
                 d.get("vehicle_label"),
                 new_conf))

            matched.append({
                "stall_id": stall.stall_id,
                "label": stall.label,
                "is_new": stall.observation_count == 0,
                "confidence_before": round(stall.confidence, 3),
                "confidence_after": round(new_conf, 3),
                "status": new_status,
                "status_changed": status_changed,
            })

        # Decay stalls we didn't see this frame (after grace period)
        self._decay_unseen(camera_id, now)
        self.db.commit()
        return {
            "camera_id": camera_id,
            "frame_idx": frame_idx,
            "matched": matched,
            "new_stalls":   sum(1 for m in matched if m.get("is_new")),
            "status_flips": sum(1 for m in matched if m.get("status_changed")),
            "suppressed":   sum(1 for m in matched if m.get("suppressed")),
        }

    def _decay_unseen(self, camera_id: str, now: float) -> None:
        cutoff = now - self.DECAY_AFTER_SECONDS
        rows = self.db.execute(
            "SELECT stall_id, confidence FROM stalls "
            "WHERE camera_id = ? AND (last_observed_ts IS NULL OR last_observed_ts < ?)",
            (camera_id, cutoff)).fetchall()
        for r in rows:
            new_conf = max(0.0, r["confidence"] - self.DECAY_RATE)
            self.db.execute("UPDATE stalls SET confidence=? WHERE stall_id=?",
                             (new_conf, r["stall_id"]))
            if new_conf < 0.05:
                self.db.execute("DELETE FROM stalls WHERE stall_id=?", (r["stall_id"],))

    # ------------------------------------------------------ operator feedback
    def submit_feedback(self, stall_id: str, kind: str,
                         payload: Optional[dict] = None,
                         operator: str = "") -> None:
        """High-signal corrections that boost or remove a stall."""
        now = time.time()
        cam = self.db.execute("SELECT camera_id FROM stalls WHERE stall_id = ?",
                                (stall_id,)).fetchone()
        if not cam: return
        camera_id = cam["camera_id"]
        self.db.execute(
            "INSERT INTO feedback (stall_id, camera_id, ts, kind, payload_json, operator) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (stall_id, camera_id, now, kind,
             json.dumps(payload) if payload else None, operator))

        if kind == "confirm":
            self.db.execute(
                "UPDATE stalls SET confidence = confidence + (1 - confidence) * ? "
                "WHERE stall_id=?", (self.LEARN_RATE_FEEDBACK, stall_id))
        elif kind == "reject":
            # Before deleting, record the polygon as a SUPPRESSION zone so
            # we don't recreate this same stall on the next observation.
            stall_row = self.db.execute(
                "SELECT * FROM stalls WHERE stall_id=?", (stall_id,)).fetchone()
            if stall_row:
                self.db.execute(
                    "INSERT INTO suppressions "
                    "(camera_id, polygon_norm_json, reason, created_ts, rejected_label) "
                    "VALUES (?, ?, 'operator_reject', ?, ?)",
                    (camera_id, stall_row["polygon_norm_json"], now, stall_row["label"]))
            self.db.execute("DELETE FROM stalls WHERE stall_id=?", (stall_id,))
        elif kind == "edit_polygon" and payload and "polygon_norm" in payload:
            self.db.execute(
                "UPDATE stalls SET polygon_norm_json=?, confidence=MAX(confidence, 0.90) "
                "WHERE stall_id=?",
                (json.dumps(payload["polygon_norm"]), stall_id))
        elif kind == "reassign_label" and payload and "label" in payload:
            self.db.execute("UPDATE stalls SET label=? WHERE stall_id=?",
                             (payload["label"], stall_id))
        self.db.commit()

    # ----------------------------------------------------------- introspection
    def stats(self, camera_id: Optional[str] = None) -> dict:
        if camera_id:
            row = self.db.execute(
                "SELECT COUNT(*) AS n_stalls, "
                "SUM(CASE WHEN status='occupied' THEN 1 ELSE 0 END) AS n_taken, "
                "SUM(CASE WHEN status='open' THEN 1 ELSE 0 END) AS n_open, "
                "SUM(CASE WHEN confidence >= 0.80 THEN 1 ELSE 0 END) AS n_high_conf, "
                "AVG(confidence) AS avg_conf, MAX(observation_count) AS top_obs "
                "FROM stalls WHERE camera_id = ?", (camera_id,)).fetchone()
            return {
                "camera_id": camera_id,
                "stalls_total": row["n_stalls"] or 0,
                "taken": row["n_taken"] or 0,
                "open": row["n_open"] or 0,
                "high_confidence": row["n_high_conf"] or 0,
                "avg_confidence": round(row["avg_conf"] or 0, 3),
                "top_observation_count": row["top_obs"] or 0,
            }
        row = self.db.execute(
            "SELECT COUNT(*) AS n_cams FROM cameras").fetchone()
        s_row = self.db.execute(
            "SELECT COUNT(*) AS n_stalls FROM stalls").fetchone()
        o_row = self.db.execute(
            "SELECT COUNT(*) AS n_obs FROM observations").fetchone()
        f_row = self.db.execute(
            "SELECT COUNT(*) AS n_fb FROM feedback").fetchone()
        return {
            "cameras": row["n_cams"],
            "stalls": s_row["n_stalls"],
            "observations": o_row["n_obs"],
            "feedback": f_row["n_fb"],
            "db_path": str(self.path),
        }

    # ------------------------------------------------------------- events
    def record_event(self, *, event_type: str, camera_id: Optional[str] = None,
                      stall_id: Optional[str] = None,
                      session_id: Optional[str] = None,
                      track_id: Optional[int] = None,
                      prev_state: Optional[str] = None,
                      new_state: Optional[str] = None,
                      payload: Optional[dict] = None,
                      ts: Optional[float] = None) -> int:
        ts = ts or time.time()
        cur = self.db.execute(
            "INSERT INTO events "
            "(ts, event_type, camera_id, stall_id, session_id, track_id, "
            " prev_state, new_state, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ts, event_type, camera_id, stall_id, session_id, track_id,
             prev_state, new_state,
             json.dumps(payload) if payload else None))
        self.db.commit()
        return cur.lastrowid

    def recent_events(self, *, camera_id: Optional[str] = None,
                       lot_id: Optional[str] = None,
                       event_type: Optional[str] = None,
                       since_ts: Optional[float] = None,
                       limit: int = 50) -> list[dict]:
        where: list[str] = []
        params: list = []
        if camera_id:
            where.append("camera_id = ?"); params.append(camera_id)
        if lot_id:
            # Resolve cameras in this lot first.
            cam_rows = self.db.execute(
                "SELECT camera_id FROM cameras WHERE lot_id = ?", (lot_id,)).fetchall()
            cam_ids = [c["camera_id"] for c in cam_rows]
            if not cam_ids: return []
            where.append(f"camera_id IN ({','.join('?' * len(cam_ids))})")
            params.extend(cam_ids)
        if event_type:
            where.append("event_type = ?"); params.append(event_type)
        if since_ts is not None:
            where.append("ts >= ?"); params.append(since_ts)
        where_sql = " WHERE " + " AND ".join(where) if where else ""
        rows = self.db.execute(
            f"SELECT * FROM events{where_sql} ORDER BY ts DESC LIMIT ?",
            (*params, limit)).fetchall()
        return [self._row_to_event(r) for r in rows]

    def _row_to_event(self, r) -> dict:
        return {
            "event_id": r["event_id"], "ts": r["ts"],
            "event_type": r["event_type"], "camera_id": r["camera_id"],
            "stall_id": r["stall_id"], "session_id": r["session_id"],
            "track_id": r["track_id"], "prev_state": r["prev_state"],
            "new_state": r["new_state"],
            "payload": json.loads(r["payload_json"]) if r["payload_json"] else None,
        }

    # ------------------------------------------------------- analytics
    def analytics_lot(self, lot_id: str, days_back: int = 7) -> dict:
        """Summary stats for a lot: turnover, occupancy curve, top events."""
        since = time.time() - days_back * 86400
        cam_rows = self.db.execute(
            "SELECT camera_id FROM cameras WHERE lot_id = ?", (lot_id,)).fetchall()
        cam_ids = [c["camera_id"] for c in cam_rows]
        if not cam_ids:
            return {"lot_id": lot_id, "error": "no cameras in lot"}
        ph = ",".join("?" * len(cam_ids))

        # Turnover: how often did each stall flip?
        turnover_rows = self.db.execute(
            f"SELECT stall_id, COUNT(*) AS flips FROM events "
            f"WHERE camera_id IN ({ph}) AND event_type IN ('stall_occupied','stall_vacated') "
            f"AND ts >= ? GROUP BY stall_id ORDER BY flips DESC LIMIT 10",
            (*cam_ids, since)).fetchall()

        # Occupancy curve: events per hour-of-day, last 7 days
        curve_rows = self.db.execute(
            f"SELECT CAST(strftime('%H', ts, 'unixepoch') AS INTEGER) AS hr, "
            f"SUM(CASE WHEN event_type='stall_occupied' THEN 1 ELSE 0 END) AS occ, "
            f"SUM(CASE WHEN event_type='stall_vacated'  THEN 1 ELSE 0 END) AS vac "
            f"FROM events WHERE camera_id IN ({ph}) AND ts >= ? "
            f"GROUP BY hr ORDER BY hr",
            (*cam_ids, since)).fetchall()

        # Current state snapshot
        state_rows = self.db.execute(
            f"SELECT status, COUNT(*) AS n FROM stalls WHERE camera_id IN ({ph}) "
            f"GROUP BY status", (*cam_ids,)).fetchall()
        state_counts = {r["status"]: r["n"] for r in state_rows}

        return {
            "lot_id": lot_id,
            "window_days": days_back,
            "snapshot": {
                "open": state_counts.get("open", 0),
                "occupied": state_counts.get("occupied", 0),
                "unknown": state_counts.get("unknown", 0),
            },
            "turnover_top_10": [
                {"stall_id": r["stall_id"], "flips": r["flips"]}
                for r in turnover_rows
            ],
            "occupancy_by_hour": [
                {"hour": r["hr"], "occupied_events": r["occ"], "vacated_events": r["vac"]}
                for r in curve_rows
            ],
        }

    def forecast_lot(self, lot_id: str, hour_of_day: Optional[int] = None,
                      days_back: int = 14) -> dict:
        """Predict expected occupancy fraction for a lot at a given hour.

        Crude but honest: aggregate historical observations bucketed by
        hour-of-day, return the empirical occupancy rate. With more data this
        becomes a Bayesian time-series; for the demo, the curve speaks for
        itself.
        """
        since = time.time() - days_back * 86400
        cam_rows = self.db.execute(
            "SELECT camera_id FROM cameras WHERE lot_id = ?", (lot_id,)).fetchall()
        cam_ids = [c["camera_id"] for c in cam_rows]
        if not cam_ids:
            return {"lot_id": lot_id, "error": "no cameras in lot"}
        ph = ",".join("?" * len(cam_ids))

        rows = self.db.execute(
            f"SELECT CAST(strftime('%H', ts, 'unixepoch') AS INTEGER) AS hr, "
            f"AVG(CAST(occupied AS REAL)) AS rate, COUNT(*) AS n "
            f"FROM observations WHERE camera_id IN ({ph}) AND ts >= ? "
            f"GROUP BY hr", (*cam_ids, since)).fetchall()
        curve = {r["hr"]: {"rate": r["rate"], "samples": r["n"]} for r in rows}

        if hour_of_day is None:
            from datetime import datetime
            hour_of_day = datetime.now().hour
        prediction = curve.get(hour_of_day, {"rate": None, "samples": 0})
        return {
            "lot_id": lot_id,
            "hour_of_day": hour_of_day,
            "predicted_occupancy_rate": (round(prediction["rate"], 3)
                                            if prediction["rate"] is not None else None),
            "samples_for_this_hour": prediction["samples"],
            "full_curve": [
                {"hour": h, "rate": round(d["rate"], 3) if d["rate"] is not None else None,
                 "samples": d["samples"]}
                for h, d in sorted(curve.items())
            ],
        }

    # ------------------------------------------------------- anomalies
    def anomalies(self, lot_id: Optional[str] = None,
                   stuck_threshold_hours: int = 24,
                   offline_threshold_minutes: int = 10) -> list[dict]:
        """Detect operational anomalies the operator should know about."""
        now = time.time()
        alerts: list[dict] = []

        # Cameras that haven't been seen recently
        cam_q = ("SELECT * FROM cameras WHERE last_seen_ts IS NOT NULL "
                  "AND last_seen_ts < ?")
        cam_params: list = [now - offline_threshold_minutes * 60]
        if lot_id is not None:
            cam_q += " AND lot_id = ?"; cam_params.append(lot_id)
        for r in self.db.execute(cam_q, cam_params).fetchall():
            mins = int((now - r["last_seen_ts"]) / 60)
            alerts.append({
                "kind": "camera_offline", "severity": "warning",
                "camera_id": r["camera_id"],
                "message": f"camera {r['camera_id']!r} hasn't reported in {mins} minutes",
                "ts": r["last_seen_ts"],
            })

        # Stalls stuck occupied for an unusually long time (abandoned car?)
        stuck_q = (
            "SELECT s.* FROM stalls s "
            "WHERE s.status = 'occupied' "
            "AND s.last_change_ts IS NOT NULL "
            "AND (? - s.last_change_ts) > ? "
        )
        stuck_params = [now, stuck_threshold_hours * 3600]
        if lot_id is not None:
            stuck_q += "AND s.camera_id IN (SELECT camera_id FROM cameras WHERE lot_id = ?)"
            stuck_params.append(lot_id)
        for r in self.db.execute(stuck_q, stuck_params).fetchall():
            hrs = int((now - r["last_change_ts"]) / 3600)
            alerts.append({
                "kind": "stall_stuck_occupied", "severity": "info",
                "stall_id": r["stall_id"], "camera_id": r["camera_id"],
                "message": f"stall {r['label']!r} has been occupied for {hrs}h — possible abandoned vehicle",
                "ts": r["last_change_ts"],
            })

        # Low-confidence stalls — candidates we never confirmed
        unconfirmed_q = ("SELECT * FROM stalls WHERE confidence < 0.30 "
                          "AND observation_count >= 3 ")
        u_params: list = []
        if lot_id is not None:
            unconfirmed_q += "AND camera_id IN (SELECT camera_id FROM cameras WHERE lot_id = ?)"
            u_params.append(lot_id)
        unconfirmed_q += " ORDER BY observation_count DESC LIMIT 20"
        for r in self.db.execute(unconfirmed_q, u_params).fetchall():
            alerts.append({
                "kind": "low_confidence_stall", "severity": "info",
                "stall_id": r["stall_id"], "camera_id": r["camera_id"],
                "message": (f"stall {r['label']!r} has been observed "
                            f"{r['observation_count']}× but confidence is only "
                            f"{r['confidence']:.2f} — review polygon"),
                "confidence": r["confidence"],
            })

        return sorted(alerts, key=lambda a: a.get("ts") or 0, reverse=True)

    # ----------------------------------------------------- review queue
    def review_queue(self, lot_id: Optional[str] = None,
                      limit: int = 20) -> list[dict]:
        """Stalls that would benefit most from operator review, sorted by impact.

        Priority = inverse confidence × observation_count. So stalls that the
        system has SEEN a lot but isn't sure about top the queue — a single
        operator confirm there has the most leverage.
        """
        q = ("SELECT s.*, "
              "(1 - s.confidence) * MIN(s.observation_count, 20) AS priority "
              "FROM stalls s ")
        params: list = []
        if lot_id is not None:
            q += "WHERE s.camera_id IN (SELECT camera_id FROM cameras WHERE lot_id = ?) "
            params.append(lot_id)
        q += "ORDER BY priority DESC LIMIT ?"
        params.append(limit)
        rows = self.db.execute(q, params).fetchall()
        out: list[dict] = []
        for r in rows:
            recent = self.db.execute(
                "SELECT COUNT(*) AS n FROM observations WHERE stall_id = ? "
                "AND ts > ?", (r["stall_id"], time.time() - 3600)).fetchone()
            out.append({
                "stall_id": r["stall_id"], "label": r["label"],
                "camera_id": r["camera_id"], "confidence": round(r["confidence"], 3),
                "observation_count": r["observation_count"],
                "status": r["status"],
                "priority_score": round(r["priority"], 2),
                "recent_observations_1h": recent["n"],
            })
        return out

    # --------------------------------------------- consolidation (dedupe)
    def consolidate(self, camera_id: str, iou_threshold: Optional[float] = None
                     ) -> dict:
        """Merge near-duplicate stalls for a camera.

        After many observations with slight bbox jitter, the brain may end up
        with N records for the same physical stall. We greedily walk stalls
        sorted by confidence DESC and merge any later stall with IoU ≥
        threshold into the earlier (higher-confidence) one — observation
        counts are summed, confidences are max-merged.

        Returns counts of what changed.
        """
        thr = iou_threshold or self.CONSOLIDATE_IOU
        rows = self.db.execute(
            "SELECT * FROM stalls WHERE camera_id = ? "
            "ORDER BY confidence DESC, observation_count DESC",
            (camera_id,)).fetchall()
        stalls = [self._row_to_stall(r) for r in rows]
        if len(stalls) < 2:
            return {"before": len(stalls), "after": len(stalls), "merged": 0}

        kept: list[StallRecord] = []
        merged_ids: list[tuple[str, str]] = []   # (loser, winner)
        for s in stalls:
            absorbed = False
            for k in kept:
                if _iou_polygons(k.polygon_norm or [], s.polygon_norm or []) >= thr:
                    merged_ids.append((s.stall_id, k.stall_id))
                    # Merge stats into the kept stall
                    self.db.execute(
                        "UPDATE stalls SET "
                        "observation_count = observation_count + ?, "
                        "confidence = MAX(confidence, ?) "
                        "WHERE stall_id = ?",
                        (s.observation_count, s.confidence, k.stall_id))
                    # Re-parent observations and events to the winner
                    self.db.execute(
                        "UPDATE observations SET stall_id = ? WHERE stall_id = ?",
                        (k.stall_id, s.stall_id))
                    self.db.execute(
                        "UPDATE events SET stall_id = ? WHERE stall_id = ?",
                        (k.stall_id, s.stall_id))
                    self.db.execute("DELETE FROM stalls WHERE stall_id = ?",
                                     (s.stall_id,))
                    absorbed = True
                    break
            if not absorbed:
                kept.append(s)
        self.db.commit()
        return {"before": len(stalls), "after": len(kept), "merged": len(merged_ids)}

    def close(self) -> None:
        self.db.close()
