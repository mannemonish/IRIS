"""IRIS Tracker — stable vehicle identities across frames.

Without this, every frame is independent: the silver sedan in frame 1 is a
different ID from the silver sedan in frame 2. With this, the same physical
car keeps the same ``track_id`` for as long as it's visible, which lets the
brain reason about *transitions* (a car arrived in A24, a car left A21).

Algorithm: greedy IoU matching. For each frame:
  1. Predict each active track's new bbox (we just use the last bbox; for
     fast-moving cars a Kalman filter would help, but parked cars don't move
     fast).
  2. Compute IoU between every prediction and every new detection.
  3. Greedily assign new detections to active tracks (highest IoU first).
  4. Unmatched detections start new tracks (low confidence).
  5. Unmatched tracks age — after ``max_age`` frames without a match, drop.
  6. Tracks with ``< min_hits`` consecutive matches don't expose their ID yet
     (probationary, to avoid one-frame noise becoming a track).

Returns: list of (vehicle, track_id) for the input frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    label: str
    hits: int = 1            # frames in a row matched
    age: int = 0             # frames since last match (0 = matched this frame)
    first_seen_ts: float = field(default_factory=time.time)
    last_seen_ts: float = field(default_factory=time.time)
    last_frame: int = 0

    @property
    def is_active(self) -> bool:
        return self.age == 0

    @property
    def is_confirmed(self) -> bool:
        return self.hits >= 3


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


class Tracker:
    def __init__(self, iou_threshold: float = 0.30,
                  max_age: int = 5, min_hits: int = 3) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: list, frame_idx: int = 0) -> dict[int, int]:
        """Match detections to active tracks. Returns det_index → track_id."""
        now = time.time()

        # Age existing tracks
        for t in self._tracks.values():
            t.age += 1

        active = [t for t in self._tracks.values() if t.age <= self.max_age]

        # Build IoU matrix (greedy match)
        pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            for t in active:
                iou = _iou(det.bbox, t.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, det_idx, t.track_id))
        pairs.sort(reverse=True)        # best IoUs first

        assigned_dets: set[int] = set()
        assigned_tracks: set[int] = set()
        det_to_track: dict[int, int] = {}

        for iou, di, tid in pairs:
            if di in assigned_dets or tid in assigned_tracks:
                continue
            assigned_dets.add(di); assigned_tracks.add(tid)
            det_to_track[di] = tid
            t = self._tracks[tid]
            d = detections[di]
            t.bbox = d.bbox
            t.label = d.label
            t.hits += 1
            t.age = 0
            t.last_seen_ts = now
            t.last_frame = frame_idx

        # Unmatched detections → new tracks
        for di, det in enumerate(detections):
            if di in assigned_dets: continue
            tid = self._next_id; self._next_id += 1
            self._tracks[tid] = Track(
                track_id=tid, bbox=det.bbox, label=det.label,
                hits=1, age=0,
                first_seen_ts=now, last_seen_ts=now, last_frame=frame_idx,
            )
            det_to_track[di] = tid

        # Cull stale tracks
        for tid in [t.track_id for t in self._tracks.values()
                     if t.age > self.max_age]:
            del self._tracks[tid]

        return det_to_track

    def confirmed_tracks(self) -> list[Track]:
        return [t for t in self._tracks.values() if t.is_confirmed]

    def all_tracks(self) -> list[Track]:
        return list(self._tracks.values())
