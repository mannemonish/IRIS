"""IRIS State Machine — stall occupancy that doesn't flicker.

Per-frame Mask R-CNN / YOLO predictions are noisy: a car is "open" for one
frame because a shadow ate the mask, or "occupied" because a passing person
clipped the polygon. Single-frame decisions are unusable for billing or
routing.

This module debounces. A stall's reported state only flips when the same
observation has been made ``min_consecutive`` frames in a row.

Hysteresis (built in): once a stall is "occupied", it requires consistent
"open" observations to flip back — and vice versa. This handles brief
re-detection failures gracefully.

Side benefit: every confirmed flip produces a structured event we can emit
to the brain's event log, which is what drives reroutes and analytics.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class StallState:
    stall_id: str
    confirmed_state: str = "unknown"    # open | occupied | unknown
    candidate_state: Optional[str] = None
    consecutive_count: int = 0
    last_observation_ts: Optional[float] = None
    last_change_ts: Optional[float] = None
    last_track_id: Optional[int] = None
    recent_history: deque = field(default_factory=lambda: deque(maxlen=10))

    def as_dict(self) -> dict:
        return {
            "stall_id": self.stall_id,
            "confirmed_state": self.confirmed_state,
            "candidate_state": self.candidate_state,
            "consecutive_count": self.consecutive_count,
            "last_observation_ts": self.last_observation_ts,
            "last_change_ts": self.last_change_ts,
            "last_track_id": self.last_track_id,
            "recent_history": list(self.recent_history),
        }


@dataclass
class StallEvent:
    stall_id: str
    event_type: str                # stall_occupied | stall_vacated | stall_observed
    ts: float
    prev_state: str
    new_state: str
    track_id: Optional[int]
    coverage: float
    confidence: float
    frame_idx: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class OccupancyStateMachine:
    """One instance per camera. Tracks all that camera's stalls."""

    def __init__(self, min_consecutive: int = 3,
                  coverage_threshold: float = 0.20) -> None:
        self.min_consecutive = min_consecutive
        self.coverage_threshold = coverage_threshold
        self._states: dict[str, StallState] = {}

    def get_state(self, stall_id: str) -> StallState:
        if stall_id not in self._states:
            self._states[stall_id] = StallState(stall_id=stall_id)
        return self._states[stall_id]

    def observe(self, *, stall_id: str, coverage: float,
                 frame_idx: int = 0, track_id: Optional[int] = None,
                 confidence: float = 0.0) -> Optional[StallEvent]:
        """Feed one observation. Returns an event if the confirmed state flipped."""
        now = time.time()
        observed_state = "occupied" if coverage >= self.coverage_threshold else "open"
        st = self.get_state(stall_id)
        st.last_observation_ts = now
        st.last_track_id = track_id
        st.recent_history.append(observed_state)

        if observed_state == st.confirmed_state:
            st.candidate_state = None
            st.consecutive_count = 0
            return None

        if st.candidate_state != observed_state:
            st.candidate_state = observed_state
            st.consecutive_count = 1
            return None

        st.consecutive_count += 1
        if st.consecutive_count < self.min_consecutive:
            return None

        # Flip the confirmed state.
        prev = st.confirmed_state
        st.confirmed_state = observed_state
        st.candidate_state = None
        st.consecutive_count = 0
        st.last_change_ts = now

        if observed_state == "occupied":
            event_type = "stall_occupied"
        elif observed_state == "open":
            event_type = "stall_vacated"
        else:
            event_type = "stall_observed"

        return StallEvent(
            stall_id=stall_id,
            event_type=event_type,
            ts=now,
            prev_state=prev,
            new_state=observed_state,
            track_id=track_id,
            coverage=float(coverage),
            confidence=float(confidence),
            frame_idx=frame_idx,
        )

    def snapshot(self) -> list[dict]:
        return [s.as_dict() for s in self._states.values()]
