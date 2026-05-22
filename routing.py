"""IRIS Routing — synthesize a drivable graph from brain stalls + run A*.

What we have in the brain (per camera):
    a flat list of stall polygons in image-pixel coords

What we need for routing:
    a graph where you can A* from an entrance to a stall

The bridge — synthesize the graph from the stalls themselves:

    1. CLUSTER stalls into rows by Y-position of polygon center.
    2. For each row, lay an "aisle spine" — a chain of nodes along the row,
       one in front of every stall (offset down toward the bottom of the
       image, since cars drive into a stall from the aisle in front).
    3. CONNECT consecutive aisle nodes with edges (the drivable aisle).
    4. CONNECT every stall's centroid to its aisle node (the "park" step).
    5. CONNECT consecutive rows' aisles to each other via a vertical link
       at the leftmost/rightmost columns (drivers can cross between rows).
    6. DESIGNATE the leftmost aisle node of the front row as the entrance
       (this matches how the camera typically points at a lot).

We're working in pixel coords for now. For real lots with calibrated
cameras, swap pixels for lat/lon and the math is identical.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Tiny geometry
# ---------------------------------------------------------------------------

def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _bearing(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Compass bearing in degrees from a to b, 0 = north (up), 90 = east (right).

    In image coords, +y is down — so we flip y to make north = up.
    """
    dx = b[0] - a[0]
    dy = -(b[1] - a[1])    # flip so north is "up"
    return (math.degrees(math.atan2(dx, dy)) + 360) % 360


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Node:
    node_id: str
    x: float
    y: float
    kind: str = "aisle"            # aisle | stall | entrance
    label: str = ""                # human-friendly: "Aisle A1", "Stall A1", "West entrance"
    stall_id: Optional[str] = None # if this node IS a stall, link back

    @property
    def pos(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class Edge:
    a: str
    b: str
    distance: float
    floor_change: bool = False


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    entrance_id: Optional[str] = None
    adjacency: dict[str, list[tuple[str, Edge]]] = field(default_factory=dict)

    def add_node(self, n: Node) -> None:
        self.nodes[n.node_id] = n
        self.adjacency.setdefault(n.node_id, [])

    def add_edge(self, a: str, b: str, bidirectional: bool = True) -> None:
        d = _dist(self.nodes[a].pos, self.nodes[b].pos)
        e = Edge(a=a, b=b, distance=d)
        self.edges.append(e)
        self.adjacency.setdefault(a, []).append((b, e))
        if bidirectional:
            self.adjacency.setdefault(b, []).append((a, e))

    @property
    def stall_to_aisle(self) -> dict[str, str]:
        """Map every stall node to the aisle node that serves it.

        Built during graph construction so routing can look up
        "what aisle node is in front of stall X" without searching.
        """
        return getattr(self, "_stall_to_aisle", {})


@dataclass
class RouteStep:
    instruction: str
    distance_px: float
    maneuver: str                 # depart | continue | left | right | slight-left | slight-right | u-turn | arrive
    from_node: str
    to_node: str


@dataclass
class Route:
    target_stall_id: str
    path_node_ids: list[str]
    total_distance_px: float
    steps: list[RouteStep]
    eta_seconds: float            # rough — assumes ~4.5 m/s in-lot driving

    def as_dict(self) -> dict:
        return {
            "target_stall_id": self.target_stall_id,
            "path_node_ids": self.path_node_ids,
            "total_distance_px": round(self.total_distance_px, 1),
            "eta_seconds": round(self.eta_seconds, 1),
            "steps": [{
                "instruction": s.instruction,
                "distance_px": round(s.distance_px, 1),
                "maneuver": s.maneuver,
                "from_node": s.from_node,
                "to_node": s.to_node,
            } for s in self.steps],
        }


# ---------------------------------------------------------------------------
# Graph synthesis from brain stalls
# ---------------------------------------------------------------------------

def build_graph_from_stalls(stalls: list, image_height: int, image_width: int,
                              row_tol_frac: float = 0.06) -> Graph:
    """Synthesize an aisle-and-stall graph from a list of brain Stall records.

    ``stalls`` items must expose: stall_id, label, polygon_px (list of [x,y]).
    """
    g = Graph()
    if not stalls:
        return g

    # ------------------------------------------------------------------ rows
    # Group by polygon-Y centroid using a simple tolerance.
    enriched = []
    for s in stalls:
        poly = s.polygon_px
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        height = max(p[1] for p in poly) - min(p[1] for p in poly)
        enriched.append({
            "stall": s, "cx": cx, "cy": cy, "h": height,
        })
    enriched.sort(key=lambda e: e["cy"])

    row_tol = row_tol_frac * image_height
    rows: list[list[dict]] = []
    for item in enriched:
        if rows and abs(item["cy"] - rows[-1][-1]["cy"]) < row_tol:
            rows[-1].append(item)
        else:
            rows.append([item])
    # Sort each row left-to-right
    for row in rows:
        row.sort(key=lambda e: e["cx"])

    # --------------------------------------------------------- per-row aisle
    # Aisle is a STRAIGHT LINE fit through the row's stall centroids, offset
    # down by half the median stall height. Aisle nodes sit ON that line at
    # each stall's x. Result: consecutive aisle nodes are collinear, so A*'s
    # turn classifier doesn't fire spuriously.
    row_aisle_ends: list[tuple[str, str]] = []
    stall_to_aisle: dict[str, str] = {}
    for ri, row in enumerate(rows):
        xs = np.array([item["cx"] for item in row])
        ys = np.array([item["cy"] for item in row])
        med_h = float(np.median([item["h"] for item in row]))
        offset = med_h * 0.55
        if len(row) >= 2:
            slope, intercept = np.polyfit(xs, ys, 1)
        else:
            slope, intercept = 0.0, ys[0]
        prev_aisle_id = None
        leftmost = None; rightmost = None
        for ci, item in enumerate(row):
            stall = item["stall"]
            ax = float(item["cx"])
            ay = float(slope * ax + intercept + offset)
            ay = min(image_height - 5, max(5, ay))
            aisle_id = f"R{ri}_aisle_{ci}"
            g.add_node(Node(aisle_id, ax, ay, kind="aisle",
                              label=f"Aisle near {stall.label}"))
            stall_to_aisle[stall.stall_id] = aisle_id
            if prev_aisle_id is not None:
                g.add_edge(prev_aisle_id, aisle_id)
            prev_aisle_id = aisle_id
            if leftmost  is None: leftmost  = aisle_id
            rightmost = aisle_id
        row_aisle_ends.append((leftmost, rightmost))
    g._stall_to_aisle = stall_to_aisle

    # ----------------------- vertical links between rows (one at each side)
    for i in range(len(row_aisle_ends) - 1):
        a_left, a_right = row_aisle_ends[i]
        b_left, b_right = row_aisle_ends[i + 1]
        if a_left and b_left:   g.add_edge(a_left,  b_left)
        if a_right and b_right: g.add_edge(a_right, b_right)

    # -------------------------------------------------- entrance designation
    # Front-most row, leftmost aisle node = the entrance (matches camera POV).
    if rows:
        front_row_idx = len(rows) - 1
        ent_id = row_aisle_ends[front_row_idx][0]
        if ent_id is not None:
            g.nodes[ent_id].kind = "entrance"
            g.nodes[ent_id].label = "Entrance"
            g.entrance_id = ent_id

    return g


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------

def shortest_path(g: Graph, start_id: str, goal_id: str) -> Optional[tuple[list[str], float]]:
    if start_id not in g.nodes or goal_id not in g.nodes:
        return None
    if start_id == goal_id:
        return ([start_id], 0.0)

    goal = g.nodes[goal_id]

    def h(nid: str) -> float:
        return _dist(g.nodes[nid].pos, goal.pos)

    open_heap: list[tuple[float, int, str]] = []
    counter = 0
    heapq.heappush(open_heap, (h(start_id), counter, start_id))
    came_from: dict[str, str] = {}
    g_score: dict[str, float] = {start_id: 0.0}
    closed: set[str] = set()

    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur == goal_id:
            path: list[str] = [cur]
            while cur in came_from:
                cur = came_from[cur]; path.append(cur)
            path.reverse()
            return path, g_score[goal_id]
        if cur in closed: continue
        closed.add(cur)
        for nb, edge in g.adjacency.get(cur, []):
            tentative = g_score[cur] + edge.distance
            if tentative < g_score.get(nb, math.inf):
                came_from[nb] = cur
                g_score[nb] = tentative
                counter += 1
                heapq.heappush(open_heap, (tentative + h(nb), counter, nb))
    return None


# ---------------------------------------------------------------------------
# Turn-by-turn generation
# ---------------------------------------------------------------------------

def _classify_turn(prev_b: float, next_b: float) -> tuple[str, str]:
    delta = ((next_b - prev_b + 540) % 360) - 180
    a = abs(delta)
    if a < 20:  return "continue",     "Continue straight"
    if a > 160: return "u-turn",       "Make a U-turn"
    if a < 55:  return ("slight-left", "Bear left") if delta < 0 else ("slight-right", "Bear right")
    return ("left", "Turn left") if delta < 0 else ("right", "Turn right")


def _fmt_distance_px(px: float) -> str:
    # No real calibration — quote pixels as a rough "X paces" so the UI has
    # something concrete. When we have lat/lon, swap for metres.
    if px < 60:  return f"{int(px)} px"
    return f"~{int(px)} px"


def build_route(g: Graph, target_stall_node_id: str) -> Optional[Route]:
    if g.entrance_id is None:
        return None
    found = shortest_path(g, g.entrance_id, target_stall_node_id)
    if found is None: return None
    path, total = found
    if len(path) < 2:
        # We're already at the target.
        return Route(
            target_stall_id=g.nodes[target_stall_node_id].stall_id or "",
            path_node_ids=path, total_distance_px=0.0, steps=[
                RouteStep("You have arrived.", 0.0, "arrive", path[0], path[0])
            ], eta_seconds=0.0,
        )

    # Step 1 — depart from entrance.
    nodes = [g.nodes[nid] for nid in path]
    first_b = _bearing(nodes[0].pos, nodes[1].pos)
    steps: list[RouteStep] = [
        RouteStep(f"Enter from {nodes[0].label}, heading {_compass(first_b)}",
                   0.0, "depart", nodes[0].node_id, nodes[0].node_id),
    ]

    # Buffer "continue" runs so we don't say continue, continue, continue.
    buf_dist = 0.0; buf_from = nodes[0].node_id; buf_to = nodes[0].node_id
    buf_maneuver = "continue"; buf_verb = "Continue along the aisle"
    prev_b = first_b

    for i in range(1, len(nodes)):
        a, b = nodes[i - 1], nodes[i]
        seg_d = _dist(a.pos, b.pos)
        bear = _bearing(a.pos, b.pos)
        maneuver, verb = _classify_turn(prev_b, bear)
        if maneuver == "continue":
            buf_dist += seg_d
            buf_to = b.node_id
        else:
            if buf_dist > 0:
                steps.append(RouteStep(
                    f"{buf_verb} for {_fmt_distance_px(buf_dist)}",
                    buf_dist, buf_maneuver, buf_from, buf_to))
            buf_dist = seg_d; buf_from = a.node_id; buf_to = b.node_id
            buf_maneuver = maneuver; buf_verb = verb
        prev_b = bear

    if buf_dist > 0:
        steps.append(RouteStep(
            f"{buf_verb} for {_fmt_distance_px(buf_dist)}",
            buf_dist, buf_maneuver, buf_from, buf_to))

    # Arrival
    last = nodes[-1]
    if last.kind == "stall":
        msg = f"Arrive at your spot, {last.label.replace('Stall ', '')}, on your right."
    else:
        msg = "Arrive at your spot."
    steps.append(RouteStep(msg, 0.0, "arrive", last.node_id, last.node_id))

    eta = total / (4.5 * 30)   # treat 30 px ≈ 1 m, 4.5 m/s — VERY rough
    return Route(
        target_stall_id=g.nodes[target_stall_node_id].stall_id or "",
        path_node_ids=path, total_distance_px=total,
        steps=steps, eta_seconds=eta,
    )


_COMPASS = ["north", "northeast", "east", "southeast",
              "south", "southwest", "west", "northwest"]


def _compass(bearing: float) -> str:
    return _COMPASS[int((bearing + 22.5) // 45) % 8]


# ---------------------------------------------------------------------------
# Top-level convenience: brain → stalls → graph → route
# ---------------------------------------------------------------------------

def route_to_stall(brain, camera_id: str, target_stall_id: str,
                    image_height: int = 1080, image_width: int = 1920
                    ) -> Optional[Route]:
    """Brain → graph → A* → turn-by-turn → Route.

    The route ends at the AISLE NODE in front of the stall (not the stall
    itself) — drivers pull in from that aisle. The final step is "Arrive at
    your spot" with the stall label baked in.
    """
    stalls = brain.known_stalls(camera_id)
    if not stalls:
        return None
    g = build_graph_from_stalls(stalls, image_height, image_width)
    target_stall = next((s for s in stalls if s.stall_id == target_stall_id), None)
    if target_stall is None:
        return None
    target_aisle = g.stall_to_aisle.get(target_stall_id)
    if target_aisle is None:
        return None
    route = build_route(g, target_aisle)
    if route is None:
        return None
    # Rewrite the arrival step to name the actual stall (not the aisle node).
    if route.steps and route.steps[-1].maneuver == "arrive":
        route.steps[-1].instruction = f"Arrive at your spot, {target_stall.label}, on your right."
    route.target_stall_id = target_stall_id
    return route
