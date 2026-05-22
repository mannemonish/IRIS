"""IRIS CLI — talk to the brain from the terminal.

    iris_cli status                 system overview
    iris_cli cameras                list every registered camera
    iris_cli stalls <camera_id>     stalls for one camera (sorted by confidence)
    iris_cli events                 recent state-change events
    iris_cli analytics <lot_id>     turnover + occupancy curve
    iris_cli forecast <lot_id>      predicted occupancy by hour
    iris_cli alerts                 active anomalies
    iris_cli review                 stalls that would benefit most from review

All commands read directly from iris.db; the API doesn't need to be running.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from brain import Brain


# ---------------------------------------------------------------------------
# Pretty printing helpers
# ---------------------------------------------------------------------------

GREEN  = "\033[32m"
YELLOW = "\033[33m"
RED    = "\033[31m"
DIM    = "\033[2m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
CYAN   = "\033[36m"


def _bar(value: float, width: int = 20) -> str:
    n = max(0, min(width, int(round(value * width))))
    return "█" * n + DIM + "·" * (width - n) + RESET


def _color_conf(c: float) -> str:
    if c >= 0.80: return GREEN
    if c >= 0.30: return YELLOW
    return RED


def _ts_humanise(ts: float | None) -> str:
    if ts is None: return "—"
    delta = datetime.now().timestamp() - ts
    if delta < 60:           return f"{int(delta)}s ago"
    if delta < 3600:         return f"{int(delta/60)}m ago"
    if delta < 86400:        return f"{int(delta/3600)}h ago"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_status(brain: Brain, args) -> None:
    s = brain.stats()
    print(f"\n{BOLD}IRIS · brain status{RESET}")
    print(f"  db:          {s['db_path']}")
    print(f"  cameras:     {s['cameras']}")
    print(f"  stalls:      {s['stalls']}")
    print(f"  observations:{s['observations']:>4d}")
    print(f"  events:      {brain.db.execute('SELECT COUNT(*) FROM events').fetchone()[0]}")
    print(f"  feedback:    {s['feedback']}")
    print(f"  lots:        {brain.db.execute('SELECT COUNT(*) FROM lots').fetchone()[0]}")
    print(f"  sessions:    {brain.db.execute('SELECT COUNT(*) FROM sessions').fetchone()[0]}")

    # Active alerts
    alerts = brain.anomalies()
    if alerts:
        print(f"\n{BOLD}{YELLOW}⚠ active alerts ({len(alerts)}){RESET}")
        for a in alerts[:5]:
            sev = a["severity"]
            col = RED if sev == "critical" else YELLOW if sev == "warning" else DIM
            print(f"  {col}[{sev:>7s}]{RESET} {a['kind']:<22s} {a.get('message','')}")
    else:
        print(f"\n{GREEN}✓ no active alerts{RESET}")

    # Recent events
    events = brain.recent_events(limit=5)
    if events:
        print(f"\n{BOLD}recent events{RESET}")
        for ev in events:
            t = _ts_humanise(ev["ts"])
            print(f"  {DIM}{t:>10s}{RESET}  {CYAN}{ev['event_type']:<18s}{RESET}"
                  f"  cam={ev['camera_id']}  {ev['prev_state']} → {ev['new_state']}")


def cmd_cameras(brain: Brain, args) -> None:
    rows = brain.db.execute(
        "SELECT camera_id, name, lot_id, last_seen_ts, frame_count FROM cameras "
        "ORDER BY last_seen_ts DESC NULLS LAST").fetchall()
    print(f"\n{BOLD}cameras ({len(rows)}){RESET}")
    print(f"  {'camera_id':<20s}  {'lot':<12s}  {'frames':>6s}  {'last seen':<14s}  name")
    print(f"  {'-'*20}  {'-'*12}  {'-'*6}  {'-'*14}  {'-'*30}")
    for r in rows:
        print(f"  {r['camera_id']:<20s}  {(r['lot_id'] or '—'):<12s}  "
              f"{r['frame_count']:>6d}  {_ts_humanise(r['last_seen_ts']):<14s}  "
              f"{r['name'] or ''}")


def cmd_stalls(brain: Brain, args) -> None:
    stalls = brain.known_stalls(args.camera_id)
    if not stalls:
        print(f"no stalls known for {args.camera_id!r}"); return
    stalls.sort(key=lambda s: (-s.confidence, s.label))
    print(f"\n{BOLD}stalls for {args.camera_id!r} ({len(stalls)}){RESET}")
    print(f"  {'label':<6s}  {'status':<10s}  {'obs':>4s}  conf  ")
    print(f"  {'-'*6}  {'-'*10}  {'-'*4}  ────────────────────")
    for s in stalls:
        col = _color_conf(s.confidence)
        st_col = RED if s.status == "occupied" else GREEN if s.status == "open" else DIM
        print(f"  {s.label:<6s}  {st_col}{s.status:<10s}{RESET}  "
              f"{s.observation_count:>4d}  {col}{s.confidence:.2f}{RESET}  "
              f"{_bar(s.confidence)}")


def cmd_events(brain: Brain, args) -> None:
    events = brain.recent_events(
        camera_id=args.camera_id, lot_id=args.lot_id,
        event_type=args.event_type, limit=args.limit)
    print(f"\n{BOLD}events ({len(events)}){RESET}")
    if not events:
        print(f"  {DIM}no events yet — run iris.py on a video to generate state changes{RESET}")
        return
    for ev in events:
        t = _ts_humanise(ev["ts"])
        col = RED if "occupied" in ev["event_type"] else GREEN if "vacated" in ev["event_type"] else CYAN
        prev = ev["prev_state"] or "—"; new = ev["new_state"] or "—"
        print(f"  {DIM}{t:>10s}{RESET}  {col}{ev['event_type']:<18s}{RESET}"
              f"  cam={ev['camera_id']:<16s}  {prev:>10s} → {new:<10s}"
              f"  {DIM}({ev.get('payload',{}).get('label','') if ev.get('payload') else ''}){RESET}")


def cmd_analytics(brain: Brain, args) -> None:
    a = brain.analytics_lot(args.lot_id, days_back=args.days)
    if a.get("error"):
        print(f"{RED}error: {a['error']}{RESET}"); return
    snap = a["snapshot"]
    print(f"\n{BOLD}{a['lot_id']} · last {a['window_days']} day(s){RESET}")
    print(f"  current: {GREEN}{snap['open']} open{RESET}  "
          f"{RED}{snap['occupied']} taken{RESET}  "
          f"{DIM}{snap['unknown']} unknown{RESET}")

    if a["turnover_top_10"]:
        print(f"\n  {BOLD}top 10 highest-turnover stalls{RESET}")
        max_flips = max((r["flips"] for r in a["turnover_top_10"]), default=1)
        for r in a["turnover_top_10"]:
            sid = r['stall_id'] or "(unresolved label)"
            ratio = r["flips"] / max_flips
            print(f"    {sid[:30]:<30s}  {r['flips']:>3d} flips  {_bar(ratio, 18)}")
    else:
        print(f"  {DIM}no turnover events yet (run a video to generate them){RESET}")

    if a["occupancy_by_hour"]:
        print(f"\n  {BOLD}events by hour of day{RESET}")
        print(f"  hour  occupied  vacated")
        for h in a["occupancy_by_hour"]:
            print(f"  {h['hour']:>4d}  {RED}{h['occupied_events']:>8d}{RESET}  "
                  f"{GREEN}{h['vacated_events']:>7d}{RESET}")


def cmd_forecast(brain: Brain, args) -> None:
    f = brain.forecast_lot(args.lot_id, hour_of_day=args.hour, days_back=args.days)
    if f.get("error"):
        print(f"{RED}error: {f['error']}{RESET}"); return
    print(f"\n{BOLD}forecast for {f['lot_id']}{RESET}")
    p = f["predicted_occupancy_rate"]
    if p is not None:
        col = RED if p > 0.8 else YELLOW if p > 0.5 else GREEN
        print(f"  hour {f['hour_of_day']:02d}:00  →  predicted occupancy: "
              f"{col}{p*100:.0f}%{RESET}  ({f['samples_for_this_hour']} samples)")
    else:
        print(f"  hour {f['hour_of_day']:02d}:00  →  not enough data yet")
    print(f"\n  {BOLD}full curve{RESET}")
    print(f"  hour  occupancy           samples")
    for h in f["full_curve"]:
        rate = h["rate"]
        if rate is None: continue
        col = RED if rate > 0.8 else YELLOW if rate > 0.5 else GREEN
        print(f"  {h['hour']:>4d}  {col}{rate*100:>4.0f}%{RESET} {_bar(rate, 16)}  "
              f"{h['samples']:>5d}")


def cmd_alerts(brain: Brain, args) -> None:
    alerts = brain.anomalies(lot_id=args.lot_id)
    print(f"\n{BOLD}active alerts ({len(alerts)}){RESET}")
    if not alerts:
        print(f"  {GREEN}✓ system healthy{RESET}"); return
    for a in alerts:
        sev = a["severity"]
        col = RED if sev == "critical" else YELLOW if sev == "warning" else DIM
        print(f"  {col}[{sev:>7s}]{RESET} {a['kind']:<24s} {a['message']}")


def cmd_feedback(brain: Brain, args) -> None:
    """iris_cli feedback <stall_label_or_id> confirm|reject [--camera-id ...]"""
    # Resolve label → stable stall_id if the user passed a label like "A5"
    sid = args.target
    if not sid.startswith("camera:") and "/" not in sid and ":" not in sid:
        # Treat as a label — look up
        q = "SELECT stall_id FROM stalls WHERE label = ?"
        params = [sid]
        if args.camera_id:
            q += " AND camera_id = ?"; params.append(args.camera_id)
        q += " ORDER BY observation_count DESC LIMIT 1"
        row = brain.db.execute(q, params).fetchone()
        if not row:
            print(f"{RED}no stall labelled {sid!r} found{RESET}"); return
        sid = row["stall_id"]
    brain.submit_feedback(sid, args.kind, operator=args.operator or "cli")
    print(f"{GREEN}✓ feedback submitted{RESET}: {args.kind} on {sid}")
    if args.kind == "reject":
        n = brain.db.execute("SELECT COUNT(*) FROM suppressions WHERE camera_id IN "
                              "(SELECT DISTINCT camera_id FROM suppressions)").fetchone()[0]
        print(f"  → {n} suppression(s) now active — future detections in this region will be dropped")


def cmd_set_boundary(brain: Brain, args) -> None:
    import json
    p = Path(args.polygon_file)
    if not p.exists():
        print(f"{RED}file not found: {p}{RESET}"); return
    polygon = json.loads(p.read_text())
    if isinstance(polygon, dict) and "polygon_norm" in polygon:
        polygon = polygon["polygon_norm"]
    if not isinstance(polygon, list) or len(polygon) < 3:
        print(f"{RED}expected a list of [x, y] pairs (normalized 0..1){RESET}"); return
    brain.set_camera_boundary(args.camera_id, polygon)
    print(f"{GREEN}✓ boundary set for {args.camera_id!r}{RESET} — {len(polygon)} vertices")


def cmd_auto_boundary(brain: Brain, args) -> None:
    info = brain.auto_set_boundary(args.camera_id, inflate_frac=args.inflate,
                                       min_stalls=args.min_stalls)
    if not info["ok"]:
        print(f"{YELLOW}✗ {info['reason']}{RESET}")
        return
    print(f"{GREEN}✓ auto-boundary set for {args.camera_id!r}{RESET}")
    print(f"  derived from {info['from_promoted_stalls']} promoted stalls")
    print(f"  polygon: {info['vertices']} vertices")
    for x, y in info["polygon_norm"]:
        print(f"    ({x:.3f}, {y:.3f})")


def cmd_purge(brain: Brain, args) -> None:
    n = brain.purge_probationary(args.camera_id, min_age_seconds=args.min_age)
    print(f"\n{GREEN}✓ purged {n} probationary stall(s){RESET} "
          f"(stalls older than {args.min_age}s that never crossed the promotion gate)")


def cmd_consolidate(brain: Brain, args) -> None:
    """Merge near-duplicate stalls in the brain."""
    info = brain.consolidate(args.camera_id, iou_threshold=args.iou)
    print(f"\n{BOLD}consolidate {args.camera_id}{RESET}")
    print(f"  before:  {info['before']} stalls")
    print(f"  merged:  {info['merged']} duplicates")
    print(f"  after:   {GREEN}{info['after']} stalls{RESET}")


def cmd_suppressions(brain: Brain, args) -> None:
    rows = brain.db.execute(
        "SELECT * FROM suppressions" + (
            " WHERE camera_id = ?" if args.camera_id else "") + " ORDER BY created_ts DESC",
        (args.camera_id,) if args.camera_id else ()).fetchall()
    print(f"\n{BOLD}suppressions ({len(rows)}){RESET}")
    print(f"  {DIM}image regions where IRIS will not propose stalls — learned from operator rejects{RESET}\n")
    print(f"  {'cam':<18s}  {'rejected':<10s}  {'reason':<18s}  hits  age")
    print(f"  {'-'*18}  {'-'*10}  {'-'*18}  ────  ──────")
    for r in rows:
        print(f"  {r['camera_id'][:18]:<18s}  {(r['rejected_label'] or '—'):<10s}  "
              f"{r['reason']:<18s}  {r['hits']:>4d}  {_ts_humanise(r['created_ts'])}")


def cmd_review(brain: Brain, args) -> None:
    queue = brain.review_queue(lot_id=args.lot_id, limit=args.limit)
    print(f"\n{BOLD}review queue ({len(queue)} items){RESET}")
    print(f"  {DIM}highest impact first — operator confirming these gives the biggest confidence jump{RESET}")
    print()
    print(f"  {'label':<6s}  {'status':<10s}  conf   obs   priority  recent_1h")
    print(f"  {'-'*6}  {'-'*10}  ────   ───   ────────  ─────────")
    for q in queue:
        col = _color_conf(q["confidence"])
        st_col = RED if q["status"] == "occupied" else GREEN if q["status"] == "open" else DIM
        print(f"  {q['label']:<6s}  {st_col}{q['status']:<10s}{RESET}  "
              f"{col}{q['confidence']:.2f}{RESET}   {q['observation_count']:>3d}   "
              f"{q['priority_score']:>8.2f}  {q['recent_observations_1h']:>9d}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description="IRIS CLI — talk to the brain")
    p.add_argument("--brain", default="iris.db", help="Path to iris.db")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status",   help="System overview")
    sub.add_parser("cameras",  help="Camera registry")
    ps = sub.add_parser("stalls", help="Stalls for one camera")
    ps.add_argument("camera_id")
    pe = sub.add_parser("events",  help="Recent events")
    pe.add_argument("--camera-id"); pe.add_argument("--lot-id")
    pe.add_argument("--event-type"); pe.add_argument("--limit", type=int, default=20)
    pa = sub.add_parser("analytics", help="Lot analytics")
    pa.add_argument("lot_id"); pa.add_argument("--days", type=int, default=7)
    pf = sub.add_parser("forecast",  help="Lot forecast")
    pf.add_argument("lot_id"); pf.add_argument("--hour", type=int, default=None)
    pf.add_argument("--days", type=int, default=14)
    pl = sub.add_parser("alerts",  help="Active anomalies")
    pl.add_argument("--lot-id")
    pr = sub.add_parser("review",  help="Operator review queue")
    pr.add_argument("--lot-id"); pr.add_argument("--limit", type=int, default=20)
    pfb = sub.add_parser("feedback", help="Confirm or reject a stall — IRIS learns from this")
    pfb.add_argument("target", help="Stall label (A5) or stable stall_id")
    pfb.add_argument("kind", choices=["confirm", "reject"])
    pfb.add_argument("--camera-id"); pfb.add_argument("--operator")
    psup = sub.add_parser("suppressions", help="Show learned no-go zones")
    psup.add_argument("--camera-id")
    pco = sub.add_parser("consolidate", help="Merge near-duplicate stalls (call after bulk learning)")
    pco.add_argument("camera_id")
    pco.add_argument("--iou", type=float, default=0.30)
    ppu = sub.add_parser("purge", help="Drop probationary stalls that never made it to the trusted layout")
    ppu.add_argument("camera_id")
    ppu.add_argument("--min-age", type=float, default=60.0)
    psb = sub.add_parser("set-boundary", help="Set the parking-area polygon for a camera")
    psb.add_argument("camera_id")
    psb.add_argument("polygon_file", help="JSON file containing the polygon "
                                             "(list of [x, y] pairs, normalized 0..1)")
    pab = sub.add_parser("auto-boundary",
                           help="Auto-discover the lot boundary from observations")
    pab.add_argument("camera_id")
    pab.add_argument("--inflate", type=float, default=0.05,
                       help="Fraction to inflate the convex hull")
    pab.add_argument("--min-stalls", type=int, default=4)

    args = p.parse_args()
    brain = Brain(args.brain)
    handlers = {
        "status": cmd_status, "cameras": cmd_cameras, "stalls": cmd_stalls,
        "events": cmd_events, "analytics": cmd_analytics, "forecast": cmd_forecast,
        "alerts": cmd_alerts, "review": cmd_review,
        "feedback": cmd_feedback, "suppressions": cmd_suppressions,
        "consolidate": cmd_consolidate, "purge": cmd_purge,
        "set-boundary": cmd_set_boundary,
        "auto-boundary": cmd_auto_boundary,
    }
    handlers[args.cmd](brain, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
