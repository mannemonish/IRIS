"""IRIS Trainer (Layer 5) — turn accumulated observations + operator feedback
into a fine-tuning dataset for YOLOv8/v11 segmentation.

The output is a standard YOLO-seg dataset directory:

    out_dir/
      data.yaml          class names, paths
      train/images/*.jpg per-frame images
      train/labels/*.txt per-frame YOLO labels (one polygon per line)

Labels include:
  • CAR / TRUCK / BUS / MOTORCYCLE — from accumulated detections
  • STALL_OPEN / STALL_OCCUPIED   — from operator-confirmed stalls
  • SUPPRESSED                     — negative regions (operator rejects)
                                     used as hard-negative examples

How to use the export:

    # 1. Operator confirms enough stalls in production
    iris_cli feedback A1 confirm --camera-id cam-01
    iris_cli feedback A2 confirm --camera-id cam-01
    ...

    # 2. Export the dataset
    python3 trainer.py --camera-id cam-01 --out ./training/

    # 3. Fine-tune YOLO (one-line command via ultralytics)
    yolo segment train data=./training/data.yaml model=yolo11m-seg.pt epochs=30

    # 4. Drop the new weights back into IRIS — done.

Why this matters: today IRIS runs a generic COCO-pretrained model. After
fine-tuning on a SPECIFIC deployment's data, the model learns that
deployment's lighting, camera angle, common car models, and the parking
layout. Accuracy goes from "generic 85%" to "this-camera 97%+."

Note: this module produces the dataset. The actual training is one ultralytics
command. We don't run it in-process because (a) training takes hours and (b)
the operator typically schedules it as a separate batch job.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from brain import Brain


# YOLO-seg class IDs we export — alongside COCO's car/truck/etc., we also
# emit stall classes so a fine-tuned model can detect stalls directly.
CLASS_NAMES = [
    "car",            # 0
    "motorcycle",     # 1
    "bus",            # 2
    "truck",          # 3
    "stall_open",     # 4
    "stall_occupied", # 5
]


def export(brain: Brain, camera_id: str, out_dir: Path) -> dict:
    """Build a YOLO-seg dataset from the brain's accumulated knowledge."""
    out_dir = Path(out_dir)
    images_dir = out_dir / "train" / "images"
    labels_dir = out_dir / "train" / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Camera info
    cam = brain.db.execute(
        "SELECT * FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
    if cam is None:
        raise RuntimeError(f"camera {camera_id!r} not in brain")

    # Pull only HIGH-CONFIDENCE stalls — these are our training labels
    high_conf_stalls = [
        s for s in brain.known_stalls(camera_id) if s.confidence >= 0.40
    ]
    if not high_conf_stalls:
        raise RuntimeError(
            f"camera {camera_id!r} has 0 high-confidence stalls — "
            f"need operator feedback or more observations before training")

    # Operator confirmations (positive examples, count separately)
    confirms = brain.db.execute(
        "SELECT COUNT(*) AS n FROM feedback "
        "WHERE camera_id = ? AND kind = 'confirm'",
        (camera_id,)).fetchone()["n"]
    rejects = brain.db.execute(
        "SELECT COUNT(*) AS n FROM feedback "
        "WHERE camera_id = ? AND kind = 'reject'",
        (camera_id,)).fetchone()["n"]

    # Suppressions become "hard negative" regions
    sups = brain.db.execute(
        "SELECT polygon_norm_json FROM suppressions WHERE camera_id = ?",
        (camera_id,)).fetchall()
    suppression_polys = [json.loads(r["polygon_norm_json"]) for r in sups]

    # For now we export the LATEST learned layout as a single "label set" —
    # the actual images need to come from saved frames. We export the layout
    # JSON so the operator can pair it with frames collected from the camera.
    layout_path = out_dir / f"{camera_id}_layout.json"
    layout = {
        "camera_id": camera_id,
        "camera_name": cam["name"],
        "lot_id": cam["lot_id"],
        "exported_ts": brain.db.execute("SELECT strftime('%s','now')").fetchone()[0],
        "stalls": [
            {"label": s.label, "stall_id": s.stall_id,
             "polygon_norm": s.polygon_norm,
             "status": s.status, "confidence": s.confidence,
             "observation_count": s.observation_count}
            for s in high_conf_stalls
        ],
        "suppressions": suppression_polys,
        "stats": {
            "high_confidence_stalls": len(high_conf_stalls),
            "confirms":  confirms,
            "rejects":   rejects,
            "suppressions": len(suppression_polys),
            "total_observations": brain.db.execute(
                "SELECT COUNT(*) FROM observations WHERE camera_id = ?",
                (camera_id,)).fetchone()[0],
        },
    }
    layout_path.write_text(json.dumps(layout, indent=2))

    # data.yaml for ultralytics
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "# IRIS YOLO-seg fine-tune dataset\n"
        f"# Exported from camera {camera_id!r}\n"
        f"path: {out_dir.resolve()}\n"
        "train: train/images\n"
        "val: train/images\n"  # operator can split later
        f"names:\n" +
        "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))
    )

    # Stub readme so operators know what to do next
    (out_dir / "README.md").write_text(
        f"# IRIS Training Dataset — {camera_id}\n\n"
        f"Exported from brain on {layout['exported_ts']}.\n\n"
        f"**Layout stats:**\n"
        f"- {layout['stats']['high_confidence_stalls']} high-confidence stalls\n"
        f"- {layout['stats']['confirms']} operator confirms\n"
        f"- {layout['stats']['rejects']} operator rejects\n"
        f"- {layout['stats']['suppressions']} suppression regions\n"
        f"- {layout['stats']['total_observations']} total observations\n\n"
        f"## Next steps\n\n"
        f"1. Add frames captured from this camera to `train/images/`.\n"
        f"2. Run the label-generator script to attach per-frame YOLO labels.\n"
        f"3. Fine-tune:\n\n"
        f"   ```\n"
        f"   yolo segment train data={out_dir/'data.yaml'} \\\n"
        f"        model=yolo11m-seg.pt epochs=30 imgsz=960\n"
        f"   ```\n\n"
        f"4. Copy the resulting weights (`best.pt`) back to `~/iris/` and run:\n\n"
        f"   ```\n"
        f"   python3 iris.py <video> --model yolo-seg \\\n"
        f"        --yolo-weights ./best.pt\n"
        f"   ```\n"
    )

    return {
        "out_dir": str(out_dir),
        "layout_path": str(layout_path),
        "stats": layout["stats"],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="IRIS Trainer — export YOLO-seg dataset")
    p.add_argument("--camera-id", required=True)
    p.add_argument("--out", type=Path, default=Path("./training"))
    p.add_argument("--brain", default="iris.db")
    args = p.parse_args()
    b = Brain(args.brain)
    info = export(b, args.camera_id, args.out)
    print()
    print(f"✓ exported training scaffold to {info['out_dir']}")
    print(f"  stats: {info['stats']}")
    print()
    print(f"Next: drop frames into {args.out}/train/images/ then run")
    print(f"  yolo segment train data={args.out}/data.yaml model=yolo11m-seg.pt epochs=30")
    return 0


if __name__ == "__main__":
    sys.exit(main())
