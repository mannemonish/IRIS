# IRIS

Built from the bottom up. One layer at a time.

## Layers

```
Layer 1 — Annotator          (not built yet)   draw polygons, save ground truth
Layer 2 — Baseline AI        ← we are here     find every car in one image
Layer 3 — Correction loop    (not built yet)   AI proposes, human edits, store labels
Layer 4 — Trainer            (not built yet)   fine-tune on accumulated corrections
Layer 5 — Inference          (not built yet)   latest model in the loop
```

## Layer 2 — what's here today

One file: `detect.py`. Loads an image, runs **Faster R-CNN ResNet50 FPN**
(pretrained on COCO), draws a box around every car / motorcycle / bus / truck
it finds, prints the count, saves an annotated copy.

No parking spots. No occupancy. No learning. The dumbest useful thing.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 detect.py path/to/your/photo.jpg
python3 detect.py path/to/your/photo.jpg --conf 0.5 --out out.jpg
```

Output: an annotated JPG next to the input, plus a stdout list of every
detection (label, confidence, bbox).

## What's deliberately missing

- No spot polygons. Layer 3's job.
- No model training. Layer 4's job.
- No video, no streaming, no API, no UI. Other layers' jobs.

Build one thing at a time. Make it boring. Make it correct. Then go up.
