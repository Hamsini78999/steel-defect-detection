"""
Automatic inspection report: run the trained model on a folder of steel-sheet images
and write one CSV row per sheet with a PASS / REJECT decision.

Usage:
    python inspect_report.py --weights models/best.pt --images datasets/neu/images/test --out results/inspection_report.csv
"""
import argparse
import glob
import os
from collections import Counter

import pandas as pd

CONF_THRESHOLD = 0.25   # detections below this confidence are ignored


def decide(detections, conf=CONF_THRESHOLD):
    """detections: list of dicts {class, confidence, x1, y1, x2, y2}. Pure function -> easy to test."""
    kept = [d for d in detections if d["confidence"] >= conf]
    counts = Counter(d["class"] for d in kept)
    return {
        "decision": "REJECT" if kept else "PASS",
        "defect_count": len(kept),
        "defect_types": "; ".join(f"{k} x{v}" for k, v in counts.most_common()) or "none",
        "locations": "; ".join(f"{d['class']}@({d['x1']:.0f},{d['y1']:.0f},{d['x2']:.0f},{d['y2']:.0f})"
                               for d in kept) or "-",
        "max_confidence": round(max((d["confidence"] for d in kept), default=0.0), 3),
    }


def result_to_detections(result):
    """Convert one ultralytics Result object to plain dicts."""
    names = result.names
    dets = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        dets.append({"class": names[int(box.cls)], "confidence": float(box.conf),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return dets


def inspect_folder(weights, folder, conf=CONF_THRESHOLD):
    from ultralytics import YOLO
    model = YOLO(weights)
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*"))
                   if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    rows = []
    for p in paths:
        r = model.predict(p, conf=conf, verbose=False)[0]
        rows.append({"sheet_id": os.path.basename(p), **decide(result_to_detections(r), conf)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="results/inspection_report.csv")
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    a = ap.parse_args()
    df = inspect_folder(a.weights, a.images, a.conf)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.decision.value_counts().to_string())
    print(f"Saved {a.out} ({len(df)} sheets)")
