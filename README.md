# Steel Surface Defect Detection using YOLOv8

Automated visual quality inspection for hot-rolled steel sheets. A YOLOv8 model detects 6 defect
types from the NEU-DET dataset, and every sheet gets a **PASS / REJECT** decision with defect type,
count and location written to a CSV inspection report.

**Live demo:** https://steel-defect-hamsini.streamlit.app 

![predictions](results/demo_screenshot.png)

## Results (held-out test set: 270 images, never seen in training)

| Metric | Value |
|---|---|
| mAP@0.5 | **0.745** |
| mAP@0.5:0.95 | 0.383 |
| Precision / Recall | 0.637 / 0.723 |
| Inference speed | ~11 ms per image (Tesla T4) |

| Defect | AP@0.5 |
|---|---|
| Scratches | 0.925 |
| Patches | 0.912 |
| Pitted surface | 0.825 |
| Inclusion | 0.800 |
| Rolled-in scale | 0.618 |
| Crazing | 0.392 |

Crazing is the hardest class: it is a network of fine, low-contrast cracks spread across the surface and is easily confused with rolled-in scale.

## How it works
1. **Data**: NEU-DET, 1,800 grayscale 200×200 images, 300 per class. `prepare_dataset.py` converts the Pascal-VOC XML boxes to YOLO format and does a stratified 70/15/15 split.
2. **Training** (`train_colab.ipynb`, Colab T4 GPU): YOLOv8s pretrained on COCO, fine-tuned 60 epochs at 640 px with flip / rotation / brightness / scale / mosaic augmentation and early stopping.
3. **Inspection report** (`inspect_report.py`): a sheet is REJECTED if any defect is detected above the confidence threshold (0.25), otherwise PASS. Output CSV columns: `sheet_id, decision, defect_count, defect_types, locations, max_confidence`.
4. **Demo** (`app.py`): Streamlit app — upload images, see boxes, PASS/REJECT badges, download the CSV.

## Run it
```bash
pip install -r requirements.txt
python inspect_report.py --weights models/best.pt --images samples --out results/inspection_report.csv
streamlit run app.py
```

## Limitations / next steps
- NEU-DET has no defect-free images, so the PASS path is driven by the confidence threshold; a real line would need clean-sheet images to tune the false-reject rate.
- Crazing and rolled-in scale look similar and are usually the hardest classes.
- Next: try YOLOv8m / higher resolution, add defect-free samples, measure inference speed per sheet.
