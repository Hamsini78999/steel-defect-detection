"""Streamlit live demo.  Run: streamlit run app.py   (needs models/best.pt)"""
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from inspect_report import decide, result_to_detections

st.set_page_config(page_title="Steel Surface Defect Inspection", page_icon="🔍", layout="wide")
st.title("🔍 Steel Surface Defect Detection (YOLOv8)")
st.caption("Detects 6 NEU defect types — crazing, inclusion, patches, pitted surface, "
           "rolled-in scale, scratches — and gives each sheet a PASS / REJECT decision.")


@st.cache_resource
def load_model():
    return YOLO("models/best.pt")


model = load_model()
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)

files = st.file_uploader("Upload steel-sheet images", type=["jpg", "jpeg", "png", "bmp"],
                         accept_multiple_files=True)
if not files and os.path.isdir("samples"):
    st.info("No upload yet — showing sample images.")
    files = [open(os.path.join("samples", f), "rb") for f in sorted(os.listdir("samples"))[:6]]

rows = []
if files:
    cols = st.columns(3)
    for i, f in enumerate(files):
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        r = model.predict(img, conf=conf, verbose=False)[0]
        rep = decide(result_to_detections(r), conf)
        name = os.path.basename(getattr(f, "name", f"sheet_{i}"))
        rows.append({"sheet_id": name, **rep})
        with cols[i % 3]:
            st.image(r.plot()[:, :, ::-1])
            badge = "🟥 REJECT" if rep["decision"] == "REJECT" else "🟩 PASS"
            st.markdown(f"**{name}** — {badge}  \n{rep['defect_types']}")

    report = pd.DataFrame(rows)
    st.subheader("Inspection report")
    st.dataframe(report)
    st.download_button("Download report (CSV)", report.to_csv(index=False), "inspection_report.csv")
