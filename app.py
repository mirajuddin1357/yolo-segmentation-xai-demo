"""
YOLO Segmentation & XAI Grad-CAM Research Demo

Research deployment comparing YOLO11n-seg vs YOLO26-seg
with Grad-CAM saliency attribution for explainable inference.

Run with: streamlit run app.py
"""

import io
import os
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.segmentation import YOLOSegmenter
from src.postprocessing import SegmentationResult
from src.utils import (
    draw_segmentation_results,
    create_mask_image,
    validate_models,
    get_missing_model_message,
)
from src.explainability import ProtoCAMEngine, COLORMAP_MAP, ExplainabilityResult


# --- Configuration -----------------------------------------------------------

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_OPTIONS = {
    "YOLO11n-seg": "yolo11n-seg.onnx",
    "YOLO26-seg": "yolo26-seg.onnx",
}


# --- Page Setup ---------------------------------------------------------------

st.set_page_config(
    page_title="YOLO Segmentation & XAI Research Demo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-title { text-align: center; padding: 0.8rem 0 0.2rem 0; }
    .main-title h1 {
        background: linear-gradient(135deg, #6C63FF, #48C6EF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800; font-size: 2rem; margin-bottom: 0;
    }
    .main-title p { color: #8B8FA3; font-size: 0.92rem; margin-top: 0.15rem; }

    .metric-row {
        display: flex; flex-wrap: wrap; gap: 0.7rem;
        margin: 0.6rem 0 1rem 0;
    }
    .metric-card {
        flex: 1 1 140px;
        background: linear-gradient(145deg, #1C2033, #141726);
        border: 1px solid rgba(108,99,255,0.2);
        border-radius: 10px; padding: 0.75rem 1rem;
    }
    .metric-card .label {
        color: #8B8FA3; font-size: 0.72rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.2rem;
    }
    .metric-card .value { font-size: 1.15rem; font-weight: 700; }
    .metric-card .value.purple { color: #7B73FF; }
    .metric-card .value.green  { color: #36D399; }
    .metric-card .value.yellow { color: #FBBD23; }
    .metric-card .value.blue   { color: #48C6EF; }

    .footer {
        text-align: center; color: #666; font-size: 0.72rem;
        margin-top: 2rem; padding-top: 0.6rem;
        border-top: 1px solid rgba(255,255,255,0.05);
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --- Cached Loaders -----------------------------------------------------------

@st.cache_resource
def load_model(filename: str) -> YOLOSegmenter:
    return YOLOSegmenter(str(MODELS_DIR / filename))

@st.cache_resource
def get_xai_engine() -> ProtoCAMEngine:
    return ProtoCAMEngine()


# --- Helpers ------------------------------------------------------------------

def to_cv2(pil_img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

def to_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()

def metrics_html(items: list) -> str:
    cards = ""
    for label, value, color in items:
        cards += f'<div class="metric-card"><div class="label">{label}</div><div class="value {color}">{value}</div></div>'
    return f'<div class="metric-row">{cards}</div>'


def run_model(filename: str, img_bgr: np.ndarray, conf: float,
              cmap: str, alpha: float) -> tuple:
    """Run one model and return (result, annotated, mask, xai_result, segmenter)."""
    seg = load_model(filename)
    result = seg.predict(img_bgr, conf_threshold=conf, iou_threshold=0.45)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    annotated = draw_segmentation_results(
        img_rgb, result.boxes, result.scores, result.class_ids,
        result.masks, seg.class_names,
    )
    mask_img = create_mask_image(result.masks, result.class_ids, img_rgb.shape[:2])

    xai = get_xai_engine()
    xai_res = xai.explain(
        image_rgb=img_rgb,
        segmentation_result=result,
        target_detection_idx=-1,
        colormap_name=cmap,
        alpha=alpha,
        class_names=seg.class_names,
    )

    return result, annotated, mask_img, xai_res, seg


# --- Main Application ---------------------------------------------------------

def main():
    st.markdown("""
    <div class="main-title">
        <h1>YOLO Segmentation & XAI Research Demo</h1>
        <p>YOLO11n-seg vs YOLO26-seg | Grad-CAM Saliency Attribution | ONNX Runtime</p>
    </div>
    """, unsafe_allow_html=True)

    # Validate models
    validation = validate_models(str(MODELS_DIR))
    missing = get_missing_model_message(validation)
    if missing:
        st.error(missing)
        st.stop()

    # Sidebar
    with st.sidebar:
        st.markdown("### Settings")
        conf = st.slider("Confidence Threshold", 0.05, 1.0, 0.25, 0.05)

        st.markdown("---")
        st.markdown("### Grad-CAM XAI")
        cmap = st.selectbox("Heatmap Colormap", list(COLORMAP_MAP.keys()), index=0)
        alpha = st.slider("Overlay Opacity", 0.1, 0.9, 0.50, 0.05)

        st.markdown("---")
        analyze = st.button("Run Analysis", type="primary", width='stretch')

    # Image Input
    up_col, sample_col = st.columns([4, 1])
    with up_col:
        uploaded = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"],
            label_visibility="collapsed",
        )
    with sample_col:
        use_sample = st.button("Use Sample", width='stretch')

    if "img" not in st.session_state:
        st.session_state.img = None

    if uploaded:
        st.session_state.img = to_cv2(Image.open(uploaded))
    elif use_sample:
        p = str(ASSETS_DIR / "elephants.jpg")
        if os.path.isfile(p):
            st.session_state.img = cv2.imread(p)

    img_bgr = st.session_state.img

    if analyze or (use_sample and img_bgr is not None):
        st.session_state.run = True

    if img_bgr is None:
        st.info("Upload an image or click Use Sample to begin.")
        return

    if not st.session_state.get("run"):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        st.image(img_rgb, caption="Uploaded image - click Run Analysis", width='stretch')
        return

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Run both models
    with st.spinner("Running YOLO11n-seg..."):
        r1, ann1, mask1, xai1, seg1 = run_model("yolo11n-seg.onnx", img_bgr, conf, cmap, alpha)
    with st.spinner("Running YOLO26-seg..."):
        r2, ann2, mask2, xai2, seg2 = run_model("yolo26-seg.onnx", img_bgr, conf, cmap, alpha)

    # --- Section 1: Segmentation Results ---
    st.markdown("### 1. Segmentation Results")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**YOLO11n-seg**")
        st.image(ann1, width='stretch')
    with c2:
        st.markdown("**YOLO26-seg**")
        st.image(ann2, width='stretch')

    # --- Section 2: Grad-CAM XAI ---
    st.markdown("### 2. XAI Grad-CAM Saliency Attribution")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**YOLO11n-seg Grad-CAM**")
        st.image(xai1.overlay, width='stretch')
    with c4:
        st.markdown("**YOLO26-seg Grad-CAM**")
        st.image(xai2.overlay, width='stretch')

    c5, c6 = st.columns(2)
    with c5:
        st.caption("YOLO11n-seg Raw Heatmap")
        st.image(xai1.raw_heatmap_rgb, width='stretch')
    with c6:
        st.caption("YOLO26-seg Raw Heatmap")
        st.image(xai2.raw_heatmap_rgb, width='stretch')

    # --- Section 3: Segmentation Masks ---
    st.markdown("### 3. Segmentation Masks")
    c7, c8 = st.columns(2)
    with c7:
        st.markdown("**YOLO11n-seg Mask**")
        st.image(mask1, width='stretch')
    with c8:
        st.markdown("**YOLO26-seg Mask**")
        st.image(mask2, width='stretch')

    # --- Section 4: Model Comparison ---
    st.markdown("### 4. Model Comparison")

    st.markdown(metrics_html([
        ("YOLO11n-seg Speed", f"{r1.inference_time_ms:.1f} ms", "yellow"),
        ("YOLO11n-seg Detections", str(r1.n_detections), "green"),
        ("YOLO26-seg Speed", f"{r2.inference_time_ms:.1f} ms", "blue"),
        ("YOLO26-seg Detections", str(r2.n_detections), "green"),
    ]), unsafe_allow_html=True)

    def top_det(r, s):
        if r.n_detections > 0:
            cid = int(r.class_ids[0])
            return f"{s.class_names[cid]} ({r.scores[0]*100:.1f}%)"
        return "None"

    st.dataframe({
        "Property": [
            "Architecture", "NMS Type", "Inference (ms)",
            "Detections", "Top Detection",
            "Grad-CAM Salient Area", "Grad-CAM Peak",
        ],
        "YOLO11n-seg": [
            "YOLOv11 Nano Segment", "Manual NMS", f"{r1.inference_time_ms:.1f}",
            str(r1.n_detections), top_det(r1, seg1),
            f"{xai1.salient_area_pct:.1f}%", f"({xai1.peak_coord[1]}, {xai1.peak_coord[0]})",
        ],
        "YOLO26-seg": [
            "YOLOv26 Segment (E2E)", "Built-in E2E NMS", f"{r2.inference_time_ms:.1f}",
            str(r2.n_detections), top_det(r2, seg2),
            f"{xai2.salient_area_pct:.1f}%", f"({xai2.peak_coord[1]}, {xai2.peak_coord[0]})",
        ],
    }, width='stretch', hide_index=True)

    # --- Section 5: Per-Detection Details ---
    st.markdown("### 5. Per-Detection Details")
    tab1, tab2 = st.tabs(["YOLO11n-seg", "YOLO26-seg"])

    for tab, result, seg in [(tab1, r1, seg1), (tab2, r2, seg2)]:
        with tab:
            if result.n_detections == 0:
                st.info("No detections found.")
            else:
                rows = []
                for i in range(result.n_detections):
                    cid = int(result.class_ids[i])
                    x1, y1, x2, y2 = result.boxes[i].astype(int)
                    rows.append({
                        "#": i + 1,
                        "Class": seg.class_names[cid],
                        "Confidence": f"{result.scores[i]:.3f}",
                        "BBox": f"({x1},{y1})-({x2},{y2})",
                    })
                st.dataframe(rows, width='stretch', hide_index=True)

    # --- Section 6: Downloads ---
    st.markdown("### 6. Download Results")

    st.markdown("**YOLO11n-seg Downloads**")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button("Segmentation Result", to_bytes(ann1),
                           "yolo11n_segmentation.png", "image/png", width='stretch')
    with d2:
        st.download_button("Grad-CAM Overlay", to_bytes(xai1.overlay),
                           "yolo11n_gradcam_overlay.png", "image/png", width='stretch')
    with d3:
        st.download_button("Segmentation Mask", to_bytes(mask1),
                           "yolo11n_mask.png", "image/png", width='stretch')
    with d4:
        st.download_button("Raw Heatmap", to_bytes(xai1.raw_heatmap_rgb),
                           "yolo11n_raw_heatmap.png", "image/png", width='stretch')

    st.markdown("**YOLO26-seg Downloads**")
    d5, d6, d7, d8 = st.columns(4)
    with d5:
        st.download_button("Segmentation Result ", to_bytes(ann2),
                           "yolo26_segmentation.png", "image/png", width='stretch')
    with d6:
        st.download_button("Grad-CAM Overlay ", to_bytes(xai2.overlay),
                           "yolo26_gradcam_overlay.png", "image/png", width='stretch')
    with d7:
        st.download_button("Segmentation Mask ", to_bytes(mask2),
                           "yolo26_mask.png", "image/png", width='stretch')
    with d8:
        st.download_button("Raw Heatmap ", to_bytes(xai2.raw_heatmap_rgb),
                           "yolo26_raw_heatmap.png", "image/png", width='stretch')

    st.markdown('<div class="footer">YOLO Segmentation & XAI Research Demo | ONNX Runtime | Brain Tumor Segmentation & Classification Research</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
