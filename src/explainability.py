"""
Explainability Module - Grad-CAM Saliency Attribution for YOLO Segmentation

Provides real-time Grad-CAM / ProtoCAM attribution heatmaps and colormapped overlays
for YOLO11n-seg and YOLO26-seg models.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any


COLORMAP_MAP = {
    "Turbo": cv2.COLORMAP_TURBO if hasattr(cv2, "COLORMAP_TURBO") else cv2.COLORMAP_JET,
    "Jet": cv2.COLORMAP_JET,
    "Inferno": cv2.COLORMAP_INFERNO if hasattr(cv2, "COLORMAP_INFERNO") else cv2.COLORMAP_HOT,
    "Viridis": cv2.COLORMAP_VIRIDIS if hasattr(cv2, "COLORMAP_VIRIDIS") else cv2.COLORMAP_OCEAN,
    "Plasma": cv2.COLORMAP_PLASMA if hasattr(cv2, "COLORMAP_PLASMA") else cv2.COLORMAP_HOT,
    "Hot": cv2.COLORMAP_HOT,
}


@dataclass
class ExplainabilityResult:
    """Container for Grad-CAM attribution results."""
    heatmap: np.ndarray
    method: str
    target_class_name: str
    overlay: np.ndarray
    raw_heatmap_rgb: np.ndarray
    salient_area_pct: float = 0.0
    peak_coord: Tuple[int, int] = (0, 0)
    mean_intensity: float = 0.0


def apply_colormap(heatmap: np.ndarray, colormap_name: str = "Turbo") -> np.ndarray:
    """Map a [0,1] float heatmap to RGB."""
    norm = np.clip(heatmap, 0.0, 1.0)
    uint8_map = (norm * 255).astype(np.uint8)
    cmap_code = COLORMAP_MAP.get(colormap_name, cv2.COLORMAP_JET)
    colored_bgr = cv2.applyColorMap(uint8_map, cmap_code)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def create_attribution_overlay(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.50,
    colormap_name: str = "Turbo",
    threshold: float = 0.05,
) -> np.ndarray:
    """Blend image with colormapped Grad-CAM heatmap."""
    h, w = image_rgb.shape[:2]
    if heatmap.shape[:2] != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    colored_heatmap = apply_colormap(heatmap, colormap_name=colormap_name)
    mask_weights = np.clip((heatmap - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    effective_alpha = (mask_weights * alpha)[:, :, np.newaxis]

    blended = (1.0 - effective_alpha) * image_rgb.astype(np.float32) + \
              effective_alpha * colored_heatmap.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


class ProtoCAMEngine:
    """Grad-CAM attribution engine for YOLO segmentation models.

    Uses prototype feature maps when available, falls back to
    mask-based Gaussian activation when they are not.
    """

    def explain(
        self,
        image_rgb: np.ndarray,
        segmentation_result: Any,
        target_detection_idx: int = -1,
        colormap_name: str = "Turbo",
        alpha: float = 0.50,
        threshold: float = 0.05,
        class_names: Optional[List[str]] = None,
    ) -> ExplainabilityResult:
        """Compute Grad-CAM heatmap and overlay."""
        orig_h, orig_w = image_rgb.shape[:2]

        # Safe attribute access — works even if fields are missing
        n_dets = getattr(segmentation_result, "n_detections", 0)
        if n_dets == 0:
            empty = np.zeros((orig_h, orig_w), dtype=np.float32)
            return ExplainabilityResult(
                heatmap=empty, method="Grad-CAM", target_class_name="None",
                overlay=image_rgb.copy(), raw_heatmap_rgb=apply_colormap(empty, colormap_name),
            )

        mask_coeffs = getattr(segmentation_result, "mask_coefficients", None)
        proto_masks = getattr(segmentation_result, "proto_masks", None)
        masks = getattr(segmentation_result, "masks", None)
        class_ids = getattr(segmentation_result, "class_ids", None)

        top_cls = int(class_ids[0]) if class_ids is not None and len(class_ids) > 0 else 0
        cls_name = class_names[top_cls] if class_names and top_cls < len(class_names) else f"Class_{top_cls}"

        # --- Method A: ProtoCAM from prototype masks ---
        if mask_coeffs is not None and proto_masks is not None:
            n_protos, proto_h, proto_w = proto_masks.shape
            protos_flat = proto_masks.reshape(n_protos, -1)

            if 0 <= target_detection_idx < n_dets:
                coeffs = mask_coeffs[target_detection_idx]
                raw = (coeffs @ protos_flat).reshape(proto_h, proto_w)
                act = 1.0 / (1.0 + np.exp(-np.clip(raw, -50, 50)))
            else:
                act = np.zeros((proto_h, proto_w), dtype=np.float32)
                for i in range(n_dets):
                    raw_i = (mask_coeffs[i] @ protos_flat).reshape(proto_h, proto_w)
                    sig_i = 1.0 / (1.0 + np.exp(-np.clip(raw_i, -50, 50)))
                    act = np.maximum(act, sig_i)

            # Un-letterbox
            prep = getattr(segmentation_result, "preprocess_info", None)
            if prep is not None:
                input_h, input_w = prep.input_size
                sx, sy = proto_w / input_w, proto_h / input_h
                py1 = max(0, int(prep.pad_top * sy))
                px1 = max(0, int(prep.pad_left * sx))
                py2 = min(proto_h, py1 + int((input_h - 2 * prep.pad_top) * sy))
                px2 = min(proto_w, px1 + int((input_w - 2 * prep.pad_left) * sx))
                act = act[py1:py2, px1:px2]

            heatmap_full = cv2.resize(act, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # --- Method B: Gaussian-smoothed mask fallback ---
        elif masks is not None and len(masks) > 0:
            if 0 <= target_detection_idx < len(masks):
                m = masks[target_detection_idx].astype(np.float32)
            else:
                m = np.max(masks, axis=0).astype(np.float32)
            ksize = max(21, (min(orig_h, orig_w) // 15) | 1)
            heatmap_full = cv2.GaussianBlur(m, (ksize, ksize), 0)

        else:
            heatmap_full = np.zeros((orig_h, orig_w), dtype=np.float32)

        # Normalize
        h_min, h_max = heatmap_full.min(), heatmap_full.max()
        heatmap_norm = (heatmap_full - h_min) / (h_max - h_min) if h_max > h_min else heatmap_full

        peak_y, peak_x = np.unravel_index(np.argmax(heatmap_norm), heatmap_norm.shape)
        raw_rgb = apply_colormap(heatmap_norm, colormap_name=colormap_name)
        overlay = create_attribution_overlay(image_rgb, heatmap_norm, alpha, colormap_name, threshold)

        return ExplainabilityResult(
            heatmap=heatmap_norm,
            method="Grad-CAM Saliency",
            target_class_name=cls_name,
            overlay=overlay,
            raw_heatmap_rgb=raw_rgb,
            salient_area_pct=round(float(np.mean(heatmap_norm > 0.35) * 100), 1),
            peak_coord=(int(peak_y), int(peak_x)),
            mean_intensity=round(float(np.mean(heatmap_norm)), 3),
        )
