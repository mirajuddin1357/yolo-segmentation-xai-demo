"""
Utility Functions for YOLO Segmentation Deployment Demo

Provides:
- COCO class names (80 classes)
- Color palette generation
- Visualization (drawing masks, boxes, labels on images)
- Mask compositing for download
- Model file validation
"""

import ast
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ─── COCO 80-Class Names ─────────────────────────────────────────────────────

COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def parse_class_names_from_metadata(metadata_str: str) -> List[str]:
    """Parse class names from ONNX model metadata 'names' field.

    The metadata typically stores names as a Python dict string like:
    {0: 'person', 1: 'bicycle', ...}

    Args:
        metadata_str: The raw string from model metadata.

    Returns:
        Ordered list of class names. Falls back to COCO_CLASSES on error.
    """
    try:
        names_dict = ast.literal_eval(metadata_str)
        if isinstance(names_dict, dict):
            max_idx = max(names_dict.keys())
            return [names_dict.get(i, f"class_{i}") for i in range(max_idx + 1)]
    except (ValueError, SyntaxError):
        pass

    # Fallback
    return COCO_CLASSES


# ─── Color Palette ────────────────────────────────────────────────────────────

def get_color_palette(n_classes: int = 80) -> List[Tuple[int, int, int]]:
    """Generate a maximally distinct color palette using golden-ratio hue spacing.

    Golden ratio (0.618...) ensures that consecutive class indices get
    hues that are far apart, so dog (16) and cat (15) look completely different.

    Args:
        n_classes: Number of distinct colors needed.

    Returns:
        List of (R, G, B) tuples with vivid, high-contrast colors.
    """
    golden_ratio = 0.618033988749895
    colors = []
    for i in range(n_classes):
        hue = int((i * golden_ratio * 180) % 180)  # OpenCV hue: 0-179
        sat = 200 + (i * 7) % 55   # vary saturation slightly: 200-255
        val = 200 + (i * 13) % 55  # vary brightness slightly: 200-255
        hsv = np.array([[[hue, sat, val]]], dtype=np.uint8)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
        colors.append((int(rgb[0]), int(rgb[1]), int(rgb[2])))
    return colors


# Precomputed palette
COLOR_PALETTE = get_color_palette(80)


# ─── Visualization ────────────────────────────────────────────────────────────

def draw_segmentation_results(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    masks: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    mask_alpha: float = 0.45,
) -> np.ndarray:
    """Draw segmentation masks, bounding boxes, and labels on an image.

    Args:
        image: Original image (RGB, HWC, uint8).
        boxes: Detection boxes as [N, 4] array in (x1, y1, x2, y2) format.
        scores: Confidence scores as [N] array.
        class_ids: Class indices as [N] array.
        masks: Binary masks as [N, H, W] array (same size as image), or None.
        class_names: List of class name strings. Defaults to COCO_CLASSES.
        mask_alpha: Transparency of mask overlay (0=invisible, 1=opaque).

    Returns:
        Annotated image copy (RGB, HWC, uint8).
    """
    if class_names is None:
        class_names = COCO_CLASSES

    annotated = image.copy()
    n_detections = len(boxes)

    if n_detections == 0:
        return annotated

    # Draw masks first (underneath boxes and labels)
    if masks is not None and len(masks) > 0:
        mask_overlay = annotated.copy()
        for i in range(n_detections):
            class_id = int(class_ids[i])
            color = COLOR_PALETTE[class_id % len(COLOR_PALETTE)]
            binary_mask = masks[i].astype(bool)
            mask_overlay[binary_mask] = color
        # Blend mask overlay with original
        annotated = cv2.addWeighted(annotated, 1 - mask_alpha, mask_overlay, mask_alpha, 0)

    # Draw boxes and labels
    for i in range(n_detections):
        x1, y1, x2, y2 = boxes[i].astype(int)
        class_id = int(class_ids[i])
        score = float(scores[i])
        color = COLOR_PALETTE[class_id % len(COLOR_PALETTE)]

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        # Label background
        label = f"{class_names[class_id]} {score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        # Position label above the box
        label_y1 = max(y1 - text_h - baseline - 4, 0)
        label_y2 = max(y1, text_h + baseline + 4)

        cv2.rectangle(
            annotated,
            (x1, label_y1),
            (x1 + text_w + 4, label_y2),
            color, -1, cv2.LINE_AA,
        )

        # Label text (white on colored background)
        cv2.putText(
            annotated, label,
            (x1 + 2, label_y2 - baseline - 2),
            font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )

    return annotated


def create_mask_image(
    masks: np.ndarray,
    class_ids: np.ndarray,
    image_shape: Tuple[int, int],
    class_names: Optional[List[str]] = None,
) -> np.ndarray:
    """Create a composite colored mask image with a unique color per object instance.

    Each detected object gets its own distinct color (white/pastel-tinted)
    on a black background so individual instances are clearly visible,
    even when multiple objects share the same class.

    Args:
        masks: Binary masks as [N, H, W] array.
        class_ids: Class indices as [N] array.
        image_shape: (height, width) of the target image.
        class_names: Optional class name list.

    Returns:
        Colored mask image (RGB, HWC, uint8) with black background.
    """
    h, w = image_shape[:2]
    mask_image = np.zeros((h, w, 3), dtype=np.uint8)

    if masks is None or len(masks) == 0:
        return mask_image

    # Color by class ID: same class = same color, different class = different color
    for i in range(len(masks)):
        class_id = int(class_ids[i])
        color = COLOR_PALETTE[class_id % len(COLOR_PALETTE)]
        binary_mask = masks[i].astype(bool)
        mask_image[binary_mask] = color

    return mask_image


# ─── Model Validation ─────────────────────────────────────────────────────────

def validate_models(models_dir: str) -> Dict[str, bool]:
    """Check that required ONNX model files exist.

    Args:
        models_dir: Path to the models directory.

    Returns:
        Dictionary mapping model filename to existence status.
    """
    required_models = ["yolo11n-seg.onnx", "yolo26-seg.onnx"]
    results = {}
    for model_name in required_models:
        model_path = os.path.join(models_dir, model_name)
        results[model_name] = os.path.isfile(model_path)
    return results


def get_missing_model_message(validation: Dict[str, bool]) -> Optional[str]:
    """Generate a user-friendly error message for missing models.

    Args:
        validation: Dictionary from validate_models().

    Returns:
        Error message string, or None if all models are present.
    """
    missing = [name for name, exists in validation.items() if not exists]
    if not missing:
        return None

    msg_lines = ["### ⚠️ Missing Model Files\n"]
    msg_lines.append("The following ONNX model files were not found:\n")
    for name in missing:
        msg_lines.append(f"- `models/{name}`")
    msg_lines.append("\n**To fix this:**")
    msg_lines.append("1. Place your ONNX model files in the `models/` directory.")
    msg_lines.append("2. Ensure the filenames match exactly:")
    msg_lines.append("   - `models/yolo11n-seg.onnx`")
    msg_lines.append("   - `models/yolo26-seg.onnx`")
    msg_lines.append("3. Restart the application.")
    msg_lines.append("\n⚠️ **Do not download replacement models.** "
                     "Only use the ONNX files you exported from your own `.pt` models.")

    return "\n".join(msg_lines)
