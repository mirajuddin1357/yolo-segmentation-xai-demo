"""
YOLO Segmentation Postprocessing Module

Implements two distinct postprocessing pipelines:

1. **YOLO11n-seg** (Standard YOLO, end2end=False):
   - output0 shape: [1, 116, 8400]  →  8400 candidates × (4 bbox + 80 classes + 32 mask_coeffs)
   - Requires manual NMS via cv2.dnn.NMSBoxes

2. **YOLO26-seg** (End-to-End, end2end=True):
   - output0 shape: [1, 300, 38]  →  300 post-NMS detections × (4 bbox + 1 conf + 1 class_id + 32 mask_coeffs)
   - NMS already applied internally; only confidence filtering needed

Both share:
   - output1 shape: [1, 32, 160, 160]  →  32 prototype masks at 1/4 resolution
   - Mask computation: sigmoid(mask_coefficients @ prototypes)
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .preprocessing import PreprocessResult


@dataclass
class SegmentationResult:
    """Container for segmentation inference results.

    Attributes:
        boxes: Detected bounding boxes [N, 4] in (x1, y1, x2, y2) format,
               mapped to original image coordinates.
        scores: Confidence scores [N].
        class_ids: Class indices [N].
        masks: Binary segmentation masks [N, orig_H, orig_W], mapped to
               original image dimensions.
        n_detections: Number of detections after filtering.
        inference_time_ms: ONNX inference time in milliseconds.
    """
    boxes: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))
    scores: np.ndarray = field(default_factory=lambda: np.empty(0))
    class_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    masks: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 0)))
    n_detections: int = 0
    inference_time_ms: float = 0.0


# ─── Box Coordinate Transforms ───────────────────────────────────────────────

def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes from center-format (cx, cy, w, h) to corner-format (x1, y1, x2, y2).

    Args:
        boxes: Array of shape [N, 4] with (cx, cy, w, h).

    Returns:
        Array of shape [N, 4] with (x1, y1, x2, y2).
    """
    xyxy = np.zeros_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
    return xyxy


def scale_boxes_to_original(
    boxes: np.ndarray,
    preprocess_info: PreprocessResult,
) -> np.ndarray:
    """Map bounding boxes from model input space (640×640 letterboxed) back to
    original image coordinates.

    Args:
        boxes: [N, 4] boxes in (x1, y1, x2, y2) format in model input space.
        preprocess_info: Preprocessing metadata with padding and scale info.

    Returns:
        [N, 4] boxes in original image coordinates, clipped to image bounds.
    """
    if len(boxes) == 0:
        return boxes

    scaled = boxes.copy()

    # Remove letterbox padding
    scaled[:, 0] -= preprocess_info.pad_left
    scaled[:, 1] -= preprocess_info.pad_top
    scaled[:, 2] -= preprocess_info.pad_left
    scaled[:, 3] -= preprocess_info.pad_top

    # Reverse the scale
    scaled /= preprocess_info.scale

    # Clip to original image bounds
    orig_h, orig_w = preprocess_info.original_shape
    scaled[:, 0] = np.clip(scaled[:, 0], 0, orig_w)
    scaled[:, 1] = np.clip(scaled[:, 1], 0, orig_h)
    scaled[:, 2] = np.clip(scaled[:, 2], 0, orig_w)
    scaled[:, 3] = np.clip(scaled[:, 3], 0, orig_h)

    return scaled


# ─── Mask Generation (Shared) ────────────────────────────────────────────────

def generate_masks(
    mask_coefficients: np.ndarray,
    proto_masks: np.ndarray,
    boxes_model_space: np.ndarray,
    preprocess_info: PreprocessResult,
    mask_threshold: float = 0.5,
) -> np.ndarray:
    """Generate per-detection binary segmentation masks from prototype masks.

    Process:
        1. Compute raw masks: mask_coefficients @ prototypes  →  [N, 160, 160]
        2. Apply sigmoid activation.
        3. Crop each mask to its bounding box region (in proto-mask coordinates).
        4. Resize to original image dimensions.
        5. Threshold to binary.

    Args:
        mask_coefficients: [N, 32] mask coefficients per detection.
        proto_masks: [32, 160, 160] prototype masks from model output1.
        boxes_model_space: [N, 4] boxes in model input space (x1, y1, x2, y2).
        preprocess_info: Preprocessing metadata.
        mask_threshold: Threshold for binarizing sigmoid output.

    Returns:
        [N, orig_H, orig_W] binary mask array (uint8, values 0 or 1).
    """
    n_detections = len(mask_coefficients)
    orig_h, orig_w = preprocess_info.original_shape

    if n_detections == 0:
        return np.empty((0, orig_h, orig_w), dtype=np.uint8)

    proto_h, proto_w = proto_masks.shape[1], proto_masks.shape[2]
    input_h, input_w = preprocess_info.input_size

    # Flatten prototypes: [32, 160, 160] → [32, 160*160]
    protos_flat = proto_masks.reshape(proto_masks.shape[0], -1)

    # Compute raw masks: [N, 32] @ [32, 25600] → [N, 25600] → [N, 160, 160]
    raw_masks = (mask_coefficients @ protos_flat).reshape(n_detections, proto_h, proto_w)

    # Sigmoid activation
    raw_masks = 1.0 / (1.0 + np.exp(-np.clip(raw_masks, -50, 50)))

    # Scale factor from model input to proto-mask resolution
    scale_x = proto_w / input_w
    scale_y = proto_h / input_h

    # Generate binary masks at original image resolution
    final_masks = np.zeros((n_detections, orig_h, orig_w), dtype=np.uint8)

    for i in range(n_detections):
        mask = raw_masks[i]

        # Crop mask to bounding box region in proto-mask coordinates
        # This improves mask quality by removing noise outside the box
        bx1 = int(max(0, boxes_model_space[i, 0] * scale_x))
        by1 = int(max(0, boxes_model_space[i, 1] * scale_y))
        bx2 = int(min(proto_w, boxes_model_space[i, 2] * scale_x))
        by2 = int(min(proto_h, boxes_model_space[i, 3] * scale_y))

        # Zero out regions outside the bounding box
        cropped_mask = np.zeros_like(mask)
        if by2 > by1 and bx2 > bx1:
            cropped_mask[by1:by2, bx1:bx2] = mask[by1:by2, bx1:bx2]
        else:
            cropped_mask = mask

        # Remove letterbox padding region from the mask
        # Compute the valid region in proto-mask space
        pad_top_proto = int(preprocess_info.pad_top * scale_y)
        pad_left_proto = int(preprocess_info.pad_left * scale_x)
        valid_h_proto = int((input_h - 2 * preprocess_info.pad_top) * scale_y)
        valid_w_proto = int((input_w - 2 * preprocess_info.pad_left) * scale_x)

        # Extract the valid (non-padded) region
        valid_y1 = max(0, pad_top_proto)
        valid_x1 = max(0, pad_left_proto)
        valid_y2 = min(proto_h, valid_y1 + valid_h_proto)
        valid_x2 = min(proto_w, valid_x1 + valid_w_proto)

        valid_mask = cropped_mask[valid_y1:valid_y2, valid_x1:valid_x2]

        if valid_mask.size == 0:
            continue

        # Resize to original image dimensions
        resized_mask = cv2.resize(
            valid_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )

        # Binarize
        final_masks[i] = (resized_mask > mask_threshold).astype(np.uint8)

    return final_masks


# ─── YOLO11n Postprocessing (Standard, Manual NMS) ───────────────────────────

def postprocess_yolo11_seg(
    output0: np.ndarray,
    output1: np.ndarray,
    preprocess_info: PreprocessResult,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_detections: int = 300,
) -> SegmentationResult:
    """Postprocess YOLO11n-seg model outputs.

    output0 layout: [1, 116, 8400]
        116 = 4 (cx, cy, w, h) + 80 (class scores) + 32 (mask coefficients)
        8400 = total candidate anchors across all scales

    output1 layout: [1, 32, 160, 160]
        32 prototype masks at quarter resolution

    This model does NOT have built-in NMS, so we apply it manually.

    Args:
        output0: Raw detection output [1, 116, 8400].
        output1: Prototype masks [1, 32, 160, 160].
        preprocess_info: Preprocessing metadata for coordinate mapping.
        conf_threshold: Minimum confidence to keep a detection.
        iou_threshold: IoU threshold for NMS.
        max_detections: Maximum detections to return.

    Returns:
        SegmentationResult with boxes, scores, class_ids, and masks in
        original image coordinates.
    """
    # Squeeze batch dimension and transpose: [116, 8400] → [8400, 116]
    predictions = output0[0].T  # [8400, 116]
    proto_masks = output1[0]    # [32, 160, 160]

    n_candidates = predictions.shape[0]

    # Split components
    boxes_xywh = predictions[:, :4]          # [8400, 4] - center_x, center_y, width, height
    class_scores = predictions[:, 4:84]      # [8400, 80] - per-class confidence
    mask_coeffs = predictions[:, 84:116]     # [8400, 32] - mask coefficients

    # Determine best class and confidence for each candidate
    max_scores = np.max(class_scores, axis=1)  # [8400]
    class_ids = np.argmax(class_scores, axis=1)  # [8400]

    # Filter by confidence threshold
    keep_mask = max_scores > conf_threshold
    if not np.any(keep_mask):
        return SegmentationResult()

    filtered_boxes_xywh = boxes_xywh[keep_mask]
    filtered_scores = max_scores[keep_mask]
    filtered_class_ids = class_ids[keep_mask]
    filtered_mask_coeffs = mask_coeffs[keep_mask]

    # Convert boxes to xyxy format for NMS
    filtered_boxes_xyxy = xywh_to_xyxy(filtered_boxes_xywh)

    # Apply NMS using OpenCV
    # cv2.dnn.NMSBoxes expects boxes as list of [x, y, w, h]
    boxes_for_nms = []
    for b in filtered_boxes_xywh:
        x = float(b[0] - b[2] / 2)
        y = float(b[1] - b[3] / 2)
        w = float(b[2])
        h = float(b[3])
        boxes_for_nms.append([x, y, w, h])

    nms_indices = cv2.dnn.NMSBoxes(
        boxes_for_nms,
        filtered_scores.tolist(),
        conf_threshold,
        iou_threshold,
    )

    if len(nms_indices) == 0:
        return SegmentationResult()

    # Flatten indices (OpenCV may return nested array)
    if isinstance(nms_indices, np.ndarray):
        nms_indices = nms_indices.flatten()
    else:
        nms_indices = [i for i in nms_indices]

    # Limit to max detections
    nms_indices = nms_indices[:max_detections]

    # Gather NMS survivors
    final_boxes_model = filtered_boxes_xyxy[nms_indices]
    final_scores = filtered_scores[nms_indices]
    final_class_ids = filtered_class_ids[nms_indices]
    final_mask_coeffs = filtered_mask_coeffs[nms_indices]

    # Scale boxes to original image coordinates
    final_boxes = scale_boxes_to_original(final_boxes_model, preprocess_info)

    # Generate segmentation masks
    final_masks = generate_masks(
        final_mask_coeffs, proto_masks, final_boxes_model, preprocess_info
    )

    return SegmentationResult(
        boxes=final_boxes,
        scores=final_scores,
        class_ids=final_class_ids.astype(int),
        masks=final_masks,
        n_detections=len(final_scores),
    )


# ─── YOLO26 Postprocessing (End-to-End, Built-in NMS) ────────────────────────

def postprocess_yolo26_seg(
    output0: np.ndarray,
    output1: np.ndarray,
    preprocess_info: PreprocessResult,
    conf_threshold: float = 0.25,
    **kwargs,
) -> SegmentationResult:
    """Postprocess YOLO26-seg model outputs.

    output0 layout: [1, 300, 38]
        300 = maximum post-NMS detections
        38 = 4 (x1, y1, x2, y2) + 1 (confidence) + 1 (class_id) + 32 (mask coefficients)

    output1 layout: [1, 32, 160, 160]
        32 prototype masks at quarter resolution

    This model HAS built-in end-to-end NMS. No manual NMS is needed.
    We only filter by confidence threshold.

    Args:
        output0: Detection output [1, 300, 38].
        output1: Prototype masks [1, 32, 160, 160].
        preprocess_info: Preprocessing metadata for coordinate mapping.
        conf_threshold: Minimum confidence to keep a detection.
        **kwargs: Absorbs unused parameters (e.g., iou_threshold).

    Returns:
        SegmentationResult with boxes, scores, class_ids, and masks in
        original image coordinates.
    """
    # Squeeze batch dimension: [300, 38]
    predictions = output0[0]
    proto_masks = output1[0]  # [32, 160, 160]

    # Split components
    boxes_raw = predictions[:, :4]       # [300, 4] - x1, y1, x2, y2 in model input space
    confidences = predictions[:, 4]      # [300] - confidence score
    class_ids_raw = predictions[:, 5]    # [300] - class index (float)
    mask_coeffs = predictions[:, 6:38]   # [300, 32] - mask coefficients

    # Filter by confidence threshold
    keep_mask = confidences > conf_threshold
    if not np.any(keep_mask):
        return SegmentationResult()

    filtered_boxes = boxes_raw[keep_mask]
    filtered_scores = confidences[keep_mask]
    filtered_class_ids = class_ids_raw[keep_mask].astype(int)
    filtered_mask_coeffs = mask_coeffs[keep_mask]

    # Scale boxes to original image coordinates
    final_boxes = scale_boxes_to_original(filtered_boxes, preprocess_info)

    # Generate segmentation masks (use boxes in model space for proto-mask cropping)
    final_masks = generate_masks(
        filtered_mask_coeffs, proto_masks, filtered_boxes, preprocess_info
    )

    return SegmentationResult(
        boxes=final_boxes,
        scores=filtered_scores,
        class_ids=filtered_class_ids,
        masks=final_masks,
        n_detections=len(filtered_scores),
    )
