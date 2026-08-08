"""
YOLO Image Preprocessing Module

Handles the complete preprocessing pipeline for YOLO segmentation models:
- RGB conversion
- Letterbox resizing (preserves aspect ratio with padding)
- Normalization to [0, 1]
- NCHW tensor conversion
- Tracking of transformation metadata for reverse-mapping results
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple

import cv2


@dataclass
class PreprocessResult:
    """Container for preprocessing output and transformation metadata.
    
    Attributes:
        tensor: Preprocessed image tensor in NCHW format, float32, [0,1].
        original_shape: (height, width) of the original image.
        resized_shape: (height, width) of the image after letterbox resize.
        input_size: (height, width) of the model input (e.g. 640x640).
        pad_top: Top padding in pixels added during letterbox.
        pad_left: Left padding in pixels added during letterbox.
        scale: Scale factor applied to the original image.
    """
    tensor: np.ndarray
    original_shape: Tuple[int, int]
    resized_shape: Tuple[int, int]
    input_size: Tuple[int, int]
    pad_top: int
    pad_left: int
    scale: float


def letterbox(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, int, int]:
    """Resize image with letterboxing to preserve aspect ratio.

    The image is scaled to fit within target_size, then padded with the
    specified color to reach exactly target_size dimensions.

    Args:
        image: Input image in HWC format (BGR or RGB).
        target_size: Target (height, width) for the output.
        color: Padding fill color (B, G, B) or (R, G, B).

    Returns:
        Tuple of (letterboxed_image, scale_factor, pad_top, pad_left).
    """
    img_h, img_w = image.shape[:2]
    target_h, target_w = target_size

    # Compute uniform scale factor
    scale = min(target_w / img_w, target_h / img_h)

    # Compute new dimensions after scaling
    new_w = int(round(img_w * scale))
    new_h = int(round(img_h * scale))

    # Resize the image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Compute padding to center the image
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left

    # Apply padding
    letterboxed = cv2.copyMakeBorder(
        resized,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=color,
    )

    return letterboxed, scale, pad_top, pad_left


def preprocess_image(
    image: np.ndarray,
    input_size: Tuple[int, int] = (640, 640),
) -> PreprocessResult:
    """Complete YOLO preprocessing pipeline.

    Converts an input image to a model-ready tensor with all necessary
    metadata for reverse-mapping predictions back to the original image.

    Pipeline:
        1. Convert BGR → RGB (if needed, OpenCV default is BGR).
        2. Letterbox resize to input_size.
        3. Normalize pixel values to [0, 1].
        4. Transpose HWC → CHW.
        5. Add batch dimension → NCHW.

    Args:
        image: Input image as numpy array (HWC, BGR from cv2 or RGB from PIL).
        input_size: Model input size as (height, width). Default (640, 640).

    Returns:
        PreprocessResult containing the tensor and transformation metadata.
    """
    original_h, original_w = image.shape[:2]

    # Ensure RGB format (OpenCV loads as BGR)
    if len(image.shape) == 3 and image.shape[2] == 3:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb_image = image

    # Letterbox resize
    letterboxed, scale, pad_top, pad_left = letterbox(rgb_image, input_size)

    # Normalize to [0, 1] float32
    normalized = letterboxed.astype(np.float32) / 255.0

    # Transpose HWC → CHW
    transposed = np.transpose(normalized, (2, 0, 1))

    # Add batch dimension → NCHW [1, 3, H, W]
    tensor = np.expand_dims(transposed, axis=0)

    # Ensure contiguous memory layout for ONNX Runtime
    tensor = np.ascontiguousarray(tensor)

    return PreprocessResult(
        tensor=tensor,
        original_shape=(original_h, original_w),
        resized_shape=(letterboxed.shape[0], letterboxed.shape[1]),
        input_size=input_size,
        pad_top=pad_top,
        pad_left=pad_left,
        scale=scale,
    )
