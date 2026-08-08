"""
YOLO Segmentation Engine Module

Provides the YOLOSegmenter class that orchestrates the complete inference pipeline:
    Image → Preprocess → ONNX Runtime → Postprocess → SegmentationResult

Automatically detects the model type (YOLO11n vs YOLO26) from ONNX metadata
and routes to the correct postprocessing path.

Designed for Streamlit caching: create once with @st.cache_resource,
reuse across inference calls.
"""

import ast
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from .preprocessing import preprocess_image, PreprocessResult
from .postprocessing import (
    postprocess_yolo11_seg,
    postprocess_yolo26_seg,
    SegmentationResult,
)
from .utils import parse_class_names_from_metadata, COCO_CLASSES


class YOLOSegmenter:
    """ONNX-based YOLO segmentation inference engine.

    This class encapsulates a single ONNX model and provides a clean
    predict() interface. It auto-detects the model variant from ONNX
    metadata and uses the correct postprocessing pipeline.

    Attributes:
        model_path: Path to the ONNX model file.
        model_name: Human-readable model name.
        session: ONNX Runtime InferenceSession.
        input_name: Name of the model's input tensor.
        input_shape: Shape of the model's input tensor.
        is_end2end: Whether the model has built-in NMS.
        head_type: Model head type string (e.g., 'Segment', 'Segment26').
        class_names: List of class name strings.
        n_classes: Number of classes the model was trained on.

    Example:
        >>> segmenter = YOLOSegmenter("models/yolo11n-seg.onnx")
        >>> result = segmenter.predict(image, conf_threshold=0.25)
        >>> print(f"Found {result.n_detections} objects")
    """

    def __init__(self, model_path: str) -> None:
        """Initialize the segmenter with an ONNX model.

        Args:
            model_path: Absolute or relative path to the .onnx file.

        Raises:
            FileNotFoundError: If the model file doesn't exist.
            RuntimeError: If ONNX Runtime fails to load the model.
        """
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"ONNX model not found: {model_path}\n"
                f"Please place the model file in the models/ directory."
            )

        self.model_path = model_path
        self.model_name = os.path.basename(model_path).replace(".onnx", "")

        # Create ONNX Runtime session (CPU only for deployment compatibility)
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )

        # Extract input metadata
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.input_shape = input_meta.shape  # e.g., [1, 3, 640, 640]

        # Determine input size (height, width)
        self.input_size: Tuple[int, int] = (
            int(self.input_shape[2]),
            int(self.input_shape[3]),
        )

        # Extract output metadata for logging
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.output_shapes = [o.shape for o in self.session.get_outputs()]

        # Parse ONNX custom metadata
        meta = self.session.get_modelmeta()
        custom = meta.custom_metadata_map

        # Detect model variant
        self.is_end2end = custom.get("end2end", "False").lower() == "true"
        self.head_type = custom.get("head", "Segment")

        # Parse class names from metadata
        names_str = custom.get("names", "")
        if names_str:
            self.class_names = parse_class_names_from_metadata(names_str)
        else:
            self.class_names = COCO_CLASSES
        self.n_classes = len(self.class_names)

        # Store stride for reference
        self.stride = int(custom.get("stride", "32"))

    def predict(
        self,
        image: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> SegmentationResult:
        """Run complete segmentation inference on an image.

        Pipeline: preprocess → ONNX forward pass → postprocess

        Args:
            image: Input image as numpy array (HWC, BGR or RGB, uint8).
            conf_threshold: Minimum confidence score to keep detections.
            iou_threshold: IoU threshold for NMS (only used by non-end2end models).

        Returns:
            SegmentationResult with detections mapped to original image coordinates.
        """
        # Step 1: Preprocess
        prep = preprocess_image(image, self.input_size)

        # Step 2: ONNX Runtime inference (timed)
        start_time = time.perf_counter()
        outputs = self.session.run(
            self.output_names,
            {self.input_name: prep.tensor},
        )
        inference_time_ms = (time.perf_counter() - start_time) * 1000

        output0 = outputs[0]  # Detection outputs
        output1 = outputs[1]  # Prototype masks

        # Step 3: Postprocess (route based on model type)
        if self.is_end2end:
            # YOLO26: end-to-end with built-in NMS
            result = postprocess_yolo26_seg(
                output0, output1, prep,
                conf_threshold=conf_threshold,
            )
        else:
            # YOLO11n: standard, needs manual NMS
            result = postprocess_yolo11_seg(
                output0, output1, prep,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )

        result.inference_time_ms = inference_time_ms
        return result

    def get_model_info(self) -> dict:
        """Return a dictionary of model metadata for display.

        Returns:
            Dictionary with model name, type, input/output shapes, etc.
        """
        return {
            "Model Name": self.model_name,
            "Head Type": self.head_type,
            "End-to-End NMS": self.is_end2end,
            "Input Shape": str(self.input_shape),
            "Output Shapes": [str(s) for s in self.output_shapes],
            "Number of Classes": self.n_classes,
            "Stride": self.stride,
            "ONNX Provider": "CPUExecutionProvider",
        }

    def __repr__(self) -> str:
        return (
            f"YOLOSegmenter(model='{self.model_name}', "
            f"head='{self.head_type}', "
            f"end2end={self.is_end2end}, "
            f"classes={self.n_classes})"
        )
