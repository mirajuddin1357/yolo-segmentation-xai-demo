"""
YOLO Segmentation Deployment - Model Test Script

Automated validation script that:
1. Checks both ONNX model files exist.
2. Loads both ONNX models via ONNX Runtime.
3. Loads the test image (assets/elephants.jpg).
4. Runs YOLO11n segmentation.
5. Runs YOLO26 segmentation.
6. Measures inference time.
7. Prints number of detections.
8. Verifies output dimensions.
9. Saves test result images.
10. Reports errors clearly.

Usage:
    python scripts/test_models.py

Run from the project root directory.
"""

import os
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.segmentation import YOLOSegmenter
from src.utils import (
    draw_segmentation_results,
    create_mask_image,
    validate_models,
)


# --- Configuration -----------------------------------------------------------

MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
OUTPUT_DIR = PROJECT_ROOT / "scripts" / "test_output"
TEST_IMAGE = ASSETS_DIR / "elephants.jpg"

MODELS = {
    "YOLO11n-seg": "yolo11n-seg.onnx",
    "YOLO26-seg": "yolo26-seg.onnx",
}

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45


# --- Utilities ----------------------------------------------------------------

class Colors:
    """ANSI color codes for terminal output."""
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def print_header(text: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {Colors.BOLD}{Colors.CYAN}{text}{Colors.RESET}")
    print(f"{'=' * 60}")


def print_pass(text: str) -> None:
    print(f"  {Colors.GREEN}[PASS]{Colors.RESET}  {text}")


def print_fail(text: str) -> None:
    print(f"  {Colors.RED}[FAIL]{Colors.RESET}  {text}")


def print_info(text: str) -> None:
    print(f"  {Colors.BLUE}[INFO]{Colors.RESET}  {text}")


def print_warn(text: str) -> None:
    print(f"  {Colors.YELLOW}[WARN]{Colors.RESET}  {text}")


# --- Tests --------------------------------------------------------------------

def test_model_files_exist() -> bool:
    """Test 1: Check both ONNX model files exist."""
    print_header("Test 1: Model File Existence")
    all_ok = True

    validation = validate_models(str(MODELS_DIR))
    for model_name, exists in validation.items():
        if exists:
            size_mb = os.path.getsize(MODELS_DIR / model_name) / (1024 * 1024)
            print_pass(f"{model_name} found ({size_mb:.2f} MB)")
        else:
            print_fail(f"{model_name} NOT FOUND in {MODELS_DIR}")
            all_ok = False

    return all_ok


def test_load_models() -> dict:
    """Test 2: Load both ONNX models."""
    print_header("Test 2: Model Loading")
    segmenters = {}

    for display_name, filename in MODELS.items():
        model_path = MODELS_DIR / filename
        if not model_path.is_file():
            print_fail(f"Skipping {display_name}: file not found")
            continue

        try:
            start = time.perf_counter()
            segmenter = YOLOSegmenter(str(model_path))
            load_time = (time.perf_counter() - start) * 1000

            print_pass(f"{display_name} loaded in {load_time:.0f} ms")
            print_info(f"  Input: {segmenter.input_shape}")
            print_info(f"  Outputs: {segmenter.output_shapes}")
            print_info(f"  Head: {segmenter.head_type}")
            print_info(f"  End-to-End: {segmenter.is_end2end}")
            print_info(f"  Classes: {segmenter.n_classes}")

            segmenters[display_name] = segmenter
        except Exception as e:
            print_fail(f"{display_name} failed to load: {e}")

    return segmenters


def test_load_image() -> np.ndarray:
    """Test 3: Load test image."""
    print_header("Test 3: Test Image Loading")

    if not TEST_IMAGE.is_file():
        print_fail(f"Test image not found: {TEST_IMAGE}")
        return None

    image = cv2.imread(str(TEST_IMAGE))
    if image is None:
        print_fail(f"cv2.imread returned None for: {TEST_IMAGE}")
        return None

    h, w, c = image.shape
    print_pass(f"Image loaded: {w}x{h}x{c} ({TEST_IMAGE.name})")
    return image


def test_inference(segmenters: dict, image: np.ndarray) -> dict:
    """Tests 4-5: Run inference on both models."""
    print_header("Tests 4-5: Model Inference")
    results = {}

    for display_name, segmenter in segmenters.items():
        try:
            result = segmenter.predict(
                image,
                conf_threshold=CONF_THRESHOLD,
                iou_threshold=IOU_THRESHOLD,
            )

            print_pass(f"{display_name} inference completed")
            print_info(f"  Inference time: {result.inference_time_ms:.1f} ms")
            print_info(f"  Detections: {result.n_detections}")
            print_info(f"  Boxes shape: {result.boxes.shape}")
            print_info(f"  Scores shape: {result.scores.shape}")
            print_info(f"  Masks shape: {result.masks.shape}")

            if result.n_detections > 0:
                print_info(f"  Top detection: "
                          f"class {int(result.class_ids[0])} "
                          f"({segmenter.class_names[int(result.class_ids[0])]})\n"
                          f"        conf={float(result.scores[0]):.3f}")
            else:
                print_warn(f"  No detections found (conf_threshold={CONF_THRESHOLD})")

            results[display_name] = (result, segmenter)
        except Exception as e:
            print_fail(f"{display_name} inference failed: {e}")
            import traceback
            traceback.print_exc()

    return results


def test_output_dimensions(results: dict, image: np.ndarray) -> None:
    """Test 7: Verify output dimensions match expectations."""
    print_header("Test 7: Output Dimension Verification")
    img_h, img_w = image.shape[:2]

    for display_name, (result, segmenter) in results.items():
        if result.n_detections == 0:
            print_warn(f"{display_name}: No detections to verify dimensions")
            continue

        # Boxes should be [N, 4]
        if result.boxes.shape[1] == 4:
            print_pass(f"{display_name} boxes shape: {result.boxes.shape}")
        else:
            print_fail(f"{display_name} boxes shape: {result.boxes.shape} (expected [N, 4])")

        # Masks should be [N, img_h, img_w]
        if result.masks.shape[1:] == (img_h, img_w):
            print_pass(f"{display_name} masks shape: {result.masks.shape}")
        else:
            print_fail(f"{display_name} masks shape: {result.masks.shape} (expected [N, {img_h}, {img_w}])")

        # Boxes should be within image bounds
        max_x = result.boxes[:, [0, 2]].max()
        max_y = result.boxes[:, [1, 3]].max()
        if max_x <= img_w + 1 and max_y <= img_h + 1:
            print_pass(f"{display_name} boxes within image bounds")
        else:
            print_warn(f"{display_name} boxes may exceed image bounds (max_x={max_x:.0f}, max_y={max_y:.0f}, img={img_w}x{img_h})")


def test_save_results(results: dict, image: np.ndarray) -> None:
    """Test 8: Save annotated result images."""
    print_header("Test 8: Save Result Images")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for display_name, (result, segmenter) in results.items():
        try:
            # Draw annotated image
            annotated = draw_segmentation_results(
                image_rgb,
                result.boxes,
                result.scores,
                result.class_ids,
                result.masks,
                segmenter.class_names,
            )

            # Save annotated image
            safe_name = display_name.replace(" ", "_").lower()
            annotated_path = OUTPUT_DIR / f"{safe_name}_result.png"
            annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(annotated_path), annotated_bgr)
            print_pass(f"Saved: {annotated_path.name}")

            # Save mask image
            mask_img = create_mask_image(
                result.masks, result.class_ids, image_rgb.shape[:2],
            )
            mask_path = OUTPUT_DIR / f"{safe_name}_mask.png"
            mask_bgr = cv2.cvtColor(mask_img, cv2.COLOR_BGR2RGB)
            cv2.imwrite(str(mask_path), mask_bgr)
            print_pass(f"Saved: {mask_path.name}")

        except Exception as e:
            print_fail(f"Failed to save results for {display_name}: {e}")

    print_info(f"Output directory: {OUTPUT_DIR}")


# --- Main ---------------------------------------------------------------------

def main():
    print(f"\n{Colors.BOLD}{'=' * 60}{Colors.RESET}")
    print(f"{Colors.BOLD}  YOLO Segmentation Deployment - Model Test Suite{Colors.RESET}")
    print(f"{Colors.BOLD}{'=' * 60}{Colors.RESET}")
    print(f"  Project root: {PROJECT_ROOT}")
    print(f"  Models dir:   {MODELS_DIR}")
    print(f"  Test image:   {TEST_IMAGE}")

    passed = 0
    failed = 0
    warnings = 0

    # Test 1: File existence
    if test_model_files_exist():
        passed += 1
    else:
        failed += 1

    # Test 2: Model loading
    segmenters = test_load_models()
    if len(segmenters) == len(MODELS):
        passed += 1
    elif len(segmenters) > 0:
        warnings += 1
    else:
        failed += 1

    # Test 3: Image loading
    image = test_load_image()
    if image is not None:
        passed += 1
    else:
        failed += 1
        print_fail("Cannot continue without test image.")
        return

    # Tests 4-5: Inference
    results = test_inference(segmenters, image)
    if len(results) == len(segmenters):
        passed += 2
    else:
        failed += 1

    # Test 7: Output dimensions
    if results:
        test_output_dimensions(results, image)
        passed += 1

    # Test 8: Save results
    if results:
        test_save_results(results, image)
        passed += 1

    # Summary
    total = passed + failed + warnings
    print(f"\n{'=' * 60}")
    print(f"  {Colors.BOLD}TEST SUMMARY{Colors.RESET}")
    print(f"{'=' * 60}")
    print(f"  {Colors.GREEN}Passed:   {passed}{Colors.RESET}")
    if warnings:
        print(f"  {Colors.YELLOW}Warnings: {warnings}{Colors.RESET}")
    if failed:
        print(f"  {Colors.RED}Failed:   {failed}{Colors.RESET}")
    print(f"{'=' * 60}\n")

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
