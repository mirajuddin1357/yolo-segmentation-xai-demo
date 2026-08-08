---
title: YOLO Segmentation and XAI Research Demo
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.45.1
app_file: app.py
pinned: false
license: mit
---

# YOLO Segmentation and Explainable AI (XAI) Research Demo

A research deployment application for comparing **YOLO11n-seg** and **YOLO26-seg** instance segmentation models with **Grad-CAM saliency attribution** for explainable AI inference. Built with Streamlit and ONNX Runtime for CPU-based, real-time segmentation and visual explanation.

This project is part of the **Brain Tumor Segmentation and Classification** research, demonstrating how modern YOLO architectures can be deployed for medical image analysis with full explainability through Grad-CAM heatmaps.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Application Sections](#application-sections)
- [Technical Details](#technical-details)
- [Dependencies](#dependencies)
- [License](#license)

---

## Features

- **Dual Model Comparison**: Side-by-side inference using YOLO11n-seg (manual NMS) and YOLO26-seg (end-to-end NMS)
- **Grad-CAM Saliency Attribution**: Visual explanation of model decisions through ProtoCAM heatmaps overlaid on input images
- **Instance Segmentation Masks**: Color-coded per-class mask visualization on black background
- **Model Comparison Table**: Quantitative comparison of inference speed, detection count, architecture, and Grad-CAM statistics
- **Per-Detection Details**: Tabular breakdown of each detection with class, confidence, and bounding box coordinates
- **High-Quality Downloads**: Export all results (segmentation, Grad-CAM overlay, masks, raw heatmaps) as full-resolution PNG images
- **CPU-Only Deployment**: Runs entirely on CPU via ONNX Runtime -- no GPU required
- **Configurable Settings**: Adjustable confidence threshold, Grad-CAM colormap, and overlay opacity

---

## Architecture

```
Input Image
    |
    v
Preprocessing (Letterbox + Normalize)
    |
    +---> YOLO11n-seg (ONNX) ---> Manual NMS ---> Postprocessing
    |                                                  |
    +---> YOLO26-seg  (ONNX) ---> Built-in NMS --> Postprocessing
                                                       |
                                                       v
                                              SegmentationResult
                                              (boxes, masks, scores,
                                               mask_coefficients,
                                               proto_masks)
                                                       |
                               +----------+------------+----------+
                               |          |            |          |
                               v          v            v          v
                          Annotated   Instance    Grad-CAM    Raw
                           Image      Masks      Overlay    Heatmap
```

---

## Project Structure

```
YOLO_Segmentation_Deployment_Demo/
|
|-- app.py                     # Main Streamlit application
|-- requirements.txt           # Python dependencies
|-- README.md                  # This file
|-- inspect_models.py          # Utility to inspect ONNX model metadata
|
|-- src/                       # Core inference pipeline
|   |-- __init__.py            # Package exports
|   |-- preprocessing.py       # Image preprocessing (letterbox, normalize)
|   |-- postprocessing.py      # NMS and mask decoding (YOLO11 + YOLO26)
|   |-- segmentation.py        # YOLOSegmenter inference engine
|   |-- explainability.py      # ProtoCAM / Grad-CAM attribution engine
|   |-- utils.py               # Visualization, color palette, validation
|
|-- models/                    # ONNX model files (not tracked in git)
|   |-- yolo11n-seg.onnx       # YOLOv11 Nano Segmentation model
|   |-- yolo26-seg.onnx        # YOLOv26 Segmentation model (end-to-end)
|
|-- assets/                    # Sample images for testing
|   |-- elephants.jpg          # Default sample image
|
|-- scripts/                   # Testing and validation scripts
|   |-- test_models.py         # Automated model test suite
|   |-- test_output/           # Generated test result images
|
|-- .streamlit/                # Streamlit configuration
|   |-- config.toml            # Theme and server settings
```

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Setup

1. Clone or download this repository:

```bash
git clone <repository-url>
cd YOLO_Segmentation_Deployment_Demo
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Place your ONNX model files in the `models/` directory:

```
models/yolo11n-seg.onnx
models/yolo26-seg.onnx
```

> **Important**: Use only ONNX files exported from your own trained `.pt` models. Do not download replacement models from external sources.

---

## Usage

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

### Workflow

1. Upload an image or click **Use Sample** to load the default test image
2. Adjust the **Confidence Threshold** and **Grad-CAM settings** in the sidebar
3. Click **Run Analysis** to execute both models
4. Review the 6 result sections: segmentation, Grad-CAM, masks, comparison, detections, and downloads
5. Download any result as a high-quality PNG image

### Running the Test Suite

```bash
python scripts/test_models.py
```

This validates model loading, inference output shapes, detection counts, and saves annotated result images to `scripts/test_output/`.

---

## Models

### YOLO11n-seg

| Property       | Value                           |
|----------------|---------------------------------|
| Architecture   | YOLOv11 Nano Segment            |
| Input Shape    | [1, 3, 640, 640]                |
| Output Shapes  | [1, 116, 8400], [1, 32, 160, 160] |
| NMS            | Manual (cv2.dnn.NMSBoxes)       |
| End-to-End     | No                              |
| Classes        | 80 (COCO)                       |
| File Size      | ~11.2 MB                        |

### YOLO26-seg

| Property       | Value                           |
|----------------|---------------------------------|
| Architecture   | YOLOv26 Segment (End-to-End)    |
| Input Shape    | [1, 3, 640, 640]                |
| Output Shapes  | [1, 300, 38], [1, 32, 160, 160] |
| NMS            | Built-in End-to-End NMS         |
| End-to-End     | Yes                             |
| Classes        | 80 (COCO)                       |
| File Size      | ~10.7 MB                        |

Both models output 32 prototype masks at 160x160 resolution, which are combined with per-detection mask coefficients to produce full-resolution instance segmentation masks.

---

## Application Sections

### 1. Segmentation Results

Side-by-side annotated images showing bounding boxes, class labels, confidence scores, and semi-transparent mask overlays for both models.

### 2. XAI Grad-CAM Saliency Attribution

Grad-CAM heatmap overlays and raw heatmaps for both models, highlighting the regions the model focuses on when making predictions. Uses ProtoCAM -- a linear combination of prototype mask activations -- to approximate gradient-based attribution without backpropagation (required for ONNX Runtime).

### 3. Segmentation Masks

Color-coded instance segmentation masks on black background. Same class gets the same color across both models. Different classes get visually distinct colors using golden-ratio hue spacing.

### 4. Model Comparison

Quantitative comparison table including:
- Architecture type and NMS method
- Inference time (milliseconds)
- Number of detections
- Top detection class and confidence
- Grad-CAM salient area percentage and peak activation coordinates

### 5. Per-Detection Details

Tabbed dataframes listing every detection with its class name, confidence score, and bounding box coordinates.

### 6. Download Results

Eight download buttons (four per model) for exporting:
- Segmentation result (annotated image)
- Grad-CAM overlay (heatmap blended with original image)
- Segmentation mask (class-colored masks on black background)
- Raw heatmap (standalone Grad-CAM heatmap)

All downloads are full-resolution PNG images.

---

## Technical Details

### Preprocessing Pipeline

1. **Letterboxing**: Input images are resized to 640x640 while preserving aspect ratio, with gray padding added as needed
2. **Normalization**: Pixel values are scaled from [0, 255] to [0.0, 1.0]
3. **Transposition**: Images are converted from HWC to CHW format for ONNX input
4. **Batch dimension**: A batch dimension is prepended to produce shape [1, 3, 640, 640]

### Postprocessing Pipeline

**YOLO11n-seg (Manual NMS)**:
- Raw output shape: [1, 116, 8400] (4 box coords + 80 class scores + 32 mask coefficients per anchor)
- Non-maximum suppression via `cv2.dnn.NMSBoxes`
- Mask coefficients multiplied with prototype masks and sigmoid-activated
- Masks resized and cropped to original image dimensions

**YOLO26-seg (End-to-End NMS)**:
- Raw output shape: [1, 300, 38] (4 box coords + 1 score + 1 class ID + 32 mask coefficients)
- NMS is built into the model; outputs are already filtered
- Same mask decoding pipeline as YOLO11n-seg

### Explainability (ProtoCAM)

Since ONNX Runtime does not support backpropagation, traditional Grad-CAM cannot be applied directly. Instead, the ProtoCAM method is used:

1. Extract per-detection mask coefficients from the model output
2. Linearly combine coefficients with the 32 prototype activation maps (160x160)
3. Apply sigmoid activation to produce a saliency heatmap
4. Resize and un-letterbox the heatmap to match the original image dimensions
5. Apply colormap (Turbo, Jet, Inferno, etc.) and blend with the original image

This produces visual attribution maps that highlight which spatial regions contributed most to each detection, approximating gradient-based Grad-CAM without requiring model internals.

### Color Palette

Instance segmentation masks use a golden-ratio hue spacing algorithm to ensure maximum visual separation between classes. This prevents adjacent class IDs (e.g., cat=15, dog=16) from receiving similar colors.

---

## Dependencies

| Package                 | Minimum Version | Purpose                        |
|-------------------------|-----------------|--------------------------------|
| streamlit               | 1.30.0          | Web application framework      |
| onnxruntime             | 1.16.0          | ONNX model inference engine    |
| numpy                   | 1.24.0          | Numerical computation          |
| opencv-python-headless  | 4.8.0           | Image processing and NMS       |
| Pillow                  | 10.0.0          | Image I/O and format conversion|

All packages are CPU-compatible. No CUDA or GPU dependencies are required.

---

## Deploying on Hugging Face Spaces

This application can be deployed as a free, public demo on [Hugging Face Spaces](https://huggingface.co/spaces) using the Streamlit SDK. Follow these steps:

### Step 1: Create a Hugging Face Account

1. Go to [https://huggingface.co/join](https://huggingface.co/join) and create a free account
2. Verify your email address

### Step 2: Create a New Space

1. Go to [https://huggingface.co/new-space](https://huggingface.co/new-space)
2. Fill in the details:
   - **Owner**: Your Hugging Face username
   - **Space name**: `yolo-segmentation-xai-demo` (or any name you prefer)
   - **License**: Select the appropriate license
   - **SDK**: Select **Streamlit**
   - **Hardware**: Select **CPU Basic** (free tier, 2 vCPU, 16 GB RAM)
   - **Visibility**: Public or Private
3. Click **Create Space**

### Step 3: Prepare the Repository

Your Space repository must contain the following files:

```
yolo-segmentation-xai-demo/
|-- app.py
|-- requirements.txt
|-- README.md                  # (Hugging Face will use its own metadata header)
|-- src/
|   |-- __init__.py
|   |-- preprocessing.py
|   |-- postprocessing.py
|   |-- segmentation.py
|   |-- explainability.py
|   |-- utils.py
|-- models/
|   |-- yolo11n-seg.onnx
|   |-- yolo26-seg.onnx
|-- assets/
|   |-- elephants.jpg
|-- .streamlit/
|   |-- config.toml
```

### Step 4: Add the Hugging Face Space Metadata

The `README.md` in your Space repository must start with a YAML metadata header. Create or replace the first lines of your Space's README.md with:

```yaml
---
title: YOLO Segmentation and XAI Research Demo
emoji: ""
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.45.1
app_file: app.py
pinned: false
license: mit
---
```

> **Note**: Check your installed Streamlit version with `pip show streamlit` and set `sdk_version` accordingly.

### Step 5: Clone and Push Files

**Option A: Using Git (recommended)**

```bash
# Clone your empty Space
git clone https://huggingface.co/spaces/YOUR_USERNAME/yolo-segmentation-xai-demo
cd yolo-segmentation-xai-demo

# Copy all project files into this directory
# (app.py, requirements.txt, src/, models/, assets/, .streamlit/)

# Install Git LFS for large model files
git lfs install
git lfs track "*.onnx"

# Add the .gitattributes file created by Git LFS
git add .gitattributes

# Stage all files
git add .

# Commit and push
git commit -m "Initial deployment: YOLO Segmentation and XAI Research Demo"
git push
```

**Option B: Using the Hugging Face Web Interface**

1. Go to your Space page on Hugging Face
2. Click the **Files** tab
3. Click **Add file** and then **Upload files**
4. Drag and drop all project files (maintaining the directory structure)
5. Click **Commit changes**

> **Important**: ONNX model files are large (~11 MB each). Hugging Face Spaces uses Git LFS for files over 10 MB. Make sure Git LFS is tracking `*.onnx` files before pushing.

### Step 6: Configure Git LFS for Model Files

Create a `.gitattributes` file in the repository root (if not already created by `git lfs track`):

```
*.onnx filter=lfs diff=lfs merge=lfs -text
```

This ensures the ONNX model files are stored with Git Large File Storage.

### Step 7: Verify the Deployment

1. After pushing, go to your Space URL: `https://huggingface.co/spaces/YOUR_USERNAME/yolo-segmentation-xai-demo`
2. Hugging Face will automatically build and deploy the application
3. The **Building** status will appear at the top of the page
4. Once the status changes to **Running**, your application is live
5. Test the application by uploading an image or clicking **Use Sample**

### Troubleshooting

| Issue | Solution |
|-------|----------|
| Build fails with missing module | Ensure all files in `src/` are included and `__init__.py` exists |
| Model files not found | Verify `models/` directory contains both `.onnx` files and Git LFS is tracking them |
| Out of memory error | The free CPU tier provides 16 GB RAM; both models combined use under 200 MB |
| Slow cold start | First request after inactivity takes 30-60 seconds as the Space wakes up |
| `sdk_version` mismatch | Match the version to what you tested locally: `pip show streamlit` |

### Updating the Deployment

To update the deployed application after making local changes:

```bash
cd yolo-segmentation-xai-demo
git add .
git commit -m "Update: description of changes"
git push
```

Hugging Face Spaces will automatically rebuild and redeploy within 1-2 minutes.

---

## License

This project is part of the Brain Tumor Segmentation and Classification research. Please refer to the parent repository for license information.
