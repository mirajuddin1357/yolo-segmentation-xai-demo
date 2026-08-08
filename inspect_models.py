"""Inspect ONNX model input/output metadata for both models."""
import onnxruntime as ort
import os

models_dir = os.path.join(os.path.dirname(__file__), "models")

for model_name in ["yolo11n-seg.onnx", "yolo26-seg.onnx"]:
    model_path = os.path.join(models_dir, model_name)
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"File size: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
    print(f"{'='*60}")
    
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    
    print("\n--- INPUTS ---")
    for inp in session.get_inputs():
        print(f"  Name: {inp.name}")
        print(f"  Shape: {inp.shape}")
        print(f"  Type: {inp.type}")
    
    print("\n--- OUTPUTS ---")
    for out in session.get_outputs():
        print(f"  Name: {out.name}")
        print(f"  Shape: {out.shape}")
        print(f"  Type: {out.type}")
    
    # Get model metadata
    meta = session.get_modelmeta()
    print(f"\n--- METADATA ---")
    print(f"  Description: {meta.description}")
    print(f"  Domain: {meta.domain}")
    print(f"  Graph name: {meta.graph_name}")
    print(f"  Producer: {meta.producer_name}")
    print(f"  Version: {meta.version}")
    if meta.custom_metadata_map:
        print(f"  Custom metadata:")
        for k, v in meta.custom_metadata_map.items():
            print(f"    {k}: {v[:200] if len(v) > 200 else v}")
