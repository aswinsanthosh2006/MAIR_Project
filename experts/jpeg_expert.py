import os
import time
import cv2

from experts._swinir_runner import run_swinir_jpeg_car


def _resolve_model_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for dname in ("SwinIR", "SwinIr"):
        p = os.path.join(root, "models", dname, "model_zoo", "006_CAR_DFWB_s126w7_SwinIR-M_jpeg10.pth")
        if os.path.exists(p):
            return p
    return os.path.join("models", "SwinIR", "model_zoo", "006_CAR_DFWB_s126w7_SwinIR-M_jpeg10.pth")


def restore_jpeg(input_path):
    """
    Remove JPEG compression artifacts using in-process CUDA-cached SwinIR JPEG-CAR.
    Preserves RGB color by restoring the Y channel in YCrCb space.
    """
    start_time = time.time()
    model_path = _resolve_model_path()
    if not os.path.exists(model_path):
        print(f"[JPEG Expert] Weights not found: {model_path}")
        return None

    img = cv2.imread(input_path)
    if img is None:
        print(f"[JPEG Expert] Failed to read: {input_path}")
        return None

    try:
        out_img = run_swinir_jpeg_car(img, model_path)
    except Exception as e:
        print(f"[JPEG Expert] SwinIR inference failed: {e}")
        return None

    output_dir = os.path.join("outputs", "jpeg")
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(output_dir, f"{stem}_swinir_jpeg.png")
    cv2.imwrite(output_path, out_img)
    print(f"[JPEG Expert] {os.path.basename(input_path)} -> {output_path} ({time.time() - start_time:.2f}s)")
    return output_path
