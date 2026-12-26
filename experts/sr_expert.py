import os
import time
import cv2

from experts._swinir_runner import run_swinir_real_sr_x4


def _resolve_model_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    psnr_p = os.path.join(root, "models", "phase3_weights", "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth")
    if os.path.exists(psnr_p):
        return psnr_p
    for dname in ("SwinIR", "SwinIr"):
        p = os.path.join(root, "models", dname, "model_zoo", "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth")
        if os.path.exists(p):
            return p
    return os.path.join("models", "SwinIR", "model_zoo", "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth")


def restore_sr(input_path):
    """
    Run in-process CUDA-cached SwinIR Real-SR x4 on the input image.
    """
    start_time = time.time()
    model_path = _resolve_model_path()
    if not os.path.exists(model_path):
        print(f"[SR Expert] Weights not found: {model_path}")
        return None

    img = cv2.imread(input_path)
    if img is None:
        print(f"[SR Expert] Failed to read: {input_path}")
        return None

    try:
        out_img = run_swinir_real_sr_x4(img, model_path)
    except Exception as e:
        print(f"[SR Expert] SwinIR inference failed: {e}")
        return None

    output_dir = os.path.join("outputs", "sr")
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(output_dir, f"{stem}_swinir_sr.png")
    cv2.imwrite(output_path, out_img)
    print(f"[SR Expert] {os.path.basename(input_path)} -> {output_path} ({time.time() - start_time:.2f}s)")
    return output_path
