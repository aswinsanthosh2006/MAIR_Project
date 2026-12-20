"""
Generate MiO100 Multi-Degradation Benchmark (Groups A, B, C)
=============================================================
Faithful deterministic reproduction of the exact 16 mixed-degradation
combinations defined in `Kaiwen-Zhu/AgenticIR/dataset/degradations.txt`
and used in MAIR (Jiang et al., arXiv:2503.09403, IJCV 2026):

  Group A (8 two-degradation combos):
    - rain + haze
    - motion blur + low resolution
    - dark + noise
    - defocus blur + jpeg compression artifact
    - noise + jpeg compression artifact
    - rain + low resolution
    - motion blur + dark
    - defocus blur + haze

  Group B (4 two-degradation combos):
    - motion blur + jpeg compression artifact
    - haze + noise
    - defocus blur + low resolution
    - rain + dark

  Group C (4 three-degradation combos):
    - haze + motion blur + low resolution
    - rain + noise + low resolution
    - dark + defocus blur + jpeg compression artifact
    - motion blur + defocus blur + noise

Uses depth maps from `depth/` when available (`predict_depth.mat`), otherwise
falls back to a smooth deterministic gradient depth proxy.
"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat


GROUPS = {
    "A": [
        ["rain", "haze"],
        ["motion blur", "low resolution"],
        ["dark", "noise"],
        ["defocus blur", "jpeg compression artifact"],
        ["noise", "jpeg compression artifact"],
        ["rain", "low resolution"],
        ["motion blur", "dark"],
        ["defocus blur", "haze"],
    ],
    "B": [
        ["motion blur", "jpeg compression artifact"],
        ["haze", "noise"],
        ["defocus blur", "low resolution"],
        ["rain", "dark"],
    ],
    "C": [
        ["haze", "motion blur", "low resolution"],
        ["rain", "noise", "low resolution"],
        ["dark", "defocus blur", "jpeg compression artifact"],
        ["motion blur", "defocus blur", "noise"],
    ],
}


def lr(img: np.ndarray, scale: float = 0.25, keep_size: bool = False) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(
        img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_CUBIC,
    )
    if keep_size:
        small = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return small


def add_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img_f = img.astype(np.float32) / 255.0
    if rng.choice(["Gaussian", "Poisson"]) == "Gaussian":
        sigma = float(rng.uniform(20.0, 50.0)) / 255.0
        out = img_f + rng.normal(0.0, sigma, img_f.shape).astype(np.float32)
    else:
        scale = float(rng.uniform(1.0, 3.0))
        vals = max(2.0, 255.0 / scale)
        out = rng.poisson(np.clip(img_f, 0.0, 1.0) * vals).astype(np.float32) / vals
    return np.clip(out * 255.0, 0, 255).round().astype(np.uint8)


def add_jpeg_comp_artifacts(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    qf = int(rng.integers(10, 30))
    _, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), qf])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def darken(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mode = rng.choice(["constant shift", "gamma correction", "linear mapping"])
    if mode == "constant shift":
        shift = int(rng.integers(30, 50))
        v = np.clip(v.astype(np.int16) - shift, 0, 255).astype(np.uint8)
    elif mode == "gamma correction":
        gamma = float(rng.uniform(0.5, 0.7))
        v = np.clip(((v.astype(np.float32) / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255).round().astype(np.uint8)
    else:
        dst_max = float(rng.integers(100, 150))
        vmin, vmax = float(v.min()), float(v.max())
        denom = max(1.0, vmax - vmin)
        v = np.clip((v.astype(np.float32) - vmin) / denom * dst_max, 0, 255).round().astype(np.uint8)
    return cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR)


def add_haze(img: np.ndarray, idx: str, depth_dir: Path | None, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    d = None
    if depth_dir is not None:
        mat_path = depth_dir / idx / "predict_depth.mat"
        if not mat_path.exists():
            mat_path = depth_dir / f"{idx}.mat"
        if mat_path.exists():
            try:
                raw = loadmat(str(mat_path))
                d = raw.get("data_obj")
                if d is not None:
                    d = cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            except Exception:
                d = None
    if d is None:
        # Smooth vertical depth gradient proxy when depth map is absent
        d = np.tile(np.linspace(1.0, 0.25, h, dtype=np.float32)[:, None], (1, w))
    d = d / max(1e-6, float(d.max()))
    A = float(rng.uniform(0.7, 1.0))
    beta = float(rng.uniform(0.6, 1.8))
    t = np.exp(-beta * d)[..., None]
    out = img.astype(np.float32) * t + A * 255.0 * (1.0 - t)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def add_motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    severity = int(rng.integers(0, 3))
    radius, sigma = [(10, 3), (15, 5), (15, 8)][severity]
    angle = float(rng.uniform(-90.0, 90.0))
    width = radius * 2 + 1
    k = np.exp(-np.arange(width) ** 2 / (2.0 * sigma ** 2)) / (math.sqrt(2.0 * math.pi) * sigma)
    k /= k.sum()
    point = (width * math.sin(math.radians(angle)), width * math.cos(math.radians(angle)))
    hypot = max(1e-6, math.hypot(point[0], point[1]))

    img_f = img.astype(np.float32)
    blurred = np.zeros_like(img_f)
    for i in range(width):
        dy = -math.ceil(((i * point[0]) / hypot) - 0.5)
        dx = -math.ceil(((i * point[1]) / hypot) - 0.5)
        if abs(dy) >= img.shape[0] or abs(dx) >= img.shape[1]:
            break
        shifted = img_f
        if dx < 0:
            shifted = np.roll(shifted, img.shape[1] + dx, axis=1)
            shifted[:, dx:] = shifted[:, dx - 1:dx]
        elif dx > 0:
            shifted = np.roll(shifted, dx, axis=1)
            shifted[:, :dx] = shifted[:, dx:dx + 1]
        if dy < 0:
            shifted = np.roll(shifted, img.shape[0] + dy, axis=0)
            shifted[dy:, :] = shifted[dy - 1:dy, :]
        elif dy > 0:
            shifted = np.roll(shifted, dy, axis=0)
            shifted[:dy, :] = shifted[dy:dy + 1, :]
        blurred += float(k[i]) * shifted
    return np.clip(blurred, 0, 255).round().astype(np.uint8)


def add_defocus_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    severity = int(rng.integers(0, 3))
    radius, alias_blur = [(3, 0.1), (4, 0.5), (6, 0.5)][severity]
    L = np.arange(-8, 9)
    X, Y = np.meshgrid(L, L)
    disk = ((X ** 2 + Y ** 2) <= radius ** 2).astype(np.float32)
    disk /= max(1e-6, disk.sum())
    kernel = cv2.GaussianBlur(disk, (3, 3), sigmaX=alias_blur)
    return np.clip(cv2.filter2D(img.astype(np.float32), -1, kernel), 0, 255).round().astype(np.uint8)


def add_rain(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    w_k = 3
    length = int(rng.integers(20, 40))
    angle = int(rng.integers(-30, 30))
    value = int(rng.integers(50, 100))
    noise = rng.uniform(0.0, 256.0, img.shape[:2]).astype(np.float32)
    noise[noise < (256.0 - value * 0.01)] = 0.0
    k_init = np.array([[0, 0.1, 0], [0.1, 8, 0.1], [0, 0.1, 0]], dtype=np.float32)
    noise = cv2.filter2D(noise, -1, k_init)
    trans = cv2.getRotationMatrix2D((length / 2, length / 2), angle - 45, 1.0 - length / 100.0)
    k = cv2.warpAffine(np.diag(np.ones(length, dtype=np.float32)), trans, (length, length))
    k = cv2.GaussianBlur(k, (w_k, w_k), 0)
    blurred = cv2.filter2D(noise, -1, k)
    cv2.normalize(blurred, blurred, 0, 255, cv2.NORM_MINMAX)
    rain = np.repeat(blurred.astype(np.uint8)[..., None], 3, axis=2)
    return np.clip(img.astype(np.float32) + rain.astype(np.float32), 0, 255).round().astype(np.uint8)


def apply_degradation(img, name, idx, depth_dir, rng):
    if name == "low resolution":
        return lr(img, scale=0.25, keep_size=False)
    if name == "dark":
        return darken(img, rng)
    if name == "noise":
        return add_noise(img, rng)
    if name == "jpeg compression artifact":
        return add_jpeg_comp_artifacts(img, rng)
    if name == "haze":
        return add_haze(img, idx, depth_dir, rng)
    if name == "motion blur":
        return add_motion_blur(img, rng)
    if name == "defocus blur":
        return add_defocus_blur(img, rng)
    if name == "rain":
        return add_rain(img, rng)
    raise ValueError(f"Unknown degradation: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mio-dir", default="datasets/MiO100")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    mio_dir = Path(args.mio_dir)
    hq_dir = mio_dir / "HQ"
    depth_dir = mio_dir / "depth"
    if not hq_dir.exists():
        raise FileNotFoundError(f"HQ directory not found: {hq_dir}. Run download_mio100.py first.")

    hq_paths = sorted(
        [p for p in hq_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if args.max_images > 0:
        hq_paths = hq_paths[:args.max_images]

    out_root = mio_dir / "synthesized"
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifest = {"seed": args.seed, "n_hq": len(hq_paths), "groups": {}}

    for g in args.groups:
        manifest["groups"][g] = []
        for comb in GROUPS[g]:
            comb_name = "+".join(comb)
            comb_dir = out_root / f"Group_{g}" / comb_name
            comb_dir.mkdir(parents=True, exist_ok=True)
            for hq_path in hq_paths:
                img = cv2.imread(str(hq_path))
                if img is None:
                    continue
                deg = img
                for d in comb:
                    deg = apply_degradation(deg, d, hq_path.stem, depth_dir if depth_dir.exists() else None, rng)
                cv2.imwrite(str(comb_dir / f"{hq_path.stem}.png"), deg)
            manifest["groups"][g].append(comb_name)
            print(f"[Group {g}] Generated {len(hq_paths)} images -> {comb_dir}")

    with open(out_root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DONE] Saved manifest to {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
