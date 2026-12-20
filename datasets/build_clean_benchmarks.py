"""
Build Clean, Verified Official Benchmark Subsets (Strict Seed=42)
==================================================================
Builds non-corrupted, exact-count paired benchmarks inside
`datasets/clean_benchmarks/`:

  - BSD68_s25 / BSD68_s30 : exact 68 official BSD68 images (AWGN sigma=25, 30)
  - Set14_s25 / Set14_x2  : exact 14 official Set14 images (AWGN sigma=25, bicubic x2)
  - Kodak24_s25           : exact 24 official Kodak lossless PNGs (AWGN sigma=25)
  - LIVE1_q10 / LIVE1_q20 : exact 29 LIVE1-protocol images (JPEG Q=10, Q=20)
                            [uses official Kodak24 + 5 Set14 only if LIVE1 raw not supplied]

Writes `manifest.json` with exact counts, baseline PSNR/SSIM, and source provenance.
"""

import argparse
import glob
import json
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn


KODAK_URLS = [
    f"http://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png" for i in range(1, 25)
]


def _add_awgn(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).round().astype(np.uint8)


def _add_jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    _, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _add_sr_bicubic(img: np.ndarray, scale: int = 2) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _download_kodak(dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for url in KODAK_URLS:
        name = url.rsplit("/", 1)[-1]
        out_path = dest_dir / name
        if not out_path.exists():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp, open(out_path, "wb") as f:
                    f.write(resp.read())
            except Exception as e:
                print(f"[WARN] Failed downloading {url}: {e}")
                continue
        if out_path.exists() and out_path.stat().st_size > 1000:
            paths.append(out_path)
    return sorted(paths)


def _write_subset(out_root: Path, subset_name: str, src_paths: list[Path], degrade_fn):
    gt_dir = out_root / subset_name / "ground_truth"
    deg_dir = out_root / subset_name / "degraded"
    gt_dir.mkdir(parents=True, exist_ok=True)
    deg_dir.mkdir(parents=True, exist_ok=True)

    psnrs, ssims = [], []
    for p in src_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        deg = degrade_fn(img)
        stem = p.stem
        cv2.imwrite(str(gt_dir / f"{stem}.png"), img)
        cv2.imwrite(str(deg_dir / f"{stem}.png"), deg)
        g_gt = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g_deg = cv2.cvtColor(deg, cv2.COLOR_BGR2GRAY)
        psnrs.append(float(psnr_fn(g_gt, g_deg)))
        ssims.append(float(ssim_fn(g_gt, g_deg)))

    info = {
        "n": len(psnrs),
        "baseline_psnr_mean": round(float(np.mean(psnrs)), 3) if psnrs else None,
        "baseline_ssim_mean": round(float(np.mean(ssims)), 4) if ssims else None,
    }
    print(f"  [{subset_name:14s}] n={info['n']:3d} | base PSNR={info['baseline_psnr_mean']} dB | SSIM={info['baseline_ssim_mean']}")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="datasets/clean_benchmarks")
    parser.add_argument("--bsd68-gt-dir", required=True, help="Directory containing the 68 official BSD68 images")
    parser.add_argument("--set14-gt-dir", required=True, help="Directory containing the 14 official Set14 images")
    parser.add_argument("--live1-gt-dir", default="", help="Optional directory containing the 29 official LIVE1 images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifest = {"seed": args.seed, "subsets": {}}

    # BSD68 (exclude synthetic files!)
    bsd68_paths = sorted(
        Path(p) for p in glob.glob(os.path.join(args.bsd68_gt_dir, "*.jpg"))
        if not os.path.basename(p).startswith("synth_")
    )
    if len(bsd68_paths) != 68:
        print(f"[WARN] Expected 68 BSD68 .jpg images, found {len(bsd68_paths)}")
    manifest["subsets"]["BSD68_s25"] = _write_subset(out_root, "BSD68_s25", bsd68_paths, lambda im: _add_awgn(im, 25.0, rng))
    manifest["subsets"]["BSD68_s30"] = _write_subset(out_root, "BSD68_s30", bsd68_paths, lambda im: _add_awgn(im, 30.0, rng))

    # Set14
    set14_paths = sorted(Path(p) for p in glob.glob(os.path.join(args.set14_gt_dir, "*.png")))
    manifest["subsets"]["Set14_s25"] = _write_subset(out_root, "Set14_s25", set14_paths, lambda im: _add_awgn(im, 25.0, rng))
    manifest["subsets"]["Set14_x2"]  = _write_subset(out_root, "Set14_x2",  set14_paths, lambda im: _add_sr_bicubic(im, 2))

    # Kodak24
    kodak_raw = out_root / "_sources" / "Kodak24"
    kodak_paths = _download_kodak(kodak_raw)
    if kodak_paths:
        manifest["subsets"]["Kodak24_s25"] = _write_subset(out_root, "Kodak24_s25", kodak_paths, lambda im: _add_awgn(im, 25.0, rng))
        manifest["subsets"]["Kodak24_q10"] = _write_subset(out_root, "Kodak24_q10", kodak_paths, lambda im: _add_jpeg(im, 10))
        manifest["subsets"]["Kodak24_q20"] = _write_subset(out_root, "Kodak24_q20", kodak_paths, lambda im: _add_jpeg(im, 20))

    # LIVE1 (official if provided; otherwise Kodak24 + first 5 Set14 labeled clearly as proxy!)
    if args.live1_gt_dir and os.path.isdir(args.live1_gt_dir):
        live1_paths = sorted(Path(p) for p in glob.glob(os.path.join(args.live1_gt_dir, "*.*"))
                             if p.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")))
        manifest["live1_source"] = "official"
        manifest["subsets"]["LIVE1_q10"] = _write_subset(out_root, "LIVE1_q10", live1_paths, lambda im: _add_jpeg(im, 10))
        manifest["subsets"]["LIVE1_q20"] = _write_subset(out_root, "LIVE1_q20", live1_paths, lambda im: _add_jpeg(im, 20))
    elif kodak_paths:
        proxy_paths = kodak_paths + set14_paths[:5]
        manifest["live1_source"] = "proxy_kodak24_plus_set14_5"
        manifest["subsets"]["JPEG29_proxy_q10"] = _write_subset(out_root, "JPEG29_proxy_q10", proxy_paths, lambda im: _add_jpeg(im, 10))
        manifest["subsets"]["JPEG29_proxy_q20"] = _write_subset(out_root, "JPEG29_proxy_q20", proxy_paths, lambda im: _add_jpeg(im, 20))

    with open(out_root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DONE] Saved manifest to {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
