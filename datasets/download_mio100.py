"""
Download Official MiO100 Dataset (AgenticIR / MAIR Benchmark)
==============================================================
Downloads the official AgenticIR (ICLR 2025) / MAIR (arXiv:2503.09403)
dataset archives directly from the public Google Drive folder
(1DnMeA1GAoxlP0DET3BrRkbFhyTg4Evda) into `datasets/MiO100/`.

Archives:
  - HQ.zip     : 100 clean MiO100 ground-truth images
  - depth.zip  : depth maps for physically grounded haze synthesis
  - test.zip   : official degraded test split (Groups A/B/C)
  - train.zip  : optional exploration/training split (--include-train)
"""

import argparse
import os
import zipfile
import gdown

GDRIVE_FILES = {
    "HQ":    ("134pxEfKPiAaq4yN6GsZytBMFSOaTUV6W", "HQ.zip"),
    "depth": ("1QAfs1jn3vafiRD4p8HF_7bz5HN2BPZ0f", "depth.zip"),
    "test":  ("1UuH475lJqHcwUiW_HKIlTsF5NXFZkeFn", "test.zip"),
    "train": ("1hw37ci56WT_udeQzX3xw3rDTZ4EAqDh7", "train.zip"),
}


def download_and_extract(out_dir: str, keys: list[str], keep_zips: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    for key in keys:
        file_id, zip_name = GDRIVE_FILES[key]
        zip_path = os.path.join(out_dir, zip_name)
        target_dir = os.path.join(out_dir, key)

        if os.path.isdir(target_dir) and any(os.scandir(target_dir)):
            print(f"[SKIP] {target_dir} already exists and is non-empty.")
            continue

        if not os.path.exists(zip_path):
            url = f"https://drive.google.com/uc?id={file_id}"
            print(f"[DOWNLOAD] {zip_name} -> {zip_path}")
            gdown.download(url, zip_path, quiet=False)

        if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 1024:
            raise RuntimeError(f"Download failed or empty file for {zip_name}")

        print(f"[EXTRACT] {zip_path} -> {out_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)

        if not keep_zips:
            os.remove(zip_path)
            print(f"[CLEAN] Removed {zip_name}")

    print("[DONE] MiO100 download complete:", out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="datasets/MiO100")
    parser.add_argument("--parts", nargs="+", default=["HQ", "test", "depth"],
                        choices=list(GDRIVE_FILES.keys()))
    parser.add_argument("--include-train", action="store_true")
    parser.add_argument("--keep-zips", action="store_true")
    args = parser.parse_args()

    keys = list(args.parts)
    if args.include_train and "train" not in keys:
        keys.append("train")

    download_and_extract(args.out_dir, keys, keep_zips=args.keep_zips)


if __name__ == "__main__":
    main()
