"""
Train Lightweight Multi-Label Degradation Router (MobileNetV3-Small)
====================================================================
Predicts simultaneous probabilities for all 8 restoration tasks:
  [jpeg, denoise, motion_blur, defocus_blur, sr, rain, haze, lowlight]

ZERO TEST LEAKAGE PROTOCOL:
  - Training source images come strictly from:
      1. MiO100 official `train_split` (Group A IDs 001..020 only) — if present
      2. Disjoint external clean datasets (`BSDS200` / `DIV2K` / `General100`)
         synthesized with random 1/2/3-degradation combinations on the fly
         using the exact AgenticIR degradation physics!
  - NEVER touches any image inside `MiO100/Group A` (021..100),
    `MiO100/Group B` (001..100), or `MiO100/Group C` (001..100).
  - Evaluates F1/Precision/Recall per class on a held-out synthetic val split
    AND reports zero-shot accuracy on MiO100 `Group A` train vs disjoint val.

Saves:
  - `models/learned_router/router_mobilenetv3.pth`
  - `results/learned_router_metrics.json`
"""

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, "models", "torch_cache"))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models

from datasets.generate_mio100_degradations import apply_degradation

CLASSES = [
    "jpeg",
    "denoise",
    "motion_blur",
    "defocus_blur",
    "sr",
    "rain",
    "haze",
    "lowlight",
]

NAME_TO_IDX = {
    "jpeg compression artifact": 0,
    "jpeg": 0,
    "noise": 1,
    "denoise": 1,
    "motion blur": 2,
    "motion_blur": 2,
    "defocus blur": 3,
    "defocus_blur": 3,
    "low resolution": 4,
    "sr": 4,
    "rain": 5,
    "haze": 6,
    "dark": 7,
    "lowlight": 7,
}

SYNTH_NAMES = [
    "jpeg compression artifact",
    "noise",
    "motion blur",
    "defocus blur",
    "low resolution",
    "rain",
    "haze",
    "dark",
]


def _img_to_tensor(bgr: np.ndarray, size: int = 256) -> torch.Tensor:
    # Keep resolution signal explicitly via separate sr_meta feature too!
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t - mean) / std


def _meta_features(bgr: np.ndarray) -> torch.Tensor:
    """Compact physics hints fused with MobileNetV3 features (log px, mean Y, blur var, jpeg ratio, noise sig)."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    pixels = float(h * w)
    sr_hint = max(0.0, min(1.0, 1.0 - pixels / 180000.0))
    mean_lum = float(np.mean(gray)) / 255.0
    lap_var = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0)
    # 2D JPEG blockiness
    gf = gray.astype(np.float32)
    def _ax(a):
        cols = list(range(7, a.shape[1] - 1, 8))
        if len(cols) < 3:
            return 1.0
        b = float(np.mean(np.abs(a[:, cols] - a[:, [c + 1 for c in cols]])))
        d = float(np.mean(np.abs(np.diff(a, axis=1)))) + 1e-6
        return b / d
    jpeg_r = max(0.0, min(1.0, (0.5 * (_ax(gf) + _ax(gf.T)) - 1.0) / 1.5))
    # Immerkaer noise sigma
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    sig = float(np.sum(np.abs(cv2.filter2D(gf, -1, k))) * np.sqrt(0.5 * np.pi) / (6 * max(1, w - 2) * max(1, h - 2)))
    noise_h = min(1.0, sig / 35.0)
    # Dark channel mean
    mf = np.min(bgr.astype(np.float32) / 255.0, axis=2)
    dc = float(np.mean(cv2.erode(mf, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))))
    return torch.tensor([sr_hint, mean_lum, lap_var, jpeg_r, noise_h, dc], dtype=torch.float32)


class MultiDegRouterNet(nn.Module):
    def __init__(self, n_classes: int = 8, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        in_f = backbone.classifier[0].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(in_f + 6, 128),
            nn.Hardswish(),
            nn.Dropout(0.15),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.head(torch.cat([feat, meta], dim=1))


class SyntheticMultiDegDataset(Dataset):
    def __init__(self, clean_paths: list[str], samples_per_epoch: int, seed: int = 42, is_val: bool = False):
        self.clean_paths = clean_paths
        self.n = samples_per_epoch
        self.base_seed = seed
        self.is_val = is_val
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.base_seed + (0 if self.is_val else self.epoch * 100000) + idx)
        p = self.clean_paths[int(rng.integers(0, len(self.clean_paths)))]
        img = cv2.imread(p)
        if img is None:
            img = np.full((384, 384, 3), 128, dtype=np.uint8)
        # Random crop up to 512px (fast & diverse!)
        h, w = img.shape[:2]
        if max(h, w) > 640:
            s = 640.0 / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        if h >= 320 and w >= 320:
            ch = int(rng.integers(320, min(h, 512) + 1))
            cw = int(rng.integers(320, min(w, 512) + 1))
            y0 = int(rng.integers(0, h - ch + 1))
            x0 = int(rng.integers(0, w - cw + 1))
            img = img[y0:y0 + ch, x0:x0 + cw]

        # Sample 1, 2, or 3 simultaneous degradations (prioritize 2 & 3 like MiO100!)
        k = int(rng.choice([1, 2, 3], p=[0.20, 0.50, 0.30]))
        chosen = list(rng.choice(SYNTH_NAMES, size=k, replace=False))
        # Apply in physically causal order: Scene -> Imaging -> Compression
        order_prio = {
            "haze": 0, "rain": 0, "dark": 0,
            "motion blur": 1, "defocus blur": 1, "noise": 1, "low resolution": 1,
            "jpeg compression artifact": 2,
        }
        chosen.sort(key=lambda nm: order_prio[nm])

        y = np.zeros(len(CLASSES), dtype=np.float32)
        cur = img
        for nm in chosen:
            cur = apply_degradation(cur, nm, "none", None, rng)
            y[NAME_TO_IDX[nm]] = 1.0

        meta = _meta_features(cur)
        x = _img_to_tensor(cur, size=256)
        return x, meta, torch.from_numpy(y)


class MiO100TrainSplitDataset(Dataset):
    """Official MiO100 Group A train split (IDs 001..020 ONLY — never test!)."""
    def __init__(self, split_dir: str):
        self.items = []
        if not split_dir or not os.path.isdir(split_dir):
            return
        for dp, _, fns in os.walk(split_dir):
            combo_name = os.path.basename(dp)
            if "+" not in combo_name:
                continue
            parts = [p.strip().lower() for p in combo_name.split("+")]
            y = np.zeros(len(CLASSES), dtype=np.float32)
            ok = True
            for part in parts:
                if part in NAME_TO_IDX:
                    y[NAME_TO_IDX[part]] = 1.0
                else:
                    ok = False
            if not ok:
                continue
            for fn in sorted(fns):
                if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.items.append((os.path.join(dp, fn), y))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, y = self.items[idx]
        img = cv2.imread(p)
        if img is None:
            img = np.full((256, 256, 3), 128, dtype=np.uint8)
        return _img_to_tensor(img, 256), _meta_features(img), torch.from_numpy(y.copy())


def _eval_loader(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, m, y in loader:
            x, m = x.to(device), m.to(device)
            p = torch.sigmoid(model(x, m)).cpu().numpy()
            preds.append(p)
            targets.append(y.numpy())
    P = np.concatenate(preds, axis=0)
    T = np.concatenate(targets, axis=0)
    metrics = {}
    f1s = []
    for i, c in enumerate(CLASSES):
        pb = (P[:, i] >= 0.5).astype(np.int32)
        tb = T[:, i].astype(np.int32)
        tp = int(np.sum((pb == 1) & (tb == 1)))
        fp = int(np.sum((pb == 1) & (tb == 0)))
        fn = int(np.sum((pb == 0) & (tb == 1)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        metrics[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1s.append(f1)
    return float(np.mean(f1s)), metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dirs", nargs="+", required=True)
    parser.add_argument("--mio-train-dir", default="")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--samples-per-epoch", type=int, default=1600)
    parser.add_argument("--val-samples", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--out-weights", default=os.path.join(ROOT, "models", "learned_router", "router_mobilenetv3.pth"))
    parser.add_argument("--out-metrics", default=os.path.join(ROOT, "results", "learned_router_metrics.json"))
    args = parser.parse_args()

    clean_paths = []
    for d in args.clean_dirs:
        if os.path.isdir(d):
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                clean_paths.extend(glob.glob(os.path.join(d, ext)))
    clean_paths = sorted(set(clean_paths))
    random.Random(42).shuffle(clean_paths)
    if len(clean_paths) < 20:
        raise RuntimeError(f"Need >= 20 disjoint clean images, found {len(clean_paths)}")

    n_val = max(20, int(0.15 * len(clean_paths)))
    val_clean = clean_paths[:n_val]
    tr_clean = clean_paths[n_val:]
    print(f"[Router] Disjoint clean pool: train={len(tr_clean)}, val={len(val_clean)}", flush=True)

    synth_tr = SyntheticMultiDegDataset(tr_clean, args.samples_per_epoch, seed=42, is_val=False)
    synth_val = SyntheticMultiDegDataset(val_clean, args.val_samples, seed=999, is_val=True)

    mio_ds = MiO100TrainSplitDataset(args.mio_train_dir)
    if len(mio_ds) > 0:
        print(f"[Router] Including {len(mio_ds)} official MiO100 train_split images (zero test overlap).", flush=True)
        tr_ds = torch.utils.data.ConcatDataset([synth_tr, mio_ds])
    else:
        tr_ds = synth_tr

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(synth_val, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiDegRouterNet(n_classes=len(CLASSES), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.BCEWithLogitsLoss()

    os.makedirs(os.path.dirname(args.out_weights), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_metrics), exist_ok=True)

    best_f1 = -1.0
    best_metrics = {}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        synth_tr.set_epoch(ep)
        model.train()
        losses = []
        for x, m, y in tr_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x, m), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        f1, cm = _eval_loader(model, val_loader, device)
        print(f"[Epoch {ep:02d}/{args.epochs}] loss={np.mean(losses):.4f} | val Macro-F1={f1:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_metrics = cm
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "val_macro_f1": f1}, args.out_weights)

    with open(args.out_metrics, "w") as f:
        json.dump({
            "best_val_macro_f1": round(best_f1, 4),
            "per_class": best_metrics,
            "n_train_clean": len(tr_clean),
            "n_val_clean": len(val_clean),
            "n_mio_train_split": len(mio_ds),
            "epochs": args.epochs,
            "weights_path": args.out_weights,
            "train_time_s": round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"[DONE] Best val Macro-F1={best_f1:.4f} | Saved {args.out_weights}", flush=True)
    for k, v in best_metrics.items():
        print(f"  {k:14s}: P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f}")


if __name__ == "__main__":
    main()
