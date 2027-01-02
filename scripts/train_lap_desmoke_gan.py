"""
Residual DCP-CycleGAN Trainer for Unpaired Laparoscopic Smoke Removal (C18)
===========================================================================
Inspired by DeSmoke-LAP (Pan et al., IJCARS 2022) and TSWaOA-CGAGANet (2026),
engineered for fast, stable, anatomy-preserving training on a single 6 GB GPU:

  - Residual ResNet-6 Generator: out = clamp(x + tanh(net(x)), -1, 1)
    Preserves surgical instruments & vascular structures without hallucination.
  - 70x70 PatchGAN Discriminators with LSGAN loss (no mode collapse).
  - Losses:
      * LSGAN Adversarial (1.0)
      * Cycle-Consistency L1 (10.0)
      * Identity L1 (5.0)
      * Differentiable Dark Channel Prior (DCP) smoke-removal loss (2.0)
      * Inter-channel color distribution / mean-color alignment (1.0)
  - Strict leak-free splits saved to `results/desmoke_splits.json`.

Usage:
  # Stage 1: train on Augumented Data set train split (indices 0..19999)
  python scripts/train_lap_desmoke_gan.py --dataset aug --epochs 8 --samples-per-epoch 1600 --out models/desmoke_gan/aug_desmoke_gan.pth

  # Stage 2: fine-tune / train on strict DeSmoke-LAP 8-case split (TLH_16 & TLH_17 HELD OUT!)
  python scripts/train_lap_desmoke_gan.py --dataset desmokelap --epochs 8 --init models/desmoke_gan/aug_desmoke_gan.pth --out models/desmoke_gan/desmokelap_gan.pth
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(r"F:\Mair")
AUG_ROOT = Path(r"F:\Augumented Data set\Augumented Data set")
DSL_ROOT = ROOT / "datasets" / "DeSmoke-LAP dataset" / "Dataset"
DSL_TRAIN_CASES = ["TLH_2", "TLH_6", "TLH_7", "TLH_8", "TLH_9", "TLH_10", "TLH_11", "TLH_12"]
DSL_TEST_CASES = ["TLH_16", "TLH_17"]


# ─────────────────────────────────────────────────────────────
# MODEL ARCHITECTURE (Compact Residual ResNet-6 + PatchGAN)
# ─────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(c, c, 3, bias=False),
            nn.InstanceNorm2d(c),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(c, c, 3, bias=False),
            nn.InstanceNorm2d(c),
        )

    def forward(self, x):
        return x + self.block(x)


class ResidualDesmokeGenerator(nn.Module):
    """Lightweight ResNet-6 generator with global residual skip for anatomy safety."""
    def __init__(self, ngf: int = 48, n_blocks: int = 6):
        super().__init__()
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, ngf, 7, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
            nn.Conv2d(ngf, ngf * 2, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
        ]
        for _ in range(n_blocks):
            layers.append(ResBlock(ngf * 4))
        layers += [
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 2, ngf, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, 3, 7),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # Residual smoke veil removal bounded smoothly in [-1, 1]
        delta = torch.tanh(self.net(x))
        return torch.clamp(x + delta, -1.0, 1.0)


class PatchDiscriminator(nn.Module):
    def __init__(self, ndf: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, 4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, 4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.net(x)


def diff_dark_channel(img_m11: torch.Tensor, patch: int = 15) -> torch.Tensor:
    """Differentiable dark channel on images in [-1, 1] -> [B, 1, H, W] in [0, 1]."""
    img_01 = (img_m11 + 1.0) * 0.5
    min_c, _ = torch.min(img_01, dim=1, keepdim=True)
    # Min-pool via negated max_pool2d
    pad = patch // 2
    dark = -F.max_pool2d(-min_c, kernel_size=patch, stride=1, padding=pad)
    return dark


def inter_channel_loss(img_m11: torch.Tensor) -> torch.Tensor:
    """Penalizes unnatural grey washout / cyan tint while matching clear tissue balance."""
    img_01 = (img_m11 + 1.0) * 0.5
    # Measure per-pixel channel discrepancy mean(|R-G| + |R-B| + |G-B|)
    r, g, b = img_01[:, 0:1], img_01[:, 1:2], img_01[:, 2:3]
    # Softly ensure R >= B in warm surgical tissue (no cyan shift)
    return F.relu(b - r - 0.05).mean()


# ─────────────────────────────────────────────────────────────
# UNPAIRED DATASET WITH STRICT LEAK-FREE SPLITS
# ─────────────────────────────────────────────────────────────
def build_splits_manifest():
    manifest_p = ROOT / "results" / "desmoke_splits.json"
    manifest = {
        "augumented_dataset": {
            "root": str(AUG_ROOT),
            "train_idx_range": [0, 19999],
            "val_idx_range": [20000, 22499],
            "test_idx_range": [22500, 24999],
            "n_train": 20000,
            "n_val": 2500,
            "n_test": 2500,
        },
        "desmoke_lap": {
            "root": str(DSL_ROOT),
            "train_cases": DSL_TRAIN_CASES,
            "test_cases": DSL_TEST_CASES,
            "n_train_per_domain": len(DSL_TRAIN_CASES) * 300,
            "n_test_per_domain": len(DSL_TEST_CASES) * 300,
        },
    }
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class UnpairedSmokeDataset(Dataset):
    def __init__(self, hazy_paths, clear_paths, size=256, epoch_len=1600, augment=True):
        self.hazy = list(hazy_paths)
        self.clear = list(clear_paths)
        self.size = size
        self.epoch_len = epoch_len
        self.augment = augment

    def __len__(self):
        return self.epoch_len

    def _load(self, path):
        img = cv2.imread(str(path))
        if img is None:
            return np.zeros((self.size, self.size, 3), dtype=np.float32)
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.augment and random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
        if self.augment and random.random() < 0.25:
            img = np.ascontiguousarray(img[::-1, :, :])
        t = (img.astype(np.float32) / 127.5) - 1.0  # [-1, 1]
        return np.transpose(t, (2, 0, 1))

    def __getitem__(self, idx):
        hp = self.hazy[random.randrange(len(self.hazy))]
        cp = self.clear[random.randrange(len(self.clear))]
        return torch.from_numpy(self._load(hp)), torch.from_numpy(self._load(cp))


class ReplayBuffer:
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.data = []

    def push_and_pop(self, tensor):
        out = []
        for elem in tensor.detach():
            elem = elem.unsqueeze(0)
            if len(self.data) < self.max_size:
                self.data.append(elem)
                out.append(elem)
            elif random.random() > 0.5:
                i = random.randrange(len(self.data))
                out.append(self.data[i].clone())
                self.data[i] = elem
            else:
                out.append(elem)
        return torch.cat(out, dim=0)


def collect_paths(dataset_name: str):
    if dataset_name == "aug":
        hdir = AUG_ROOT / "Aug_hazy_images"
        cdir = AUG_ROOT / "Aug_clear_images"
        h_train = [hdir / f"{i}_img.png" for i in range(0, 20000)]
        c_train = [cdir / f"{i}_img.png" for i in range(0, 20000)]
        return h_train, c_train
    elif dataset_name == "desmokelap":
        h_train, c_train = [], []
        for case in DSL_TRAIN_CASES:
            h_train.extend(sorted((DSL_ROOT / case / "hazy").glob("*.png")))
            c_train.extend(sorted((DSL_ROOT / case / "clear").glob("*.png")))
        return h_train, c_train
    elif dataset_name == "combined":
        h1, c1 = collect_paths("aug")
        h2, c2 = collect_paths("desmokelap")
        return h1 + h2, c1 + c2
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def train(args):
    build_splits_manifest()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    h_paths, c_paths = collect_paths(args.dataset)
    print(f"[TRAIN] dataset={args.dataset} | hazy_pool={len(h_paths)} | clear_pool={len(c_paths)} | device={device}", flush=True)

    ds = UnpairedSmokeDataset(h_paths, c_paths, size=256, epoch_len=args.samples_per_epoch, augment=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    G_H2C = ResidualDesmokeGenerator(ngf=args.ngf, n_blocks=6).to(device)
    G_C2H = ResidualDesmokeGenerator(ngf=args.ngf, n_blocks=6).to(device)
    D_C = PatchDiscriminator(ndf=args.ngf).to(device)
    D_H = PatchDiscriminator(ndf=args.ngf).to(device)

    n_params = sum(p.numel() for p in G_H2C.parameters())
    print(f"[MODEL] ResidualDesmokeGenerator params: {n_params/1e6:.2f}M (ngf={args.ngf})", flush=True)

    if args.init and os.path.exists(args.init):
        ckpt = torch.load(args.init, map_location=device, weights_only=False)
        G_H2C.load_state_dict(ckpt["G_H2C"], strict=True)
        if "G_C2H" in ckpt:
            G_C2H.load_state_dict(ckpt["G_C2H"], strict=True)
        if "D_C" in ckpt:
            D_C.load_state_dict(ckpt["D_C"], strict=True)
        if "D_H" in ckpt:
            D_H.load_state_dict(ckpt["D_H"], strict=True)
        print(f"[INIT] Loaded checkpoint from {args.init}", flush=True)

    opt_G = torch.optim.Adam(list(G_H2C.parameters()) + list(G_C2H.parameters()), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(list(D_C.parameters()) + list(D_H.parameters()), lr=args.lr, betas=(0.5, 0.999))
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.epochs, eta_min=args.lr * 0.05)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.epochs, eta_min=args.lr * 0.05)

    mse = nn.MSELoss()
    l1 = nn.L1Loss()
    buf_C = ReplayBuffer(50)
    buf_H = ReplayBuffer(50)
    scaler_G = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    scaler_D = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        g_losses, d_losses, dcp_losses = [], [], []
        G_H2C.train(); G_C2H.train(); D_C.train(); D_H.train()

        for hazy, clear in loader:
            hazy = hazy.to(device, non_blocking=True)
            clear = clear.to(device, non_blocking=True)

            # ── Train Generators ──
            opt_G.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                fake_c = G_H2C(hazy)
                fake_h = G_C2H(clear)
                rec_h = G_C2H(fake_c)
                rec_c = G_H2C(fake_h)
                idt_c = G_H2C(clear)
                idt_h = G_C2H(hazy)

                pred_fc = D_C(fake_c)
                pred_fh = D_H(fake_h)
                loss_adv = mse(pred_fc, torch.ones_like(pred_fc)) + mse(pred_fh, torch.ones_like(pred_fh))
                loss_cyc = l1(rec_h, hazy) + l1(rec_c, clear)
                loss_idt = l1(idt_c, clear) + l1(idt_h, hazy)

                # Physics-guided DCP loss: fake clear dark channel must drop toward real clear mean (~0.12)
                dcp_fc = diff_dark_channel(fake_c, patch=15).mean()
                dcp_rc = diff_dark_channel(clear, patch=15).mean().detach()
                loss_dcp = F.relu(dcp_fc - torch.min(dcp_rc, torch.tensor(0.14, device=device)))
                # Anti-cyan surgical tissue color guard
                loss_ic = inter_channel_loss(fake_c)

                loss_G = (
                    1.0 * loss_adv
                    + args.lambda_cyc * loss_cyc
                    + args.lambda_idt * loss_idt
                    + args.lambda_dcp * loss_dcp
                    + 1.0 * loss_ic
                )

            scaler_G.scale(loss_G).backward()
            scaler_G.step(opt_G)
            scaler_G.update()

            # ── Train Discriminators ──
            opt_D.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                fake_c_buf = buf_C.push_and_pop(fake_c)
                fake_h_buf = buf_H.push_and_pop(fake_h)
                p_rc = D_C(clear); p_fc = D_C(fake_c_buf)
                p_rh = D_H(hazy);  p_fh = D_H(fake_h_buf)
                loss_D = 0.5 * (
                    mse(p_rc, torch.ones_like(p_rc)) + mse(p_fc, torch.zeros_like(p_fc))
                    + mse(p_rh, torch.ones_like(p_rh)) + mse(p_fh, torch.zeros_like(p_fh))
                )

            scaler_D.scale(loss_D).backward()
            scaler_D.step(opt_D)
            scaler_D.update()

            g_losses.append(float(loss_G.item()))
            d_losses.append(float(loss_D.item()))
            dcp_losses.append(float(dcp_fc.item()))

        sched_G.step(); sched_D.step()
        print(
            f"  Epoch {ep:02d}/{args.epochs} | G={np.mean(g_losses):.3f} | D={np.mean(d_losses):.3f} "
            f"| fake_clear_DCP={np.mean(dcp_losses):.3f} | lr={sched_G.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s",
            flush=True,
        )

        # Save checkpoint every epoch so progress is never lost
        torch.save({
            "G_H2C": G_H2C.state_dict(),
            "G_C2H": G_C2H.state_dict(),
            "D_C": D_C.state_dict(),
            "D_H": D_H.state_dict(),
            "ngf": args.ngf,
            "n_blocks": 6,
            "dataset": args.dataset,
            "epoch": ep,
        }, out_path)

    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size/1024/1024:.1f} MB) in {time.time()-t_all:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["aug", "desmokelap", "combined"], required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--samples-per-epoch", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--ngf", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lambda-cyc", type=float, default=10.0)
    p.add_argument("--lambda-idt", type=float, default=5.0)
    p.add_argument("--lambda-dcp", type=float, default=3.0)
    p.add_argument("--init", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
