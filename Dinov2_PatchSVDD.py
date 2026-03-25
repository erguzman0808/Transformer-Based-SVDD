# -*- coding: utf-8 -*-
"""
Position-Specific Patch-Based Multi-DSVDD
==========================================
Algorithm 1 from the paper, using DINOv2 (frozen) as backbone.

Phases:
  0. Pretrain autoencoder
       CLS branch  : CLSProjector output vs backbone CLS features (MSE) — no decoder,
                     latent_dim == dino_dim encourages near-identity init before SVDD
       Patch branch: PatchProjector → PatchDecoder → reconstruct image patches (MSE + SSIM)
  1. Initialization — K-Means on CLS projected features, compute radii R^(0) and R^(final)
  2. Training       — SVDD hinge on CLS token + patch reconstruction loss (annealing radii)
  3. Fine-tune      — Same as Phase 2 with radii fixed at R^(final) (no annealing)
  Inference         — Anomaly score = distance from CLS latent to nearest cluster center

Architecture:
  backbone (frozen) : DINOv2  →  CLS token [B, 1, D]  +  patch tokens [B, 1369, D]
  CLSProjector      : Linear + GELU + LN + Linear  →  [B, dino_dim]         (SVDD target)
  PatchProjector    : Linear + GELU + LN + Linear  →  [B, 256, patch_latent_dim]
  PatchDecoder      : MLP  →  reconstructed 14×14×3 image patches

Why the projector matters:
  The SVDD hinge loss is computed on z = F(backbone_features). Because F is
  trainable, gradients flow through it and the encoder learns to map normal
  patches toward the cluster centers. Without F, backbone features are frozen
  and the SVDD loss cannot update any weights.
"""

import os
import math as _math
import random as _random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from torchvision import transforms

# ============================================================================
# DEFECT AUGMENTATIONS (scratches, stains, blur patches)
# ============================================================================

def _add_scratches(img, n=3):
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(n):
        x0, y0    = _random.randint(0, w), _random.randint(0, h)
        length    = _random.randint(w // 4, w // 2)
        angle     = _random.uniform(0, _math.pi)
        x1        = int(x0 + length * _math.cos(angle))
        y1        = int(y0 + length * _math.sin(angle))
        brightness = _random.randint(160, 255)
        draw.line([(x0, y0), (x1, y1)], fill=(brightness, brightness, brightness),
                  width=_random.randint(1, 5))
    return img

def _add_stains(img, n=2):
    overlay = img.copy()
    draw    = ImageDraw.Draw(overlay)
    w, h    = img.size
    for _ in range(n):
        cx, cy = _random.randint(0, w), _random.randint(0, h)
        rx = _random.randint(w // 8, w // 3)
        ry = _random.randint(h // 8, h // 3)
        r  = _random.randint(60, 180)
        g  = _random.randint(40, 130)
        b  = _random.randint(10, 80)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(r, g, b))
    return Image.blend(img, overlay, _random.uniform(0.3, 0.6))

def _add_blur_patches(img, n=2):
    w, h = img.size
    for _ in range(n):
        pw = _random.randint(w // 5, w // 2)
        ph = _random.randint(h // 5, h // 2)
        x0 = _random.randint(0, w - pw)
        y0 = _random.randint(0, h - ph)
        patch = img.crop((x0, y0, x0 + pw, y0 + ph))
        patch = patch.filter(ImageFilter.GaussianBlur(radius=_random.randint(8, 20)))
        img.paste(patch, (x0, y0))
    return img

def apply_defect_aug(img):
    """Apply a random mix of scratch / stain / blur-patch defects to a PIL image."""
    if _random.random() < 0.8:
        img = _add_scratches(img, n=_random.randint(2, 6))
    if _random.random() < 0.7:
        img = _add_stains(img, n=_random.randint(1, 4))
    if _random.random() < 0.8:
        img = _add_blur_patches(img, n=_random.randint(1, 3))
    return img
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import timm
import wandb

# ============================================================================
# CONSTANTS
# ============================================================================
PATCH_SIZE  = 14
IMG_SIZE    = 518
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 1369  (37×37 grid, native DINOv2 resolution)
DINO_DIM    = 1024                             # dinov2_vitl14 patch token dim

# ============================================================================
# ARCHITECTURE
# ============================================================================

class PatchDecoder(nn.Module):
    """Convolutional decoder matching the AnoViT paper architecture:
      - CLS token excluded; patch tokens reshaped to spatial feature map F ∈ R^(√N×√N×D)
      - F fed directly into decoder (no FC layer) to preserve spatial information
      - 6 blocks of ConvTranspose2d + ReLU
      - Final bilinear upsample to match original image size
      - Sigmoid to bound output to [0, 1]

    For 518×518 input with patch_size=14:
      grid=37, feature map [B, 384, 37, 37]
      Block 1 (stride=2): [B, 256, 74,  74 ]
      Block 2 (stride=2): [B, 128, 148, 148]
      Block 3 (stride=2): [B,  64, 296, 296]
      Block 4 (stride=1): [B,  32, 296, 296]
      Block 5 (stride=1): [B,  16, 296, 296]
      Block 6 (stride=1): [B,   3, 296, 296]
      Upsample + Sigmoid: [B,   3, 518, 518]
    """
    def __init__(self, latent_dim=DINO_DIM, img_size=IMG_SIZE, patch_size=PATCH_SIZE):
        super().__init__()
        self.grid = img_size // patch_size   # 37 for 518×518
        self.decoder = nn.Sequential(
            # Block 1 — upsample ×2
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # Block 2 — upsample ×2
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # Block 3 — upsample ×2
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # Block 4 — refine, no spatial change
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            # Block 5 — refine, no spatial change
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            # Block 6 — project to RGB, no spatial change
            nn.ConvTranspose2d(16, 3, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            # Final upsample to exact input image size
            nn.Upsample(size=img_size, mode='bilinear', align_corners=False),
            nn.Sigmoid(),
        )

    def forward(self, z):
        # z: [B, N, latent_dim] — patch tokens only (CLS already excluded by backbone extraction)
        B, _, D = z.shape
        x = z.permute(0, 2, 1).reshape(B, D, self.grid, self.grid)  # [B, D, √N, √N]
        return self.decoder(x)   # [B, 3, img_size, img_size]


class PatchMLPDecoder(nn.Module):
    """F': per-patch MLP decoder. Each frozen DINOv2 patch token independently
    reconstructs its own 14×14×3 pixel patch via a shared MLP, then patches are
    folded back into the full image.

    Because decoding is strictly local (token i → patch i), reconstruction errors are
    spatially confined — an anomalous patch produces a localised error spike without
    contaminating neighbouring patches, which is critical for pixel-level anomaly scoring.

    For 518×518 input with patch_size=14:
      [B, 1369, 384] → MLP → [B, 1369, 588] → fold → [B, 3, 518, 518]
    """
    def __init__(self, latent_dim=DINO_DIM, patch_size=PATCH_SIZE, img_size=IMG_SIZE):
        super().__init__()
        self.patch_size = patch_size
        self.grid       = img_size // patch_size
        out_dim         = 3 * patch_size * patch_size   # 588 for 14×14 patches

        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, z):
        # z: [B, N, D] — frozen DINOv2 patch tokens (CLS excluded)
        B, N, _ = z.shape
        patches = self.net(z)                                              # [B, N, 588]
        patches = patches.view(B, self.grid, self.grid,
                               3, self.patch_size, self.patch_size)        # [B, g, g, 3, 14, 14]
        img = patches.permute(0, 3, 1, 4, 2, 5).reshape(
            B, 3, self.grid * self.patch_size, self.grid * self.patch_size)  # [B, 3, H, W]
        return img


class CLSProjector(nn.Module):
    """Projects DINOv2 CLS token within the same dimensionality as the backbone."""
    def __init__(self, in_dim=DINO_DIM, latent_dim=DINO_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
        )

    def forward(self, x):
        return self.net(x)   # [B, latent_dim]


# ============================================================================
# DINO WRAPPER — exposes forward_features via forward() for DataParallel support
# ============================================================================
class DINOWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_features(x)


# ============================================================================
# DATASET
# ============================================================================
class PatchDataset(Dataset):
    """
    Returns (img_raw [0,1], dino_normalized, original_dataset_index).

    aug_copies  : fraction of extra augmented images appended to the dataset.
                  e.g. 0.2 → adds 20% more images drawn (with replacement) from the
                  original set and augmented on-the-fly.
    aug_strength: 'weak' (flip + mild colour jitter),
                  'strong' (flip + rotate + strong colour jitter + grayscale), or
                  'defect' (scratches + stains + blur patches on PIL image).

    Augmented samples always return their *original* index so that Phase-1
    cluster assignments (computed on the un-augmented set) remain valid.
    """
    def __init__(self, image_paths, img_size=IMG_SIZE, aug_copies=0.0, aug_strength='strong'):
        self.image_paths = image_paths
        self.n_orig      = len(image_paths)
        self.to_tensor   = transforms.Compose([
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
        ])
        self.dino_norm = transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )

        n_aug = int(self.n_orig * aug_copies)
        rng   = np.random.default_rng(42)
        self.aug_orig_indices = rng.integers(0, self.n_orig, size=n_aug).tolist() if n_aug > 0 else []

        if n_aug > 0:
            if aug_strength == 'defect':
                self.aug_t     = None
                self.pil_aug   = apply_defect_aug
            elif aug_strength == 'strong':
                self.pil_aug   = None
                self.aug_t = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                    transforms.RandomRotation(15),
                    transforms.RandomGrayscale(p=0.1),
                ])
            else:  # weak
                self.pil_aug   = None
                self.aug_t = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                ])
        else:
            self.aug_t   = None
            self.pil_aug = None

    def __len__(self):
        return self.n_orig + len(self.aug_orig_indices)

    def __getitem__(self, idx):
        if idx < self.n_orig:
            path     = self.image_paths[idx]
            orig_idx = idx
            augment  = False
        else:
            orig_idx = self.aug_orig_indices[idx - self.n_orig]
            path     = self.image_paths[orig_idx]
            augment  = True
        img = Image.open(path).convert('RGB')
        if augment and self.pil_aug is not None:
            img = self.pil_aug(img)
        img_raw = self.to_tensor(img)
        if augment and self.aug_t is not None:
            img_raw = self.aug_t(img_raw)
        dino_in = self.dino_norm(img_raw)
        return img_raw, dino_in, orig_idx


# ============================================================================
# UTILITIES
# ============================================================================

def get_backbone_features(dino_model, dino_input, device):
    """
    Extract frozen DINOv2 CLS token and patch tokens, detached from the graph.
    Returns:
      cls_token    : [B, D]   — global image representation
      patch_tokens : [B, P, D] — per-patch spatial features
    """
    with torch.no_grad():
        feats = dino_model(dino_input.to(device))
    cls_token    = feats[:, 0, :].detach()    # [B, D]
    patch_tokens = feats[:, 1:, :].detach()   # [B, P, D]
    return cls_token, patch_tokens


def precompute_features(dino_model, dataset, device, batch_size=64):
    """
    Run every sample in dataset through the frozen backbone exactly once,
    materialising any augmentations in the process.

    Returns a PrecomputedDataset whose __getitem__ yields
      (img_raw, cls_feat, patch_feat, orig_idx)
    so training loops never need to touch the backbone again.

    Original (non-augmented) img_raws are NOT stored in memory — they are
    loaded lazily from disk in PrecomputedDataset.__getitem__, saving ~14 GB
    of RAM for vitl14 on all 15 MVTec categories.  Augmented img_raws ARE
    stored because their stochastic augmentation must stay consistent with
    the cached patch_feats that were computed from the same tensor.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    all_aug_img, all_cls, all_patch, all_idx = [], [], [], []
    n_orig = dataset.n_orig
    offset = 0
    print(f"  Pre-computing features for {len(dataset)} samples …")
    with torch.no_grad():
        for img_raw, dino_input, orig_idx in loader:
            bsz = img_raw.shape[0]
            cls_feat, patch_feat = get_backbone_features(dino_model, dino_input, device)
            # Collect img_raw only for augmented samples (global index >= n_orig)
            aug_start = max(0, n_orig - offset)
            if offset + bsz > n_orig:
                all_aug_img.append(img_raw[aug_start:].cpu())
            all_cls.append(cls_feat.cpu())
            all_patch.append(patch_feat.cpu())
            all_idx.append(orig_idx)
            offset += bsz

    aug_img_raws = torch.cat(all_aug_img) if all_aug_img else torch.empty(0)
    cls_feats    = torch.cat(all_cls)
    patch_feats  = torch.cat(all_patch)
    orig_indices = torch.cat(all_idx)

    gb = lambda t: t.element_size() * t.numel() / 1e9
    n_aug = len(aug_img_raws) if aug_img_raws.numel() > 0 else 0
    print(f"  cls_feats:    {tuple(cls_feats.shape)}  {gb(cls_feats):.2f} GB")
    print(f"  patch_feats:  {tuple(patch_feats.shape)}  {gb(patch_feats):.2f} GB")
    print(f"  aug_img_raws: {n_aug} tensors cached  {gb(aug_img_raws):.2f} GB"
          f"  ({n_orig} originals loaded lazily from disk)")
    return PrecomputedDataset(dataset, cls_feats, patch_feats, orig_indices, aug_img_raws)


class PrecomputedDataset(Dataset):
    """In-memory backbone features with lazy img_raw loading for originals.

    __getitem__ returns (img_raw, cls_feat, patch_feat, orig_idx).
    cls_feats and patch_feats are in RAM for fast training.
    Original img_raws are loaded from disk on each access to save ~14 GB.
    Augmented img_raws are kept in RAM to stay consistent with cached features.
    """
    def __init__(self, patch_dataset, cls_feats, patch_feats, orig_indices, aug_img_raws):
        self.image_paths  = patch_dataset.image_paths
        self.n_orig       = patch_dataset.n_orig
        self.to_tensor    = patch_dataset.to_tensor
        self.aug_img_raws = aug_img_raws   # [n_aug, 3, H, W] — augmented samples only
        self.cls_feats    = cls_feats
        self.patch_feats  = patch_feats
        self.orig_indices = orig_indices

    def __len__(self):
        return len(self.orig_indices)

    def __getitem__(self, idx):
        if idx < self.n_orig:
            img_raw = self.to_tensor(Image.open(self.image_paths[idx]).convert('RGB'))
        else:
            img_raw = self.aug_img_raws[idx - self.n_orig]
        return (img_raw, self.cls_feats[idx], self.patch_feats[idx], self.orig_indices[idx])


def ssim_loss(pred, target, window_size=5):
    """
    1 − mean SSIM, computed per channel then averaged.
    pred, target : [N, C, H, W] in [0, 1]
    """
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = window_size // 2
    losses = []
    for c in range(pred.shape[1]):
        p, t = pred[:, c:c+1], target[:, c:c+1]
        mu_p  = F.avg_pool2d(p,    window_size, stride=1, padding=pad)
        mu_t  = F.avg_pool2d(t,    window_size, stride=1, padding=pad)
        sig_p = F.avg_pool2d(p**2, window_size, stride=1, padding=pad) - mu_p**2
        sig_t = F.avg_pool2d(t**2, window_size, stride=1, padding=pad) - mu_t**2
        sig_pt= F.avg_pool2d(p*t,  window_size, stride=1, padding=pad) - mu_p * mu_t
        ssim  = ((2*mu_p*mu_t + C1) * (2*sig_pt + C2)) / \
                ((mu_p**2 + mu_t**2 + C1) * (sig_p + sig_t + C2))
        losses.append((1 - ssim).mean())
    return torch.stack(losses).mean()


# ============================================================================
# PHASE 0 — PRETRAIN AUTOENCODER
# ============================================================================
def pretrain_autoencoder(cls_projector,
                         patch_decoder, loader,
                         epochs, lr, lambda_ssim, device, step_offset=0):
    """
    Pretrain both branches using reconstruction loss only.

    CLS branch  : CLSProjector output vs backbone CLS features (MSE) — no decoder needed
                  since latent_dim == dino_dim; encourages near-identity init before SVDD.
    Patch branch: DINOv2 patch tokens → PatchDecoder → reconstruct full image (MSE + SSIM)

    Initialises the CLS projector and patch decoder before Phase 1 K-Means.
    """
    opt_cls   = torch.optim.Adam(cls_projector.parameters(),  lr=lr)
    opt_recon = torch.optim.Adam(patch_decoder.parameters(),  lr=lr)
    cls_projector.train(); patch_decoder.train()
    print("\n" + "="*60)
    print(f"Phase 0: Pretraining projectors + patch decoder ({epochs} epochs)")
    print("="*60)

    for epoch in range(epochs):
        cls_total = patch_total = 0.0
        for img_raw, cls_feat, patch_feats, _ in loader:
            img_raw      = img_raw.to(device)
            cls_feat     = cls_feat.to(device)
            patch_feats  = patch_feats.to(device)

            # CLS branch — project stays in backbone space; minimise drift from cls_feat
            z_cls    = cls_projector(cls_feat)           # [B, dino_dim]
            loss_cls = F.mse_loss(z_cls, cls_feat)
            opt_cls.zero_grad(); loss_cls.backward(); opt_cls.step()

            # Patch branch — reconstruct full image directly from DINOv2 patch tokens
            x_hat      = patch_decoder(patch_feats)         # [B, 3, 518, 518]
            loss_patch = F.mse_loss(x_hat, img_raw) + lambda_ssim * ssim_loss(x_hat, img_raw)
            opt_recon.zero_grad(); loss_patch.backward(); opt_recon.step()
            cls_total   += loss_cls.item()
            patch_total += loss_patch.item()

        n = len(loader)
        avg_cls   = cls_total   / n
        avg_patch = patch_total / n
        avg_total = avg_cls + avg_patch
        print(f"  Epoch [{epoch+1}/{epochs}]  CLS: {avg_cls:.6f}  Patch: {avg_patch:.6f}")
        wandb.log({
            "phase":            0,
            "phase_name":       "pretrain",
            "epoch":            epoch + 1,
            "loss/cls_recon":   avg_cls,
            "loss/patch_recon": avg_patch,
            "loss/total":       avg_total,
        }, step=step_offset + epoch)
    print("Pretrain complete.")


# ============================================================================
# PHASE 1 — INITIALIZATION
# ============================================================================
def initialize_svdd(cls_projector, init_loader, K, nu, eta, device):
    """
    Collect CLS projected features from all training images, then run a single
    K-Means to find cluster centers and initial radii.

    Returns:
      centers     : [K, d]   float32
      radii_0     : [K]      float32
      radii_final : [K]      float32  (= eta * radii_0)
      assignments : [N]      int32    (one cluster label per image)
    """
    cls_projector.eval()
    print("\n" + "="*60)
    print(f"Phase 1: K-Means initialization (K={K})")
    print("="*60)

    all_cls, all_idx = [], []
    for _, cls_feat, _, idx in init_loader:
        cls_feat = cls_feat.to(device)
        with torch.no_grad():
            z_cls = cls_projector(cls_feat)   # [B, d]
        all_cls.append(z_cls.cpu().numpy())
        all_idx.extend(idx.tolist())

    all_cls = np.concatenate(all_cls, axis=0)   # [N, d]
    order   = np.argsort(all_idx)
    all_cls = all_cls[order]
    N, d    = all_cls.shape
    print(f"  Collected {N} images × {d}-dim CLS features")

    print(f"  Running K-Means (K={K}) on CLS features...")
    km          = KMeans(n_clusters=K, random_state=42, n_init=5, max_iter=100)
    labels      = km.fit_predict(all_cls)
    centers     = km.cluster_centers_.astype(np.float32)   # [K, d]
    radii_0     = np.zeros(K, dtype=np.float32)
    assignments = labels.astype(np.int32)                  # [N]

    for k in range(K):
        mask = labels == k
        if mask.sum() == 0:
            continue
        dists        = np.linalg.norm(all_cls[mask] - centers[k], axis=1)
        radii_0[k]   = np.quantile(dists, 1.0 - nu)

    radii_final = eta * radii_0
    print("  Initialization complete.")
    return centers, radii_0, radii_final, assignments


# ============================================================================
# PHASE 2 — TRAIN SVDD
# ============================================================================
def train_svdd(dino_model, cls_projector, patch_decoder, loader,
               centers, radii_0, radii_final, assignments,
               epochs, lr, lambda_ssim, nu, device, phase_label="Phase 2: Joint SVDD training",
               anneal=True, phase_num=2, step_offset=0,
               eval_cache=None, eval_path_gt_pairs=None, eval_pixel_freq=5):
    """
    Fine-tune CLSProjector (SVDD) + PatchDecoder (reconstruction):
      L_SVDD  = mean_i [ max(0, ||z_cls_i - c_{k_i}||² - R_{k_i}(t)²) ]
      L_recon = L_MSE + L_SSIM  (image reconstruction from DINOv2 patch tokens)

    Each branch has its own optimizer to decouple gradient scales:
      opt_svdd  updates CLSProjector  at lr
      opt_recon updates PatchDecoder  at lr * 0.01

    Radii anneal: R(t) = (1-σ) * R^(0) + σ * R^(final),  σ = t / (T-1)
    Cluster assignments k_i are FIXED from Phase 1 (one per image).
    """
    opt_svdd  = torch.optim.Adam(cls_projector.parameters(), lr=lr)
    opt_recon = torch.optim.Adam(patch_decoder.parameters(), lr=lr)
    cls_projector.train(); patch_decoder.train()

    c_t  = torch.tensor(centers,     device=device, dtype=torch.float32)  # [K, d]
    r0_t = torch.tensor(radii_0,     device=device, dtype=torch.float32)  # [K]
    rf_t = torch.tensor(radii_final, device=device, dtype=torch.float32)  # [K]

    print("\n" + "="*60)
    print(f"{phase_label} ({epochs} epochs)")
    print("="*60)
    for epoch in range(epochs):
        sigma = (epoch / max(epochs - 1, 1)) if anneal else 1.0
        R_t   = (1 - sigma) * r0_t + sigma * rf_t   # [K] radii (annealed or fixed at R_final)

        svdd_sum = recon_sum = 0.0
        trimmed_samples = total_samples = 0
        for img_raw, cls_feat, patch_feats, idx in loader:
            img_raw     = img_raw.to(device)
            cls_feat    = cls_feat.to(device)
            patch_feats = patch_feats.to(device)
            B           = img_raw.shape[0]

            # CLS SVDD — gradients flow into cls_projector
            z_cls = cls_projector(cls_feat)                                            # [B, d]
            k_i   = torch.tensor(assignments[idx.numpy()], device=device, dtype=torch.long)  # [B]
            c_i   = c_t[k_i]                                                           # [B, d]
            r_i   = R_t[k_i]                                                           # [B]

            dist_sq = (z_cls - c_i).pow(2).sum(-1)                                    # [B]  eq.(10)
            hinge   = torch.clamp(dist_sq - r_i.pow(2), min=0)                        # [B]  eq.(12)

            # Trimming: n_to_trim = nu * |cluster| samples are suppressed, but only
            # chosen from violators (dist_sq > R²). Non-violators are never trimmed.
            # If n_to_trim exceeds the number of violators, all violators are trimmed.
            weights = torch.ones(B, device=device)
            for k in range(len(centers)):
                mask_k     = k_i == k
                n_k        = mask_k.sum().item()
                if n_k == 0:
                    continue
                r_k_sq     = R_t[k].pow(2)
                violators  = mask_k & (dist_sq.detach() > r_k_sq)
                n_violators = violators.sum().item()
                if n_violators == 0:
                    continue
                n_to_trim  = min(round(nu * n_k), n_violators)
                if n_to_trim == 0:
                    continue
                # Pick the top n_to_trim violators by distance
                topk_vals  = torch.topk(dist_sq[violators].detach(), n_to_trim).values
                threshold  = topk_vals[-1]   # smallest of the top-k
                weights[violators & (dist_sq.detach() >= threshold)] = 0.0

            loss_svdd = (weights * hinge).mean()

            # SVDD branch — only CLSProjector updated
            opt_svdd.zero_grad(); loss_svdd.backward(); opt_svdd.step()

            # Patch reconstruction — only PatchDecoder updated
            x_hat      = patch_decoder(patch_feats)         # [B, 3, 518, 518]
            loss_recon = F.mse_loss(x_hat, img_raw) + lambda_ssim * ssim_loss(x_hat, img_raw)
            opt_recon.zero_grad(); loss_recon.backward(); opt_recon.step()

            svdd_sum        += loss_svdd.item()
            recon_sum       += loss_recon.item()
            trimmed_samples += int((weights == 0).sum().item())
            total_samples   += B

        n             = len(loader)
        avg_svdd      = svdd_sum  / n
        avg_recon     = recon_sum / n
        avg_total     = avg_svdd  + avg_recon
        pct_trimmed   = 100.0 * trimmed_samples / max(total_samples, 1)
        R_np          = R_t.cpu().numpy()

        sigma_str = f"  σ(t): {sigma:.3f}" if anneal else ""
        print(f"  Epoch [{epoch+1}/{epochs}]  "
              f"SVDD: {avg_svdd:.4f}  "
              f"Recon: {avg_recon:.4f}  "
              f"Total: {avg_total:.4f}  "
              f"Trimmed: {pct_trimmed:.1f}%"
              f"{sigma_str}")

        log_dict = {
            "phase":              phase_num,
            "phase_name":         "svdd_train" if anneal else "finetune",
            "epoch":              epoch + 1,
            "loss/svdd":          avg_svdd,
            "loss/recon":         avg_recon,
            "loss/total":         avg_total,
            "train/pct_trimmed":  pct_trimmed,
            "train/n_trimmed":    trimmed_samples,
        }
        if anneal:
            log_dict["annealing/sigma"]  = sigma
            log_dict["annealing/R_mean"] = float(R_np.mean())
            log_dict["annealing/R_min"]  = float(R_np.min())
            log_dict["annealing/R_max"]  = float(R_np.max())
        # per-cluster current radii
        for k, r_val in enumerate(R_np):
            log_dict[f"radii/cluster_{k}"] = float(r_val)

        # ---- Per-epoch image-level eval (fast: backbone cached, only projector runs) ----
        # Metrics are computed per-class (per MVTec category) then averaged.
        # This is the standard MVTec protocol: AUROC(bottle), AUROC(cable), ...
        # → mean AUROC = average of those, not a single pooled value.
        if eval_cache is not None:
            cls_projector.eval()
            with torch.no_grad():
                z_ev = cls_projector(eval_cache['cls_feats'].to(device))     # [N, d]
                d_ev = (z_ev.unsqueeze(1) - c_t.unsqueeze(0)).norm(dim=-1).min(dim=-1).values
                s_ev = d_ev.cpu().numpy()
            cls_projector.train()

            y_ev    = eval_cache['img_labels']
            cats_ev = eval_cache['img_categories']
            unique_cats = [c for c in np.unique(cats_ev) if c != '']

            per_auroc, per_auprc, per_f1 = [], [], []
            for cat in unique_cats:
                m = cats_ev == cat
                y_c, s_c = y_ev[m], s_ev[m]
                if y_c.sum() == 0 or (1 - y_c).sum() == 0:
                    continue
                per_auroc.append(float(roc_auc_score(y_c, s_c)))
                per_auprc.append(float(average_precision_score(y_c, s_c)))
                p_c, r_c, _ = precision_recall_curve(y_c, s_c)
                per_f1.append(float((2 * p_c * r_c / (p_c + r_c + 1e-8)).max()))

            if per_auroc:
                log_dict['eval/mean_auroc']  = float(np.mean(per_auroc))
                log_dict['eval/mean_auprc']  = float(np.mean(per_auprc))
                log_dict['eval/mean_f1_max'] = float(np.mean(per_f1))

        # ---- Pixel-level eval every eval_pixel_freq epochs (runs full decoder) ----------
        if eval_path_gt_pairs and eval_pixel_freq > 0 and (epoch + 1) % eval_pixel_freq == 0:
            px = evaluate_pixel_level(dino_model, patch_decoder,
                                      eval_path_gt_pairs, device, n_viz=4)
            patch_decoder.train()
            if 'pixel_auroc' in px:
                log_dict['eval/pixel_auroc'] = px['pixel_auroc']
                log_dict['eval/pixel_auprc'] = px['pixel_auprc']
            if 'image_auroc_recon' in px:
                log_dict['eval/image_auroc_recon'] = px['image_auroc_recon']
                log_dict['eval/image_auprc_recon'] = px['image_auprc_recon']
            if 'wandb_pixel_panel' in px:
                log_dict['eval/pixel_viz'] = px['wandb_pixel_panel']

        wandb.log(log_dict, step=step_offset + epoch)

    print("SVDD training complete.")


# ============================================================================
# INFERENCE
# ============================================================================
@torch.no_grad()
def compute_anomaly_scores(dino_model, cls_projector, centers, loader, device):
    """
    For each test image:
      s(x) = min_k ||z_cls − c_k||₂   (distance from CLS latent to nearest cluster center)

    Returns scores [N], dataset indices [N].
    """
    cls_projector.eval()
    c_t = torch.tensor(centers, device=device, dtype=torch.float32)  # [K, d]

    all_scores, all_idx = [], []
    for _, dino_input, idx in loader:
        cls_feat, _ = get_backbone_features(dino_model, dino_input, device)  # [B, D]
        z_cls = cls_projector(cls_feat)                                        # [B, d]

        dists  = (z_cls.unsqueeze(1) - c_t.unsqueeze(0)).norm(dim=-1)   # [B, K]
        scores, _ = dists.min(dim=-1)                                    # [B]

        all_scores.append(scores.cpu().numpy())
        all_idx.extend(idx.tolist())

    return np.concatenate(all_scores), np.array(all_idx)


# ============================================================================
# EVALUATION
# ============================================================================
@torch.no_grad()
def build_eval_cache(dino_model, normal_paths, anomaly_paths, device, batch_size=32,
                     normal_categories=None, anomaly_categories=None):
    """
    Pre-extract frozen backbone CLS features for all eval images.
    Called once before training; reused every epoch since the backbone never updates.

    normal_categories / anomaly_categories : optional list of strings (one per path)
        e.g. ['bottle', 'bottle', ..., 'cable', ...]
        When provided, per-category AUROC/AUPRC/F1 are computed each epoch.

    Returns dict with:
        cls_feats      : FloatTensor [N, D]
        img_labels     : int array   [N]   (0=normal, 1=anomaly)
        img_categories : str array   [N]   ('' if not provided)
    """
    all_paths = normal_paths + anomaly_paths
    y_true    = np.array([0]*len(normal_paths) + [1]*len(anomaly_paths), dtype=np.int32)

    if normal_categories is not None and anomaly_categories is not None:
        all_cats = np.array(list(normal_categories) + list(anomaly_categories), dtype=object)
    else:
        all_cats = np.array([''] * len(all_paths), dtype=object)

    ds     = PatchDataset(all_paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)

    all_cls, all_idx = [], []
    for _, dino_input, idx in loader:
        cls_feat, _ = get_backbone_features(dino_model, dino_input, device)
        all_cls.append(cls_feat.cpu())
        all_idx.extend(idx.tolist())

    order   = np.argsort(all_idx)
    all_cls = torch.cat(all_cls, dim=0)[order]   # [N, D] in original order
    all_cats = all_cats[order]
    print(f"  Eval cache built: {len(normal_paths)} normal + {len(anomaly_paths)} anomaly images")
    return {'cls_feats': all_cls, 'img_labels': y_true, 'img_categories': all_cats}


@torch.no_grad()
def evaluate_image_level(dino_model, cls_projector, centers,
                          normal_paths, anomaly_paths, device, batch_size=16):
    """
    Image-level AUROC / AUPRC / F1-max using min CLS-distance to cluster centers.
    normal_paths  → label 0 (good)
    anomaly_paths → label 1 (defect)
    """
    all_paths = normal_paths + anomaly_paths
    y_true    = np.array([0] * len(normal_paths) + [1] * len(anomaly_paths), dtype=np.int32)

    ds     = PatchDataset(all_paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)

    scores, idxs = compute_anomaly_scores(dino_model, cls_projector, centers, loader, device)
    scores = scores[np.argsort(idxs)]   # restore dataset order

    auroc  = float(roc_auc_score(y_true, scores))
    auprc  = float(average_precision_score(y_true, scores))
    prec, rec, _ = precision_recall_curve(y_true, scores)
    f1_max = float((2 * prec * rec / (prec + rec + 1e-8)).max())

    return {'auroc': auroc, 'auprc': auprc, 'f1_max': f1_max}


@torch.no_grad()
def evaluate_pixel_level(dino_model, patch_decoder,
                          path_gt_pairs, device, n_viz=6):
    """
    Pixel-level AUROC / AUPRC using per-pixel reconstruction MSE as anomaly score.
    Also computes image-level AUROC using max(error_map) per image.
    Generates a wandb visualization panel (original | recon | error | GT mask).

    path_gt_pairs : list of (image_path, gt_dir) tuples.
                    gt_dir is the folder containing <stem>_mask.png for that image.
                    Images whose GT mask is missing are counted as normal (label 0).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    patch_decoder.eval()

    raw_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
    ])
    dino_norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    gt_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
    ])

    pixel_scores, pixel_labels = [], []
    img_max_scores, img_labels = [], []
    viz_data = []

    for path, gt_dir in path_gt_pairs:
        stem    = os.path.splitext(os.path.basename(path))[0]
        img_pil = Image.open(path).convert('RGB')
        img_raw = raw_tf(img_pil)                                  # [3, 224, 224]
        dino_in = dino_norm(img_raw).unsqueeze(0).to(device)

        feats       = dino_model(dino_in)                           # [1, 257, D]
        patch_feats = feats[:, 1:, :]                              # [1, 256, D]

        recon_t = patch_decoder(patch_feats).squeeze(0).cpu()      # [3, 224, 224]

        error_map = ((recon_t - img_raw) ** 2).mean(dim=0).numpy()  # [224, 224]

        # GT mask — look inside the per-image gt_dir
        mask_path = os.path.join(gt_dir, f"{stem}_mask.png")
        gt_mask   = None
        if os.path.exists(mask_path):
            m       = Image.open(mask_path).convert('L')
            gt_mask = (gt_tf(m).squeeze().numpy() > 0.5).astype(np.float32)

        img_max_scores.append(float(error_map.max()))
        img_labels.append(1 if (gt_mask is not None and gt_mask.max() > 0) else 0)

        if gt_mask is not None:
            pixel_scores.append(error_map.ravel())
            pixel_labels.append(gt_mask.ravel())

        if len(viz_data) < n_viz:
            viz_data.append({
                'stem':      stem,
                'original':  img_raw.permute(1, 2, 0).numpy(),
                'recon':     np.clip(recon_t.permute(1, 2, 0).numpy(), 0, 1),
                'error_map': error_map,
                'gt_mask':   gt_mask,
            })

    out = {}

    if pixel_scores:
        px_s = np.concatenate(pixel_scores)
        px_l = np.concatenate(pixel_labels)
        out['pixel_auroc'] = float(roc_auc_score(px_l, px_s))
        out['pixel_auprc'] = float(average_precision_score(px_l, px_s))

    il = np.array(img_labels)
    is_ = np.array(img_max_scores)
    if il.sum() > 0 and (1 - il).sum() > 0:
        out['image_auroc_recon'] = float(roc_auc_score(il, is_))
        out['image_auprc_recon'] = float(average_precision_score(il, is_))

    # Visualization panel
    if viz_data:
        n    = len(viz_data)
        vmax = max(r['error_map'].max() for r in viz_data)
        fig, axes = plt.subplots(n, 4, figsize=(14, 3.5 * n))
        if n == 1:
            axes = axes[np.newaxis, :]
        for j, title in enumerate(['Original', 'Reconstruction', 'Error Map', 'GT Mask']):
            axes[0, j].set_title(title, fontweight='bold', fontsize=10)
        for i, r in enumerate(viz_data):
            axes[i, 0].imshow(r['original'])
            axes[i, 0].set_ylabel(r['stem'], fontsize=7)
            axes[i, 1].imshow(r['recon'])
            axes[i, 2].imshow(r['error_map'], cmap='hot', vmin=0, vmax=vmax)
            if r['gt_mask'] is not None:
                axes[i, 3].imshow(r['gt_mask'], cmap='gray', vmin=0, vmax=1)
            else:
                axes[i, 3].text(0.5, 0.5, 'no GT', ha='center', va='center',
                                transform=axes[i, 3].transAxes, fontsize=9)
            for j in range(4):
                axes[i, j].axis('off')
        plt.tight_layout()
        out['wandb_pixel_panel'] = wandb.Image(fig, caption="Pixel-level reconstruction error")
        plt.close(fig)

    return out


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Position-Specific Patch-Based Multi-DSVDD")

    # Paths
    parser.add_argument("--data_dirs",    type=str, nargs='+', default=None,
                        help="One or more training directories (space-separated). "
                             "Takes priority over --train_folder / --mvtec_all.")
    parser.add_argument("--train_folder", type=str,
                        default='/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images/Outdoor_Training/Multi_Cluster_Clean_CP/class1',
                        help="Single training directory. Ignored when --data_dirs is set.")
    parser.add_argument("--mvtec_root",   type=str,
                        default='/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images/mvtec_anomaly_detection',
                        help="Root of the MVTec dataset. Used only with --mvtec_all.")
    parser.add_argument("--category",     type=str, default=None,
                        help="MVTec category (e.g. 'bottle'). "
                             "Sets train_folder to <mvtec_root>/<category>/train/good.")
    parser.add_argument("--mvtec_all",    action="store_true",
                        help="Combine all 15 MVTec categories into one training set.")
    parser.add_argument("--test_folder",  type=str, default=None,
                        help="Optional: run inference on this folder after training.")
    parser.add_argument("--eval_normal_dir",  type=str, default=None,
                        help="Folder of NORMAL test images for image-level AUROC evaluation.")
    parser.add_argument("--eval_anomaly_dir", type=str, default=None,
                        help="Folder of ANOMALOUS test images for image-level AUROC evaluation.")
    parser.add_argument("--eval_gt_dir",      type=str, default=None,
                        help="Folder of GT masks (<stem>_mask.png) for pixel-level AUROC evaluation. "
                             "Used together with --eval_anomaly_dir.")
    parser.add_argument("--eval_mvtec_root",  type=str, default=None,
                        help="MVTec root dir. Automatically discovers all categories and builds "
                             "normal/anomaly/GT paths for both image-level and pixel-level eval. "
                             "Overrides --eval_normal_dir / --eval_anomaly_dir / --eval_gt_dir.")
    parser.add_argument("--save_dir",     type=str,
                        default='/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models')

    # Hyperparameters
    parser.add_argument("--backbone",        type=str,   default='vitl14',
                        choices=['vits14', 'vitb14', 'vitl14', 'vitg14'],
                        help="DINOv2 backbone size.")
    parser.add_argument("--K",               type=int,   default=None,
                        help="Clusters per patch position. Defaults to the number of "
                             "training categories (1 for single folder, 15 for --mvtec_all).")
    parser.add_argument("--nu",              type=float, default=0.1,  help="Outlier fraction for initial radius")
    parser.add_argument("--eta",             type=float, default=0.5,  help="Shrink factor: R_final = eta * R_0")
    parser.add_argument("--kappa",           type=int,   default=32,   help="Top-κ patches for anomaly score (inference only)")
    parser.add_argument("--latent_dim",      type=int,   default=None, help="Projector output dimension (default: same as backbone dim)")
    parser.add_argument("--pretrain_epochs",  type=int,   default=10,   help="Epochs for Phase 0 autoencoder pretraining")
    parser.add_argument("--svdd_epochs",      type=int,   default=20)
    parser.add_argument("--finetune_epochs",  type=int,   default=0,
                        help="Extra fine-tune epochs after Phase 2 with radii fixed at R_final.")
    parser.add_argument("--batch_size",       type=int,   default=256)
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--ssim_weight",     type=float, default=1.0)
    parser.add_argument("--aug_copies",      type=float, default=0.0,
                        help="Fraction of extra augmented images added to the training set.")
    parser.add_argument("--aug_strength",    type=str,   default='strong', choices=['weak', 'strong', 'defect'],
                        help="Augmentation strength: 'weak', 'strong', or 'defect' (scratches/stains/blur patches).")

    args = parser.parse_args()

    MVTEC_CATEGORIES = [
        "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
        "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
        "transistor", "wood", "zipper",
    ]
    TRAIN_FOLDER    = args.train_folder
    TRAIN_FOLDERS   = None   # None → use TRAIN_FOLDER; list → combine multiple folders
    if args.data_dirs is not None:
        TRAIN_FOLDERS  = args.data_dirs
        num_categories = len(args.data_dirs)
    elif args.mvtec_all:
        TRAIN_FOLDERS  = [os.path.join(args.mvtec_root, cat, "train", "good")
                          for cat in MVTEC_CATEGORIES]
        num_categories = len(MVTEC_CATEGORIES)
    elif args.category is not None:
        TRAIN_FOLDER   = os.path.join(args.mvtec_root, args.category, "train", "good")
        num_categories = 1
    else:
        num_categories = 1
    TEST_FOLDER     = args.test_folder
    K               = args.K if args.K is not None else num_categories
    NU              = args.nu
    ETA             = args.eta
    KAPPA           = args.kappa
    LATENT_DIM      = args.latent_dim   # resolved to dino_dim below after backbone loads
    PRETRAIN_EPOCHS  = args.pretrain_epochs
    SVDD_EPOCHS      = args.svdd_epochs
    FINETUNE_EPOCHS  = args.finetune_epochs
    BATCH_SIZE       = args.batch_size
    LR               = args.lr
    LAMBDA_SSIM      = args.ssim_weight
    AUG_COPIES       = args.aug_copies
    AUG_STRENGTH     = args.aug_strength

    os.makedirs(args.save_dir, exist_ok=True)
    run_tag   = f"{args.backbone}_K{K}_nu{NU}_eta{ETA}"
    if args.data_dirs is not None:
        cat_prefix = f"data_dirs{len(args.data_dirs)}_"
    elif args.mvtec_all:
        cat_prefix = "mvtec_all_"
    elif args.category is not None:
        cat_prefix = f"{args.category}_"
    else:
        cat_prefix = ""
    SAVE_PATH = os.path.join(args.save_dir, f"clssvdd_patchrecon_{cat_prefix}{run_tag}.pth")

    print("\n" + "="*60)
    print(f"RUN: {run_tag}")
    print(f"  K={K}  nu={NU}  eta={ETA}")
    print(f"  latent_dim={LATENT_DIM}  kappa={KAPPA} (inference only)")
    print(f"  pretrain_epochs={PRETRAIN_EPOCHS}  svdd_epochs={SVDD_EPOCHS}")
    print(f"  save → {SAVE_PATH}")
    print("="*60 + "\n")

    wandb.init(
        project="ClsSVDD",
        name=run_tag,
        config={
            "backbone":        args.backbone,
            "K":               K,
            "nu":              NU,
            "eta":             ETA,
            "lambda_ssim":     LAMBDA_SSIM,
            "latent_dim":      LATENT_DIM,
            "kappa":           KAPPA,
            "pretrain_epochs": PRETRAIN_EPOCHS,
            "svdd_epochs":     SVDD_EPOCHS,
            "finetune_epochs": FINETUNE_EPOCHS,
            "batch_size":      BATCH_SIZE,
            "lr":              LR,
            "aug_copies":      AUG_COPIES,
            "aug_strength":    AUG_STRENGTH,
            "n_train_images":  None,   # filled in after dataset is built
            "save_path":       SAVE_PATH,
        },
    )

    # ---- Device --------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    print(f"Using device: {device}")

    # ---- DINOv2 backbone (frozen) --------------------------------------------
    # img_size=518 is the native DINOv2 resolution — no positional embedding interpolation.
    # global_pool='' returns full token sequence [B, N+1, D]: CLS at 0, patches at 1:.
    BACKBONE_CFG = {
        'vits14': ('vit_small_patch14_dinov2.lvd142m', 384),
        'vitb14': ('vit_base_patch14_dinov2.lvd142m',  768),
        'vitl14': ('vit_large_patch14_dinov2.lvd142m', 1024),
        'vitg14': ('vit_giant_patch14_dinov2.lvd142m', 1536),
    }
    timm_name, dino_dim = BACKBONE_CFG[args.backbone]
    print(f"Loading DINOv2 backbone: {args.backbone}  (dim={dino_dim})")
    _backbone = timm.create_model(
        timm_name, pretrained=True,
        num_classes=0, global_pool=''
    ).to(device).eval()
    for param in _backbone.parameters():
        param.requires_grad_(False)
    print("DINOv2 loaded and frozen.")
    LATENT_DIM = LATENT_DIM if LATENT_DIM is not None else dino_dim

    # ---- Projectors + Decoders -----------------------------------------------
    cls_projector = CLSProjector(in_dim=dino_dim, latent_dim=LATENT_DIM).to(device)
    patch_decoder = PatchMLPDecoder(latent_dim=dino_dim).to(device)

    # ---- Multi-GPU -----------------------------------------------------------
    n_gpus = torch.cuda.device_count()
    print(f"GPUs available: {n_gpus}")
    dino_model    = nn.DataParallel(DINOWrapper(_backbone)) if n_gpus > 1 else DINOWrapper(_backbone)
    cls_projector = nn.DataParallel(cls_projector)          if n_gpus > 1 else cls_projector
    patch_decoder = nn.DataParallel(patch_decoder)          if n_gpus > 1 else patch_decoder
    wandb.watch(
        [cls_projector, patch_decoder],
        log="all",          # log gradients + parameters
        log_freq=50,        # every 50 optimizer steps
        log_graph=False,
    )

    # ---- Data ----------------------------------------------------------------
    def get_paths(folder, exts=(".png", ".jpg", ".jpeg")):
        paths = []
        for root, _, files in os.walk(folder):
            for f in files:
                if f.lower().endswith(exts):
                    paths.append(os.path.join(root, f))
        return sorted(paths)

    if TRAIN_FOLDERS is not None:
        train_paths = []
        for folder in TRAIN_FOLDERS:
            folder_paths = get_paths(folder)
            print(f"  {folder}: {len(folder_paths)} images")
            train_paths.extend(folder_paths)
        train_paths = sorted(train_paths)
    else:
        train_paths = get_paths(TRAIN_FOLDER)
    n_base = len(train_paths)
    n_aug  = int(n_base * AUG_COPIES)
    print(f"Base samples: {n_base}  |  Training samples (orig+aug): {n_base + n_aug}")
    wandb.config.update({"n_train_images": n_base, "n_train_with_aug": n_base + n_aug},
                        allow_val_change=True)

    # Pre-compute backbone features once — backbone is frozen so features never change.
    # Augmented copies are materialised here (one fixed augmentation per copy),
    # then cached alongside the original images. Training loops never call the backbone.
    # init_loader uses only the first n_base entries (originals, no aug) via Subset —
    # avoids a second backbone pass and halves peak RAM usage.
    print("\nPre-computing backbone features (one-time cost) …")
    raw_train_ds    = PatchDataset(train_paths, aug_copies=AUG_COPIES, aug_strength=AUG_STRENGTH)
    cached_train_ds = precompute_features(dino_model, raw_train_ds, device, batch_size=BATCH_SIZE)
    cached_orig_ds  = torch.utils.data.Subset(cached_train_ds, range(n_base))
    # num_workers=0: data already in RAM, multiprocessing overhead isn't worth it
    train_loader = DataLoader(cached_train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    init_loader  = DataLoader(cached_orig_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # ---- Build eval path lists -----------------------------------------------
    eval_normal_paths  = []
    eval_anomaly_paths = []
    eval_path_gt_pairs = []
    eval_normal_cats   = []   # category label per normal image
    eval_anomaly_cats  = []   # category label per anomaly image

    if args.eval_mvtec_root:
        mvtec_root = args.eval_mvtec_root
        cats = sorted([
            d for d in os.listdir(mvtec_root)
            if os.path.isdir(os.path.join(mvtec_root, d, 'train', 'good'))
        ])
        print(f"\nMVTec eval — {len(cats)} categories: {cats}")
        for cat in cats:
            normal_dir = os.path.join(mvtec_root, cat, 'test', 'good')
            if os.path.isdir(normal_dir):
                n_paths = get_paths(normal_dir)
                eval_normal_paths.extend(n_paths)
                eval_normal_cats.extend([cat] * len(n_paths))
            test_base = os.path.join(mvtec_root, cat, 'test')
            gt_base   = os.path.join(mvtec_root, cat, 'ground_truth')
            for anom in sorted(os.listdir(test_base)):
                anom_dir = os.path.join(test_base, anom)
                gt_dir_a = os.path.join(gt_base, anom)
                if anom == 'good' or not os.path.isdir(anom_dir):
                    continue
                anom_paths = get_paths(anom_dir)
                eval_anomaly_paths.extend(anom_paths)
                eval_anomaly_cats.extend([cat] * len(anom_paths))
                for p in anom_paths:
                    eval_path_gt_pairs.append((p, gt_dir_a))
        print(f"  normal: {len(eval_normal_paths)}  anomaly: {len(eval_anomaly_paths)}")
    elif args.eval_normal_dir or args.eval_anomaly_dir:
        if args.eval_normal_dir:
            eval_normal_paths  = get_paths(args.eval_normal_dir)
            eval_normal_cats   = ['eval'] * len(eval_normal_paths)
        if args.eval_anomaly_dir:
            eval_anomaly_paths = get_paths(args.eval_anomaly_dir)
            eval_anomaly_cats  = ['eval'] * len(eval_anomaly_paths)
            _gt = args.eval_gt_dir or ''
            eval_path_gt_pairs = [(p, _gt) for p in eval_anomaly_paths]

    # ---- Pre-extract backbone CLS features for eval (once, backbone frozen) --
    eval_cache = None
    if eval_normal_paths and eval_anomaly_paths:
        print("\nBuilding eval cache (pre-extracting backbone CLS features)...")
        eval_cache = build_eval_cache(
            dino_model, eval_normal_paths, eval_anomaly_paths, device, batch_size=BATCH_SIZE,
            normal_categories=eval_normal_cats, anomaly_categories=eval_anomaly_cats,
        )

    # ---- Phase 0: Pretrain AE ------------------------------------------------
    pretrain_autoencoder(
        cls_projector, patch_decoder, train_loader,
        epochs=PRETRAIN_EPOCHS, lr=LR, lambda_ssim=LAMBDA_SSIM, device=device,
        step_offset=0,
    )

    # ---- Phase 1: Initialize -------------------------------------------------
    centers, radii_0, radii_final, assignments = initialize_svdd(
        cls_projector, init_loader, K=K, nu=NU, eta=ETA, device=device,
    )
    # Log Phase-1 cluster radii as a summary table
    radii_table = wandb.Table(columns=["cluster", "R_0", "R_final"])
    for k in range(K):
        radii_table.add_data(k, float(radii_0[k]), float(radii_final[k]))
    wandb.log({"phase1/cluster_radii": radii_table})

    # ---- Phase 2: Train SVDD -------------------------------------------------
    svdd_step_offset = PRETRAIN_EPOCHS
    train_svdd(
        dino_model, cls_projector, patch_decoder, train_loader,
        centers, radii_0, radii_final, assignments,
        epochs=SVDD_EPOCHS, lr=LR, lambda_ssim=LAMBDA_SSIM, nu=NU, device=device,
        phase_num=2, step_offset=svdd_step_offset,
        eval_cache=eval_cache, eval_path_gt_pairs=eval_path_gt_pairs,
    )

    # ---- Phase 3: Fine-tune with constant R_final (optional) -----------------
    if FINETUNE_EPOCHS > 0:
        ft_step_offset = PRETRAIN_EPOCHS + SVDD_EPOCHS
        train_svdd(
            dino_model, cls_projector, patch_decoder, train_loader,
            centers, radii_final, radii_final, assignments,
            epochs=FINETUNE_EPOCHS, lr=LR, lambda_ssim=LAMBDA_SSIM, nu=NU, device=device,
            phase_label="Phase 3: Fine-tuning at fixed R_final", anneal=False,
            phase_num=3, step_offset=ft_step_offset,
            eval_cache=eval_cache, eval_path_gt_pairs=eval_path_gt_pairs,
        )

    # ---- Save ----------------------------------------------------------------
    # Unwrap DataParallel so the checkpoint has no 'module.' prefix and loads
    # cleanly on any device (CPU, MPS, single GPU).
    def _unwrap(m): return m.module if isinstance(m, nn.DataParallel) else m
    torch.save({
        'cls_projector': _unwrap(cls_projector).state_dict(),
        'patch_decoder': _unwrap(patch_decoder).state_dict(),
        'centers':     centers,
        'radii_0':     radii_0,
        'radii_final': radii_final,
        'config': {'K': K, 'NU': NU, 'ETA': ETA, 'KAPPA': KAPPA, 'LATENT_DIM': LATENT_DIM,
                   'DINO_DIM': dino_dim, 'TIMM_MODEL': timm_name},
    }, SAVE_PATH)
    print(f"\nModel saved to: {SAVE_PATH}")

    # ---- Inference (optional) ------------------------------------------------
    if TEST_FOLDER is not None:
        test_paths  = get_paths(TEST_FOLDER)
        print(f"Test: {len(test_paths)} images")
        test_ds     = PatchDataset(test_paths)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

        scores, idxs = compute_anomaly_scores(
            dino_model, cls_projector, centers, test_loader, device=device,
        )
        print(f"\nAnomaly scores — min: {scores.min():.4f}  "
              f"max: {scores.max():.4f}  mean: {scores.mean():.4f}")
        print("Top 5 most anomalous images:")
        for rank, i in enumerate(np.argsort(scores)[::-1][:5]):
            print(f"  [{rank+1}] score={scores[i]:.4f}  {test_paths[idxs[i]]}")
    else:
        print("\nTEST_FOLDER is None — skipping inference.")

    # ---- Image-level evaluation (optional) ------------------------------------
    if eval_normal_paths and eval_anomaly_paths:
        print(f"\nImage-level eval — normal: {len(eval_normal_paths)}  anomaly: {len(eval_anomaly_paths)}")
        img_metrics = evaluate_image_level(
            dino_model, cls_projector, centers,
            eval_normal_paths, eval_anomaly_paths, device, batch_size=BATCH_SIZE,
        )
        print(f"  AUROC:   {img_metrics['auroc']:.4f}")
        print(f"  AUPRC:   {img_metrics['auprc']:.4f}")
        print(f"  F1-max:  {img_metrics['f1_max']:.4f}")
        wandb.log({
            "eval/image_auroc":  img_metrics['auroc'],
            "eval/image_auprc":  img_metrics['auprc'],
            "eval/image_f1_max": img_metrics['f1_max'],
        })
    else:
        print("\nNo eval dirs set — skipping image-level evaluation.")

    # ---- Pixel-level evaluation (optional) -----------------------------------
    if eval_path_gt_pairs:
        print(f"\nPixel-level eval — {len(eval_path_gt_pairs)} anomaly images")
        px_metrics = evaluate_pixel_level(
            dino_model, patch_decoder,
            eval_path_gt_pairs, device,
        )
        log_px = {}
        if 'pixel_auroc' in px_metrics:
            print(f"  Pixel AUROC:         {px_metrics['pixel_auroc']:.4f}")
            print(f"  Pixel AUPRC:         {px_metrics['pixel_auprc']:.4f}")
            log_px['eval/pixel_auroc'] = px_metrics['pixel_auroc']
            log_px['eval/pixel_auprc'] = px_metrics['pixel_auprc']
        if 'image_auroc_recon' in px_metrics:
            print(f"  Image AUROC (recon): {px_metrics['image_auroc_recon']:.4f}")
            print(f"  Image AUPRC (recon): {px_metrics['image_auprc_recon']:.4f}")
            log_px['eval/image_auroc_recon'] = px_metrics['image_auroc_recon']
            log_px['eval/image_auprc_recon'] = px_metrics['image_auprc_recon']
        if 'wandb_pixel_panel' in px_metrics:
            log_px['eval/pixel_viz'] = px_metrics['wandb_pixel_panel']
        if log_px:
            wandb.log(log_px)
    else:
        print("\nNo GT dirs set — skipping pixel-level evaluation.")

    wandb.finish()
