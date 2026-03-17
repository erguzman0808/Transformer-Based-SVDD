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
  backbone (frozen) : DINOv2  →  CLS token [B, 1, D]  +  patch tokens [B, 256, D]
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.cluster import KMeans
import timm
import wandb

# ============================================================================
# CONSTANTS
# ============================================================================
PATCH_SIZE  = 14
IMG_SIZE    = 224
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 256
DINO_DIM    = 384                              # dinov2_vits14 patch token dim

# ============================================================================
# ARCHITECTURE
# ============================================================================
class PatchProjector(nn.Module):
    """F: projects DINOv2 patch features within the same dimensionality as the backbone."""
    def __init__(self, in_dim=DINO_DIM, latent_dim=DINO_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
        )

    def forward(self, x):
        return self.net(x)   # [..., latent_dim]


class PatchDecoder(nn.Module):
    """F': reconstructs a 14×14×3 image patch from a latent vector."""
    def __init__(self, latent_dim=DINO_DIM, patch_size=PATCH_SIZE):
        super().__init__()
        self.patch_size = patch_size
        out_dim = 3 * patch_size * patch_size   # 588
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, z):
        # z: [N, latent_dim]
        return self.net(z).view(-1, 3, self.patch_size, self.patch_size)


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
# DATASET
# ============================================================================
class PatchDataset(Dataset):
    """
    Returns (img_raw [0,1], dino_normalized, original_dataset_index).

    aug_copies  : fraction of extra augmented images appended to the dataset.
                  e.g. 0.2 → adds 20% more images drawn (with replacement) from the
                  original set and augmented on-the-fly.
    aug_strength: 'weak' (flip + mild colour jitter) or
                  'strong' (flip + rotate + strong colour jitter + grayscale).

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
            if aug_strength == 'strong':
                self.aug_t = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                    transforms.RandomRotation(15),
                    transforms.RandomGrayscale(p=0.1),
                ])
            else:  # weak
                self.aug_t = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                ])
        else:
            self.aug_t = None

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
        img     = Image.open(path).convert('RGB')
        img_raw = self.to_tensor(img)
        if augment and self.aug_t is not None:
            img_raw = self.aug_t(img_raw)
        dino_in = self.dino_norm(img_raw)
        return img_raw, dino_in, orig_idx


# ============================================================================
# UTILITIES
# ============================================================================
def extract_image_patches(img_tensor):
    """
    Split image into non-overlapping patches.
    img_tensor : [B, 3, H, W]
    Returns    : [B, P, 3, PATCH_SIZE, PATCH_SIZE]
    """
    B, C, H, W = img_tensor.shape
    nH, nW = H // PATCH_SIZE, W // PATCH_SIZE
    x = img_tensor.unfold(2, PATCH_SIZE, PATCH_SIZE).unfold(3, PATCH_SIZE, PATCH_SIZE)
    return (x.permute(0, 2, 3, 1, 4, 5)
             .contiguous()
             .view(B, nH * nW, C, PATCH_SIZE, PATCH_SIZE))


def get_backbone_features(dino_model, dino_input, device):
    """
    Extract frozen DINOv2 CLS token and patch tokens, detached from the graph.
    Returns:
      cls_token    : [B, D]   — global image representation
      patch_tokens : [B, P, D] — per-patch spatial features
    """
    with torch.no_grad():
        feats = dino_model.forward_features(dino_input.to(device))
    cls_token    = feats[:, 0, :].detach()    # [B, D]
    patch_tokens = feats[:, 1:, :].detach()   # [B, P, D]
    return cls_token, patch_tokens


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
def pretrain_autoencoder(dino_model, cls_projector,
                         patch_projector, patch_decoder, loader,
                         epochs, lr, lambda_ssim, device, step_offset=0):
    """
    Pretrain both branches using reconstruction loss only.

    CLS branch  : CLSProjector output vs backbone CLS features (MSE) — no decoder needed
                  since latent_dim == dino_dim; encourages near-identity init before SVDD.
    Patch branch: PatchProjector → PatchDecoder → reconstruct image patches (MSE + SSIM)

    Initialises both projectors before Phase 1 K-Means.
    """
    opt = torch.optim.Adam(
        list(cls_projector.parameters()) +
        list(patch_projector.parameters()) + list(patch_decoder.parameters()), lr=lr
    )
    cls_projector.train()
    patch_projector.train(); patch_decoder.train()
    print("\n" + "="*60)
    print(f"Phase 0: Pretraining projectors + patch decoder ({epochs} epochs)")
    print("="*60)

    for epoch in range(epochs):
        cls_total = patch_total = 0.0
        for img_raw, dino_input, _ in loader:
            img_raw                  = img_raw.to(device)
            cls_feat, patch_feats    = get_backbone_features(dino_model, dino_input, device)
            B, P, _                  = patch_feats.shape

            # CLS branch — project stays in backbone space; minimise drift from cls_feat
            z_cls    = cls_projector(cls_feat)           # [B, dino_dim]
            loss_cls = F.mse_loss(z_cls, cls_feat)

            # Patch branch — reconstruct image patches
            z_patch     = patch_projector(patch_feats.reshape(B * P, -1))   # [B*P, d]
            x_hat       = patch_decoder(z_patch)                             # [B*P, 3, pH, pW]
            x_gt        = extract_image_patches(img_raw).view(B * P, 3, PATCH_SIZE, PATCH_SIZE)
            loss_patch  = F.mse_loss(x_hat, x_gt) + lambda_ssim * ssim_loss(x_hat, x_gt)

            loss = loss_cls + loss_patch
            opt.zero_grad(); loss.backward(); opt.step()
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
def initialize_svdd(dino_model, cls_projector, init_loader, K, nu, eta, device):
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
    for _, dino_input, idx in init_loader:
        cls_feat, _ = get_backbone_features(dino_model, dino_input, device)  # [B, D]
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
def train_svdd(dino_model, cls_projector, patch_projector, patch_decoder, loader,
               centers, radii_0, radii_final, assignments,
               epochs, lr, lambda_r, nu, device, phase_label="Phase 2: Joint SVDD training",
               anneal=True, phase_num=2, step_offset=0):
    """
    Fine-tune CLSProjector (SVDD) + PatchProjector + PatchDecoder (reconstruction):
      L_SVDD  = mean_i [ max(0, ||z_cls_i - c_{k_i}||² - R_{k_i}(t)²) ]
      L_recon = L_MSE + L_SSIM  (image patch reconstruction)
      L_total = L_SVDD + lambda_r * L_recon

    Radii anneal: R(t) = (1-σ) * R^(0) + σ * R^(final),  σ = t / (T-1)
    Cluster assignments k_i are FIXED from Phase 1 (one per image).
    """
    opt = torch.optim.Adam(
        list(cls_projector.parameters()) +
        list(patch_projector.parameters()) + list(patch_decoder.parameters()), lr=lr
    )
    cls_projector.train(); patch_projector.train(); patch_decoder.train()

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
        for img_raw, dino_input, idx in loader:
            img_raw                = img_raw.to(device)
            B                      = img_raw.shape[0]
            cls_feat, patch_feats  = get_backbone_features(dino_model, dino_input, device)

            # CLS SVDD — gradients flow into cls_projector
            z_cls = cls_projector(cls_feat)                                            # [B, d]
            k_i   = torch.tensor(assignments[idx.numpy()], device=device, dtype=torch.long)  # [B]
            c_i   = c_t[k_i]                                                           # [B, d]
            r_i   = R_t[k_i]                                                           # [B]

            dist_sq = (z_cls - c_i).pow(2).sum(-1)                                    # [B]  eq.(10)
            hinge   = torch.clamp(dist_sq - r_i.pow(2), min=0)                        # [B]  eq.(12)

            # Trimming weight w_i: suppress the top-nu fraction of ALL members per
            # cluster (ranked by distance), not just violators.
            # Rationale: if nu=0.2 because 20% of data is noise, those noisy points
            # may still sit inside the radius early in training and would never be
            # caught by a violator-only quantile.  Using dist_sq over the full cluster
            # guarantees exactly nu of each cluster is zeroed each epoch.
            weights = torch.ones(B, device=device)
            for k in range(len(centers)):
                mask_k = k_i == k
                if mask_k.sum() == 0:
                    continue
                q_thresh = torch.quantile(dist_sq[mask_k].detach(), 1.0 - nu)
                weights[mask_k & (dist_sq > q_thresh)] = 0.0

            loss_svdd = (weights * hinge).mean()

            # Patch reconstruction — gradients flow into patch_projector + patch_decoder
            z_patch    = patch_projector(patch_feats.reshape(B * NUM_PATCHES, -1))    # [B*P, d]
            x_hat      = patch_decoder(z_patch)                                        # [B*P, 3, pH, pW]
            x_gt       = extract_image_patches(img_raw).view(B * NUM_PATCHES, 3, PATCH_SIZE, PATCH_SIZE)
            loss_recon = F.mse_loss(x_hat, x_gt) + ssim_loss(x_hat, x_gt)

            loss = loss_svdd + lambda_r * loss_recon
            opt.zero_grad(); loss.backward(); opt.step()

            svdd_sum        += loss_svdd.item()
            recon_sum       += loss_recon.item()
            trimmed_samples += int((weights == 0).sum().item())
            total_samples   += B

        n             = len(loader)
        avg_svdd      = svdd_sum  / n
        avg_recon     = recon_sum / n
        avg_total     = avg_svdd  + lambda_r * avg_recon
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
    parser.add_argument("--save_dir",     type=str,
                        default='/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models')

    # Hyperparameters
    parser.add_argument("--backbone",        type=str,   default='vits14',
                        choices=['vits14', 'vitb14', 'vitl14', 'vitg14'],
                        help="DINOv2 backbone size.")
    parser.add_argument("--K",               type=int,   default=None,
                        help="Clusters per patch position. Defaults to the number of "
                             "training categories (1 for single folder, 15 for --mvtec_all).")
    parser.add_argument("--nu",              type=float, default=0.1,  help="Outlier fraction for initial radius")
    parser.add_argument("--eta",             type=float, default=0.5,  help="Shrink factor: R_final = eta * R_0")
    parser.add_argument("--lambda_r",        type=float, default=1.0,  help="Reconstruction loss weight")
    parser.add_argument("--kappa",           type=int,   default=32,   help="Top-κ patches for anomaly score (inference only)")
    parser.add_argument("--latent_dim",      type=int,   default=None, help="Projector output dimension (default: same as backbone dim)")
    parser.add_argument("--pretrain_epochs",  type=int,   default=10,   help="Epochs for Phase 0 autoencoder pretraining")
    parser.add_argument("--svdd_epochs",      type=int,   default=20)
    parser.add_argument("--finetune_epochs",  type=int,   default=0,
                        help="Extra fine-tune epochs after Phase 2 with radii fixed at R_final.")
    parser.add_argument("--batch_size",       type=int,   default=16)
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--ssim_weight",     type=float, default=0.5)
    parser.add_argument("--aug_copies",      type=float, default=0.0,
                        help="Fraction of extra augmented images added to the training set.")
    parser.add_argument("--aug_strength",    type=str,   default='strong', choices=['weak', 'strong'],
                        help="Augmentation strength for the extra copies.")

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
    LAMBDA_R        = args.lambda_r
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
    run_tag   = f"{args.backbone}_K{K}_nu{NU}_eta{ETA}_lambda{LAMBDA_R}"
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
    print(f"  K={K}  nu={NU}  eta={ETA}  lambda_r={LAMBDA_R}")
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
            "lambda_r":        LAMBDA_R,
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
    # img_size=224 overrides timm's default 518; positional embeddings are interpolated.
    # global_pool='' returns full token sequence [B, N+1, D]: CLS at 0, patches at 1:.
    BACKBONE_CFG = {
        'vits14': ('vit_small_patch14_dinov2.lvd142m', 384),
        'vitb14': ('vit_base_patch14_dinov2.lvd142m',  768),
        'vitl14': ('vit_large_patch14_dinov2.lvd142m', 1024),
        'vitg14': ('vit_giant_patch14_dinov2.lvd142m', 1536),
    }
    timm_name, dino_dim = BACKBONE_CFG[args.backbone]
    print(f"Loading DINOv2 backbone: {args.backbone}  (dim={dino_dim})")
    dino_model = timm.create_model(
        timm_name, pretrained=True,
        num_classes=0, global_pool='', img_size=224
    ).to(device).eval()
    for param in dino_model.parameters():
        param.requires_grad_(False)
    print("DINOv2 loaded and frozen.")
    LATENT_DIM = LATENT_DIM if LATENT_DIM is not None else dino_dim

    # ---- Projectors + Decoders -----------------------------------------------
    cls_projector   = CLSProjector(in_dim=dino_dim, latent_dim=LATENT_DIM).to(device)
    patch_projector = PatchProjector(in_dim=dino_dim, latent_dim=LATENT_DIM).to(device)
    patch_decoder   = PatchDecoder(latent_dim=LATENT_DIM, patch_size=PATCH_SIZE).to(device)
    wandb.watch(
        [cls_projector, patch_projector, patch_decoder],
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

    # init_loader always uses the original un-augmented set so Phase-1 indices are stable
    orig_ds      = PatchDataset(train_paths)
    train_ds     = PatchDataset(train_paths, aug_copies=AUG_COPIES, aug_strength=AUG_STRENGTH)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    init_loader  = DataLoader(orig_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # ---- Phase 0: Pretrain AE ------------------------------------------------
    pretrain_autoencoder(
        dino_model, cls_projector, patch_projector, patch_decoder, train_loader,
        epochs=PRETRAIN_EPOCHS, lr=LR, lambda_ssim=LAMBDA_SSIM, device=device,
        step_offset=0,
    )

    # ---- Phase 1: Initialize -------------------------------------------------
    centers, radii_0, radii_final, assignments = initialize_svdd(
        dino_model, cls_projector, init_loader, K=K, nu=NU, eta=ETA, device=device,
    )
    # Log Phase-1 cluster radii as a summary table
    radii_table = wandb.Table(columns=["cluster", "R_0", "R_final"])
    for k in range(K):
        radii_table.add_data(k, float(radii_0[k]), float(radii_final[k]))
    wandb.log({"phase1/cluster_radii": radii_table})

    # ---- Phase 2: Train SVDD -------------------------------------------------
    svdd_step_offset = PRETRAIN_EPOCHS
    train_svdd(
        dino_model, cls_projector, patch_projector, patch_decoder, train_loader,
        centers, radii_0, radii_final, assignments,
        epochs=SVDD_EPOCHS, lr=LR, lambda_r=LAMBDA_R, nu=NU, device=device,
        phase_num=2, step_offset=svdd_step_offset,
    )

    # ---- Phase 3: Fine-tune with constant R_final (optional) -----------------
    if FINETUNE_EPOCHS > 0:
        ft_step_offset = PRETRAIN_EPOCHS + SVDD_EPOCHS
        train_svdd(
            dino_model, cls_projector, patch_projector, patch_decoder, train_loader,
            centers, radii_final, radii_final, assignments,
            epochs=FINETUNE_EPOCHS, lr=LR, lambda_r=LAMBDA_R, nu=NU, device=device,
            phase_label="Phase 3: Fine-tuning at fixed R_final", anneal=False,
            phase_num=3, step_offset=ft_step_offset,
        )

    # ---- Save ----------------------------------------------------------------
    torch.save({
        'cls_projector':   cls_projector.state_dict(),
        'patch_projector': patch_projector.state_dict(),
        'patch_decoder':   patch_decoder.state_dict(),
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

    wandb.finish()
