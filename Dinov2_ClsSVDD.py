# -*- coding: utf-8 -*-
"""
Combined CLS-SVDD + Patch-SVDD with Image Reconstruction
=========================================================
- CLS token   -> CLSProjector  -> K global SVDD hyperspheres
                               -> MSE(z_cls, cls_feat) preserves feature (no decoder needed)
- 256 patches -> PatchProjector -> 256*K position-specific SVDD hyperspheres
                                -> PatchDecoder -> reconstruct 14x14 image patches

Phase 0: Pretrain projectors + patch decoder simultaneously.
         CLSProjector  : MSE(z_cls, cls_feat) — latent_dim==DINO_DIM, no decoder needed.
         PatchProjector + PatchDecoder: reconstruct 14x14 RGB image patches.
Phase 1: K-Means on pretrained CLS projections (K global centers) and per-position
         K-Means on pretrained patch projections (256*K centers).
Phase 2: Joint SVDD training — l_svdd_cls + l_svdd_patch + lambda_r * (l_recon_cls + l_recon_patch).
         Radii anneal linearly from R0 → R_final over svdd_epochs.
Phase 3: Fine-tune at fixed R_final for finetune_epochs — no more annealing.

Anomaly score: combine CLS distance (global) and top-kappa patch distances (local).
Image-level embedding for DimReduction: z_cls directly (no averaging of 256 patches).

Usage:
    python3 Dinov2_ClsSVDD.py \
        --K 3 --nu 0.05 --eta 0.25 --lambda_r 1.0 \
        --latent_dim 128 --pretrain_epochs 10 --svdd_epochs 20 \
        --save_dir /path/to/Models
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image
from sklearn.cluster import KMeans
import timm
import wandb
from pytorch_msssim import ssim as ssim_fn

# ==============================================================================
# ARGS
# ==============================================================================
parser = argparse.ArgumentParser(description="Combined CLS-SVDD + Patch-SVDD")
parser.add_argument('--K',               type=int,   default=3,       help='Hyperspheres per position (CLS and each patch)')
parser.add_argument('--nu',              type=float, default=0.1,     help='Fraction of points allowed outside sphere')
parser.add_argument('--eta',             type=float, default=0.25,    help='R_final = eta * R0')
parser.add_argument('--lambda_r',        type=float, default=1.0,     help='Weight of patch image reconstruction loss')
parser.add_argument('--ssim_weight',     type=float, default=0.5,     help='Weight of SSIM term in reconstruction loss (0=MSE only, 1=SSIM only)')
parser.add_argument('--backbone',        type=str,   default='vits14',
                    choices=['vits14', 'vitb14', 'vitl14', 'vitg14'],
                    help='DINOv2 backbone variant. Latent dim is set automatically to match.')
parser.add_argument('--data_dirs',        type=str,   nargs='+',       help='One or more training folders (combined into one dataset). Overrides hardcoded TRAIN_FOLDER.')
parser.add_argument('--pretrain_epochs',  type=int,   default=10,      help='Epochs for projector+decoder pretraining')
parser.add_argument('--svdd_epochs',      type=int,   default=20,      help='Epochs for joint SVDD training with radius annealing')
parser.add_argument('--finetune_epochs',  type=int,   default=20,      help='Epochs for Phase 3 — fixed R_final, no annealing')
parser.add_argument('--batch_size',      type=int,   default=16)
parser.add_argument('--lr',              type=float, default=1e-4)
parser.add_argument('--save_dir',        type=str,   default='.')
parser.add_argument('--aug_copies',      type=float, default=1.0,
                    help='Augmented copies per original image. Fractions supported: 0.5 = half the images get one copy, 1.5 = all get one copy + half get a second')
parser.add_argument('--aug_strength',    type=str,   default='strong',
                    choices=['mild', 'strong'],
                    help='mild: small flips/crops/color; strong: full rotation/blur/erase/solarize')
args = parser.parse_args()

K           = args.K
NU          = args.nu
ETA         = args.eta
LAMBDA_R    = args.lambda_r
SSIM_WEIGHT = args.ssim_weight
PRETRAIN_EP  = args.pretrain_epochs
SVDD_EP      = args.svdd_epochs
FINETUNE_EP  = args.finetune_epochs
BATCH_SIZE  = args.batch_size
LR          = args.lr
SAVE_DIR    = args.save_dir

# Backbone registry — timm model name and token dimension
BACKBONE_CONFIGS = {
    'vits14': ('vit_small_patch14_dinov2.lvd142m',  384),
    'vitb14': ('vit_base_patch14_dinov2.lvd142m',   768),
    'vitl14': ('vit_large_patch14_dinov2.lvd142m', 1024),
    'vitg14': ('vit_giant_patch14_dinov2.lvd142m', 1536),
}
TIMM_MODEL, DINO_DIM = BACKBONE_CONFIGS[args.backbone]
LATENT_DIM  = DINO_DIM   # projector output matches backbone token dim

PATCH_SIZE  = 14
IMG_SIZE    = 224
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 256
PATCH_DIM   = 3 * PATCH_SIZE * PATCH_SIZE     # 588  (14x14 RGB patch flattened)

TRAIN_FOLDER = '/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images/Outdoor_Training/Multi_Cluster_Clean_CP/class1'


def patches_to_image(x):
    """Reassemble [B*P, 588] patch vectors into [B, 3, 224, 224] images."""
    B = x.shape[0] // NUM_PATCHES
    grid = IMG_SIZE // PATCH_SIZE                                    # 16
    x = x.reshape(B, grid, grid, 3, PATCH_SIZE, PATCH_SIZE)
    x = x.permute(0, 3, 1, 4, 2, 5).reshape(B, 3, IMG_SIZE, IMG_SIZE)
    return x


def recon_loss(rec, tgt):
    """Image-level MSE + SSIM reconstruction loss.
    rec, tgt: [B*P, 588] in [0, 1] — reassembled to [B, 3, 224, 224] before computing losses.
    Weights are independent: L = MSE + ssim_weight * (1 - SSIM)
    """
    rec_img = patches_to_image(rec)   # [B, 3, 224, 224]
    tgt_img = patches_to_image(tgt)   # [B, 3, 224, 224]
    l_mse = F.mse_loss(rec_img, tgt_img)
    if SSIM_WEIGHT > 0:
        l_ssim = 1 - ssim_fn(rec_img, tgt_img, data_range=1.0, size_average=True)
        return l_mse + SSIM_WEIGHT * l_ssim
    return l_mse


def _cls_trim_weights(residuals, k_i):
    """
    Binary trimming mask for CLS SVDD (eq. 13, global version).
    Suppresses the top-NU fraction of strictly positive residuals per cluster,
    preventing the most extreme outliers from distorting the decision boundary.

    residuals : [B]   hinge residuals relu(dist² - R²), detached
    k_i       : [B]   cluster assignments (long)
    Returns   : [B]   float32 mask — 0 for trimmed samples, 1 otherwise
    """
    with torch.no_grad():
        w = torch.ones_like(residuals)
        for k in range(K):
            mask = (k_i == k)
            if not mask.any():
                continue
            r_k = residuals[mask]
            pos = r_k > 0
            if not pos.any():
                continue
            threshold = torch.quantile(r_k[pos], 1.0 - NU)
            w[mask & (residuals > threshold)] = 0.0
    return w


def _patch_trim_weights(residuals, k_ip):
    """
    Binary trimming mask for patch SVDD (eq. 13).
    Per (position, cluster) group: suppresses the top-NU fraction of strictly
    positive residuals, preventing noisy patches from pulling the sphere outward.

    residuals : [B, P]  hinge residuals relu(dist² - R²), detached
    k_ip      : [B, P]  cluster assignments (long)
    Returns   : [B, P]  float32 mask — 0 for trimmed samples, 1 otherwise
    """
    with torch.no_grad():
        w = torch.ones_like(residuals)
        for p in range(NUM_PATCHES):
            r_p = residuals[:, p]   # [B]
            k_p = k_ip[:, p]        # [B]
            for k in range(K):
                mask = (k_p == k)
                if not mask.any():
                    continue
                r_pk = r_p[mask]
                pos = r_pk > 0
                if not pos.any():
                    continue
                threshold = torch.quantile(r_pk[pos], 1.0 - NU)
                w[mask & (r_p > threshold), p] = 0.0
    return w

run_tag = f"clssvdd_patchrecon_{args.backbone}_K{K}_nu{NU}_eta{ETA}_lambda{LAMBDA_R}"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print(f"Run tag: {run_tag}")

wandb.init(
    project='ClsSVDD',
    name=run_tag,
    config={
        'backbone':        args.backbone,
        'K':               K,
        'nu':              NU,
        'eta':             ETA,
        'lambda_r':        LAMBDA_R,
        'pretrain_epochs': PRETRAIN_EP,
        'svdd_epochs':     SVDD_EP,
        'finetune_epochs': FINETUNE_EP,
        'batch_size':      BATCH_SIZE,
        'lr':              LR,
        'dino_dim':        DINO_DIM,
        'latent_dim':      LATENT_DIM,
    }
)

# ==============================================================================
# MODELS
# ==============================================================================
class CLSProjector(nn.Module):
    """
    Projects the CLS token [B, DINO_DIM] -> [B, latent_dim].
    Hidden layer = in_dim (no bottleneck since latent_dim == DINO_DIM):
      vits14: 384 -> 384 -> 384
      vitb14: 768 -> 768 -> 768
      vitl14: 1024 -> 1024 -> 1024
      vitg14: 1536 -> 1536 -> 1536
    """
    def __init__(self, in_dim=DINO_DIM, latent_dim=LATENT_DIM):
        super().__init__()
        hidden = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, x):
        return self.net(x)   # [B, latent_dim]


class PatchProjector(nn.Module):
    """
    Projects all 256 patch tokens [B*P, DINO_DIM] -> [B*P, latent_dim].
    Hidden layer = in_dim (no bottleneck since latent_dim == DINO_DIM).
    """
    def __init__(self, in_dim=DINO_DIM, latent_dim=LATENT_DIM):
        super().__init__()
        hidden = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, x):
        return self.net(x)   # [B*P, latent_dim]


class PatchDecoder(nn.Module):
    """
    Reconstructs 14x14 RGB image patches (588 = 3*14*14) from patch latents.
    Cleanly descends from latent_dim to PATCH_DIM:
      vits14: 384 -> 192 -> 588
      vitb14: 768 -> 384 -> 588
      vitl14: 1024 -> 512 -> 588
      vitg14: 1536 -> 768 -> 588
    """
    def __init__(self, latent_dim=LATENT_DIM, out_dim=PATCH_DIM):
        super().__init__()
        mid = latent_dim // 2
        self.net = nn.Sequential(
            nn.Linear(latent_dim, mid),
            nn.GELU(),
            nn.Linear(mid, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)   # [B*P, 588]


# ==============================================================================
# DATASET
# ==============================================================================
dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# Raw transform — same spatial crop but no normalization, for patch reconstruction target
raw_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),   # [3, 224, 224] in [0, 1]
])

# Augmentation pipelines — PIL-stage transforms applied before dino_transform / raw_transform
# so both the DINOv2 input and the patch reconstruction target see the same spatial/color changes.
# Tensor-stage (RandomErasing): applied ONLY to dino_input, NOT to reconstruction target patches.
def build_aug(strength: str):
    """Return (spatial_aug_pil, spatial_aug_tensor) for the requested strength."""
    if strength == 'mild':
        pil = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15,
                                      interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1),
                                         interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        ])
        tensor = transforms.RandomApply(
            [transforms.RandomErasing(p=1.0, scale=(0.02, 0.1), ratio=(0.3, 3.0), value=0)], p=0.2
        )
    else:  # strong
        pil = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180,
                                      interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0), ratio=(0.75, 1.33),
                                         interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.6, hue=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=11, sigma=(0.5, 5.0))], p=0.5),
            transforms.RandomGrayscale(p=0.3),
            transforms.RandomSolarize(threshold=128, p=0.3),
            transforms.RandomPosterize(bits=2, p=0.3),
        ])
        tensor = transforms.RandomApply(
            [transforms.RandomErasing(p=1.0, scale=(0.1, 0.4), ratio=(0.3, 3.0), value=0)], p=0.5
        )
    return pil, tensor

spatial_aug, spatial_aug_tensor = build_aug(args.aug_strength)


class AugWrapper(Dataset):
    """
    Wraps an ImageFolder and applies spatial_aug to the PIL image before
    the standard dino_transform / raw_transform.  Returns the *original* idx
    into base_dataset so that Phase-1 cluster assignments remain valid.

    indices: optional list of base_dataset indices to augment (for fractional copies).
             If None, all images in base are used.
    """
    def __init__(self, base: 'ImageFolder', indices=None):
        self.base    = base
        self.indices = indices if indices is not None else list(range(len(base)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]                              # original base_dataset index
        img = Image.open(self.base.paths[idx]).convert('RGB')
        img        = spatial_aug(img)                      # PIL-stage augmentations
        dino_input = dino_transform(img)                   # [3, 224, 224] normalized
        dino_input = spatial_aug_tensor(dino_input)        # tensor-stage: RandomErasing on dino_input only
        raw_img    = raw_transform(img)                    # [3, 224, 224] in [0, 1] — clean target
        patches    = extract_patches(raw_img)              # [256, 588]
        return dino_input, patches, idx                    # original idx → cluster assignment


def extract_patches(raw_img):
    """
    Splits a [3, 224, 224] image into 256 patches of [3, 14, 14],
    then flattens each patch to 588 values.
    Returns [P, 588] target for PatchDecoder.
    """
    p = PATCH_SIZE
    patches = raw_img.unfold(1, p, p).unfold(2, p, p)   # [3, 16, 16, 14, 14]
    patches = patches.permute(1, 2, 0, 3, 4).reshape(NUM_PATCHES, -1)  # [256, 588]
    return patches


class ImageFolder(Dataset):
    def __init__(self, folders):
        """Accept a single folder path or a list of folder paths."""
        if isinstance(folders, str):
            folders = [folders]
        exts = ('.png', '.jpg', '.jpeg')
        self.paths = sorted([
            os.path.join(r, f)
            for folder in folders
            for r, _, files in os.walk(folder)
            for f in files if f.lower().endswith(exts)
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        dino_input = dino_transform(img)          # [3, 224, 224] normalized
        raw_img    = raw_transform(img)           # [3, 224, 224] in [0, 1]
        patches    = extract_patches(raw_img)     # [256, 588]
        return dino_input, patches, idx


# ==============================================================================
# LOAD BACKBONE (frozen)
# ==============================================================================
print(f"Loading DINOv2 backbone: {args.backbone}  (dim={DINO_DIM})")
dino_model = timm.create_model(
    TIMM_MODEL, pretrained=True,
    num_classes=0, global_pool='', img_size=IMG_SIZE
).to(device).eval()
for p in dino_model.parameters():
    p.requires_grad_(False)
print("DINOv2 loaded and frozen.")

base_dataset  = ImageFolder(args.data_dirs if args.data_dirs else TRAIN_FOLDER)
_n            = len(base_dataset)
_full_copies  = int(args.aug_copies)
_frac         = args.aug_copies - _full_copies
aug_datasets  = [AugWrapper(base_dataset) for _ in range(_full_copies)]
if _frac > 0:
    _subset_size = max(1, round(_frac * _n))
    _subset_idx  = torch.randperm(_n)[:_subset_size].tolist()
    aug_datasets.append(AugWrapper(base_dataset, indices=_subset_idx))
train_dataset = ConcatDataset([base_dataset] + aug_datasets)   # original + aug copies
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=4, pin_memory=True)
init_loader   = DataLoader(base_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=4, pin_memory=True)   # Phase 1: originals only
print(f"Base samples: {len(base_dataset)}  |  Training samples (orig+aug): {len(train_dataset)}")

cls_projector   = CLSProjector(DINO_DIM, LATENT_DIM).to(device)
patch_projector = PatchProjector(DINO_DIM, LATENT_DIM).to(device)
patch_decoder   = PatchDecoder(LATENT_DIM, PATCH_DIM).to(device)

# ==============================================================================
# PHASE 0 — PRETRAIN BOTH PROJECTORS + PATCH DECODER
# ==============================================================================
# CLSProjector: trained to preserve the DINOv2 CLS feature.
#   Loss: MSE(z_cls, cls_feat) — no decoder needed since latent_dim == DINO_DIM.
#   This ensures CLSProjector has a structured latent space before K-Means.
#
# PatchProjector + PatchDecoder: reconstruct 14x14 RGB patches from the image.
#   Target = un-normalized image patches [B*P, 588].
#
# Both losses run jointly in a single optimizer step per batch.
# ==============================================================================
print(f"\n{'='*60}")
print(f"Phase 0: Pretraining projectors + patch decoder ({PRETRAIN_EP} epochs)")

optimizer_pre = torch.optim.Adam(
    list(cls_projector.parameters()) +
    list(patch_projector.parameters()) + list(patch_decoder.parameters()),
    lr=LR
)

for epoch in range(PRETRAIN_EP):
    cls_projector.train()
    patch_projector.train(); patch_decoder.train()
    total_cls_recon, total_patch_recon = 0.0, 0.0

    for dino_input, patch_targets, _ in train_loader:
        dino_input    = dino_input.to(device)
        patch_targets = patch_targets.to(device)   # [B, 256, 588]
        B = dino_input.shape[0]

        with torch.no_grad():
            feats = dino_model.forward_features(dino_input)   # [B, 257, DINO_DIM]

        cls_feat    = feats[:, 0, :]                                   # [B, DINO_DIM]
        patch_feats = feats[:, 1:, :].reshape(B * NUM_PATCHES, -1)    # [B*P, DINO_DIM]

        # CLS: projector output should stay close to the original CLS feature
        z_cls   = cls_projector(cls_feat)                              # [B, LATENT_DIM]
        l_cls   = F.mse_loss(z_cls, cls_feat.detach())

        # Patch reconstruction
        z_patch   = patch_projector(patch_feats)                       # [B*P, LATENT_DIM]
        rec_patch = patch_decoder(z_patch)                             # [B*P, 588]
        l_patch   = recon_loss(rec_patch, patch_targets.reshape(B * NUM_PATCHES, -1))

        loss = l_cls + l_patch

        optimizer_pre.zero_grad()
        loss.backward()
        optimizer_pre.step()
        total_cls_recon   += l_cls.item()
        total_patch_recon += l_patch.item()

    n = len(train_loader)
    print(f"  Epoch {epoch+1}/{PRETRAIN_EP}  "
          f"cls_recon={total_cls_recon/n:.6f}  patch_recon={total_patch_recon/n:.6f}")
    wandb.log({
        'phase': 0,
        'p0/cls_recon':   total_cls_recon   / n,
        'p0/patch_recon': total_patch_recon / n,
    })


# ==============================================================================
# PHASE 1 — INITIALIZE SVDD CENTERS
# ==============================================================================
# CLS centers  : K-Means on CLS projections -> [K, latent_dim]
# Patch centers: K-Means per position        -> [P, K, latent_dim]
# R0 computed as (1-nu) quantile of min-distances (per cluster / per position).
# ==============================================================================
print(f"\n{'='*60}")
print(f"Phase 1: K-Means initialization (K={K})")

cls_projector.eval()
patch_projector.eval()

all_z_cls     = []        # [N, latent_dim]
all_z_patches = []        # [N, P, latent_dim]

with torch.no_grad():
    for dino_input, _, _ in init_loader:
        B = dino_input.shape[0]
        feats = dino_model.forward_features(dino_input.to(device))    # [B, 257, 384]

        cls_feat    = feats[:, 0, :]                                   # [B, 384]
        patch_feats = feats[:, 1:, :].reshape(B * NUM_PATCHES, -1)    # [B*P, 384]

        z_cls  = cls_projector(cls_feat)                               # [B, latent_dim]
        z_patch = patch_projector(patch_feats).reshape(B, NUM_PATCHES, -1)  # [B, P, latent_dim]

        all_z_cls.append(z_cls.cpu().numpy())
        all_z_patches.append(z_patch.cpu().numpy())

all_z_cls     = np.vstack(all_z_cls)           # [N, latent_dim]
all_z_patches = np.concatenate(all_z_patches, axis=0)  # [N, P, latent_dim]
N = all_z_cls.shape[0]
print(f"  {N} images collected")

# --- CLS K-Means ---
print("  K-Means on CLS projections...")
km_cls        = KMeans(n_clusters=K, random_state=42, n_init=10)
cls_assign    = km_cls.fit_predict(all_z_cls)
cls_centers_np = km_cls.cluster_centers_    # [K, latent_dim]
print(f"  CLS cluster dist: {dict(zip(*np.unique(cls_assign, return_counts=True)))}")

# --- Patch K-Means (per position) ---
patch_centers_np  = np.zeros((NUM_PATCHES, K, LATENT_DIM), dtype=np.float32)
patch_assign_np   = np.zeros((N, NUM_PATCHES), dtype=np.int32)
print(f"  K-Means per patch position (P={NUM_PATCHES})...")
for p in range(NUM_PATCHES):
    if p % 64 == 0:
        print(f"    Position {p}/{NUM_PATCHES}")
    km = KMeans(n_clusters=K, random_state=42, n_init=5)
    labels = km.fit_predict(all_z_patches[:, p, :])
    patch_centers_np[p]   = km.cluster_centers_
    patch_assign_np[:, p] = labels
print("  K-Means complete.")

cls_centers_t   = torch.tensor(cls_centers_np,   dtype=torch.float32, device=device)  # [K, d]
patch_centers_t = torch.tensor(patch_centers_np, dtype=torch.float32, device=device)  # [P, K, d]

# --- R0 for CLS ---
z_cls_t  = torch.tensor(all_z_cls, dtype=torch.float32, device=device)
R0_cls   = torch.zeros(K, device=device)
for k in range(K):
    mask      = torch.tensor(cls_assign == k, device=device)
    dists_k   = (z_cls_t[mask] - cls_centers_t[k]).norm(dim=1)
    R0_cls[k] = torch.quantile(dists_k, 1.0 - NU)
R_final_cls = ETA * R0_cls
print(f"  CLS  R0:      {R0_cls.cpu().numpy().round(4)}")
print(f"  CLS  R_final: {R_final_cls.cpu().numpy().round(4)}")

# --- R0 for patch positions — per-cluster [P, K] using within-cluster distances ---
R0_patch_np = np.zeros((NUM_PATCHES, K), dtype=np.float32)
for p in range(NUM_PATCHES):
    for k in range(K):
        mask = patch_assign_np[:, p] == k
        if mask.sum() == 0:
            continue
        dists = np.linalg.norm(
            all_z_patches[mask, p, :] - patch_centers_np[p, k], axis=1
        )
        R0_patch_np[p, k] = np.quantile(dists, 1.0 - NU)
R_final_patch_np = ETA * R0_patch_np
print(f"  Patch R0 mean:      {R0_patch_np.mean():.4f}")
print(f"  Patch R_final mean: {R_final_patch_np.mean():.4f}")

R0_patch     = torch.tensor(R0_patch_np,     dtype=torch.float32, device=device)  # [P, K]
R_final_patch = torch.tensor(R_final_patch_np, dtype=torch.float32, device=device)  # [P, K]
del z_cls_t, all_z_cls, all_z_patches


# ==============================================================================
# PHASE 2 — JOINT SVDD TRAINING
# ==============================================================================
# Total loss = l_svdd_cls + l_svdd_patch + lambda_r * l_recon_patch
#
# l_svdd_cls  : hinge loss pulling CLS projections into K global spheres
#               (CLS only tightens — no reconstruction term)
# l_svdd_patch: hinge loss pulling each patch projection into its position sphere
# l_recon_patch: MSE between decoded patches and original 14x14 image patches
#
# Gradients flow through both projectors and the decoder simultaneously.
# ==============================================================================
wandb.log({
    'phase':              1,
    'p1/R0_cls_mean':     R0_cls.mean().item(),
    'p1/R0_patch_mean':   R0_patch.mean().item(),
    'p1/Rfinal_cls_mean': R_final_cls.mean().item(),
    'p1/Rfinal_patch_mean': R_final_patch.mean().item(),
})

print(f"\n{'='*60}")
print(f"Phase 2: Joint SVDD training ({SVDD_EP} epochs)")

cls_projector.train()
patch_projector.train(); patch_decoder.train()
optimizer = torch.optim.Adam(
    list(cls_projector.parameters()) +
    list(patch_projector.parameters()) + list(patch_decoder.parameters()),
    lr=LR
)

for epoch in range(SVDD_EP):
    sigma       = epoch / max(SVDD_EP - 1, 1)
    R_t_cls     = (1 - sigma) * R0_cls   + sigma * R_final_cls    # [K]
    R_t_patch   = (1 - sigma) * R0_patch + sigma * R_final_patch  # [P]

    total_cls, total_recon_patch = 0.0, 0.0

    for dino_input, patch_targets, idx in train_loader:
        dino_input    = dino_input.to(device)
        patch_targets = patch_targets.to(device)   # [B, 256, 588]
        B = dino_input.shape[0]

        with torch.no_grad():
            feats = dino_model.forward_features(dino_input)   # [B, 257, DINO_DIM]

        cls_feat    = feats[:, 0, :]                                    # [B, DINO_DIM]
        patch_feats = feats[:, 1:, :].reshape(B * NUM_PATCHES, -1)     # [B*P, DINO_DIM]

        # CLS SVDD — hard assignments from Phase 1
        k_i        = torch.tensor(cls_assign[idx.numpy()], device=device, dtype=torch.long)  # [B]
        z_cls      = cls_projector(cls_feat)                            # [B, LATENT_DIM]
        c_cls_i    = cls_centers_t[k_i]                                 # [B, LATENT_DIM]
        r_cls_i    = R_t_cls[k_i]                                       # [B]
        dist_cls      = (z_cls - c_cls_i).norm(dim=1)                      # [B]
        resid_cls     = F.relu(dist_cls**2 - r_cls_i**2)                   # [B]
        w_cls         = _cls_trim_weights(resid_cls.detach(), k_i)          # [B]
        l_svdd_cls    = (w_cls * resid_cls).mean()

        # Patch SVDD — hard assignments from Phase 1 + patch reconstruction
        k_ip      = torch.tensor(patch_assign_np[idx.numpy()], device=device, dtype=torch.long)  # [B, P]
        z_patch   = patch_projector(patch_feats)                        # [B*P, LATENT_DIM]
        rec_patch = patch_decoder(z_patch)                              # [B*P, 588]
        z_patches = z_patch.reshape(B, NUM_PATCHES, -1)                 # [B, P, LATENT_DIM]

        # Gather assigned center and radius per (sample, position)
        c_p_exp          = patch_centers_t.unsqueeze(0).expand(B, -1, -1, -1)             # [B, P, K, d]
        k_exp            = k_ip.unsqueeze(-1).unsqueeze(-1).expand(B, NUM_PATCHES, 1, LATENT_DIM)
        c_patch_assigned = c_p_exp.gather(2, k_exp).squeeze(2)                             # [B, P, d]
        r_p_exp          = R_t_patch.unsqueeze(0).expand(B, -1, -1)                        # [B, P, K]
        r_patch_i        = r_p_exp.gather(2, k_ip.unsqueeze(-1)).squeeze(-1)               # [B, P]

        dist_patch    = (z_patches - c_patch_assigned).pow(2).sum(-1)   # [B, P]
        resid_patch   = F.relu(dist_patch - r_patch_i**2)               # [B, P]
        w_patch       = _patch_trim_weights(resid_patch.detach(), k_ip) # [B, P]
        l_svdd_patch  = (w_patch * resid_patch).mean()
        l_recon_patch = recon_loss(rec_patch, patch_targets.reshape(B * NUM_PATCHES, -1))

        loss = l_svdd_cls + LAMBDA_R * l_recon_patch  # patches: recon only, no SVDD

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_cls         += l_svdd_cls.item()
        total_recon_patch += l_recon_patch.item()

    n = len(train_loader)
    print(f"  Epoch {epoch+1}/{SVDD_EP}  "
          f"cls={total_cls/n:.4f}  "
          f"recon_patch={total_recon_patch/n:.6f}  sigma={sigma:.2f}")
    wandb.log({
        'phase':                2,
        'p2/svdd_cls':          total_cls         / n,
        'p2/recon_patch':       total_recon_patch / n,
        'p2/total_loss':        (total_cls + LAMBDA_R * total_recon_patch) / n,
        'p2/sigma':             sigma,
        'p2/R_cls_mean':        R_t_cls.mean().item(),
        'p2/R_patch_mean':      R_t_patch.mean().item(),
        'p2/trim_frac_cls':     1.0 - w_cls.mean().item(),
        'p2/trim_frac_patch':   1.0 - w_patch.mean().item(),
    })


# ==============================================================================
# PHASE 3 — FINE-TUNE AT FIXED R_FINAL
# ==============================================================================
# Radius annealing is complete. Radii are locked to R_final for all epochs.
# This lets the projectors settle into the tightened hyperspheres without the
# moving target of a shrinking radius.
# ==============================================================================
print(f"\n{'='*60}")
print(f"Phase 3: Fine-tuning at fixed R_final ({FINETUNE_EP} epochs)")

for epoch in range(FINETUNE_EP):
    total_cls, total_recon_patch = 0.0, 0.0

    for dino_input, patch_targets, idx in train_loader:
        dino_input    = dino_input.to(device)
        patch_targets = patch_targets.to(device)
        B = dino_input.shape[0]

        with torch.no_grad():
            feats = dino_model.forward_features(dino_input)

        cls_feat    = feats[:, 0, :]
        patch_feats = feats[:, 1:, :].reshape(B * NUM_PATCHES, -1)

        # CLS SVDD — hard assignments, fixed R_final
        k_i        = torch.tensor(cls_assign[idx.numpy()], device=device, dtype=torch.long)
        z_cls      = cls_projector(cls_feat)
        c_cls_i    = cls_centers_t[k_i]
        r_cls_i    = R_final_cls[k_i]
        dist_cls      = (z_cls - c_cls_i).norm(dim=1)
        resid_cls     = F.relu(dist_cls**2 - r_cls_i**2)
        w_cls         = _cls_trim_weights(resid_cls.detach(), k_i)
        l_svdd_cls    = (w_cls * resid_cls).mean()

        # Patch SVDD — hard assignments, fixed R_final + patch reconstruction
        k_ip      = torch.tensor(patch_assign_np[idx.numpy()], device=device, dtype=torch.long)
        z_patch   = patch_projector(patch_feats)
        rec_patch = patch_decoder(z_patch)
        z_patches = z_patch.reshape(B, NUM_PATCHES, -1)

        c_p_exp          = patch_centers_t.unsqueeze(0).expand(B, -1, -1, -1)
        k_exp            = k_ip.unsqueeze(-1).unsqueeze(-1).expand(B, NUM_PATCHES, 1, LATENT_DIM)
        c_patch_assigned = c_p_exp.gather(2, k_exp).squeeze(2)
        r_p_exp          = R_final_patch.unsqueeze(0).expand(B, -1, -1)
        r_patch_i        = r_p_exp.gather(2, k_ip.unsqueeze(-1)).squeeze(-1)

        dist_patch    = (z_patches - c_patch_assigned).pow(2).sum(-1)
        resid_patch   = F.relu(dist_patch - r_patch_i**2)
        w_patch       = _patch_trim_weights(resid_patch.detach(), k_ip)
        l_svdd_patch  = (w_patch * resid_patch).mean()
        l_recon_patch = recon_loss(rec_patch, patch_targets.reshape(B * NUM_PATCHES, -1))

        loss = l_svdd_cls + LAMBDA_R * l_recon_patch  # patches: recon only, no SVDD

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_cls         += l_svdd_cls.item()
        total_recon_patch += l_recon_patch.item()

    n = len(train_loader)
    print(f"  Epoch {epoch+1}/{FINETUNE_EP}  "
          f"cls={total_cls/n:.4f}  "
          f"recon_patch={total_recon_patch/n:.6f}")
    wandb.log({
        'phase':                3,
        'p3/svdd_cls':          total_cls         / n,
        'p3/recon_patch':       total_recon_patch / n,
        'p3/total_loss':        (total_cls + LAMBDA_R * total_recon_patch) / n,
        'p3/trim_frac_cls':     1.0 - w_cls.mean().item(),
        'p3/trim_frac_patch':   1.0 - w_patch.mean().item(),
    })


# ==============================================================================
# SAVE
# ==============================================================================
save_path = os.path.join(SAVE_DIR, f"{run_tag}.pth")
torch.save({
    'cls_projector':   cls_projector.state_dict(),
    'patch_projector': patch_projector.state_dict(),
    'patch_decoder':   patch_decoder.state_dict(),
    'cls_centers':     cls_centers_np,      # [K, latent_dim]
    'patch_centers':   patch_centers_np,    # [P, K, latent_dim]
    'R0_cls':          R0_cls.cpu().numpy(),
    'R0_patch':        R0_patch.cpu().numpy(),
    'R_final_cls':     R_final_cls.cpu().numpy(),
    'R_final_patch':   R_final_patch.cpu().numpy(),
    'config': {
        'K':           K,
        'NU':          NU,
        'ETA':         ETA,
        'BACKBONE':    args.backbone,
        'TIMM_MODEL':  TIMM_MODEL,
        'DINO_DIM':    DINO_DIM,
        'LATENT_DIM':  LATENT_DIM,
        'NUM_PATCHES': NUM_PATCHES,
        'PATCH_DIM':   PATCH_DIM,
    },
}, save_path)
print(f"\nModel saved: {save_path}")
wandb.log({'save_path': save_path})
wandb.finish()
print("\nDone.")
