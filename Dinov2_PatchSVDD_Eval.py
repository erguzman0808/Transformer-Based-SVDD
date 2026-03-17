# -*- coding: utf-8 -*-
"""
PatchSVDD Evaluation Script
============================
Loads a trained PatchSVDD model and runs anomaly detection on test images.
Mirrors the visualization style of Dinov2_OOD.py but uses the trained
projector + cluster centers instead of raw K-Means on DINOv2 features.

Usage:
    python3 Dinov2_PatchSVDD_Eval.py \
        --model_path  Models/patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth \
        --normal_dir  /path/to/normal/images \
        --anomaly_dir /path/to/anomaly/images
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve)
import matplotlib.pyplot as plt
import timm

# ==============================================================================
# ARGS
# ==============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--model_path',  type=str,
                    default='Models/patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth')
parser.add_argument('--normal_dir',  type=str, required=True,
                    help='Folder of in-distribution (normal) images for score distribution.')
parser.add_argument('--anomaly_dir', type=str, default=None,
                    help='Folder of anomalous images.')
parser.add_argument('--batch_size',  type=int, default=16)
parser.add_argument('--kappa',       type=int, default=32,
                    help='Top-k patches used for anomaly score.')
parser.add_argument('--out_dir',     type=str, default='eval_results',
                    help='Directory to save plots.')
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

# ==============================================================================
# ARCHITECTURE  (must match training)
# ==============================================================================
PATCH_SIZE  = 14
IMG_SIZE    = 224
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 256


class PatchProjector(nn.Module):
    def __init__(self, in_dim=DINO_DIM, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


# ==============================================================================
# DATASET
# ==============================================================================
dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class ImageFolder(Dataset):
    def __init__(self, folder):
        exts = ('.png', '.jpg', '.jpeg')
        self.paths = sorted([
            os.path.join(r, f)
            for r, _, files in os.walk(folder)
            for f in files if f.lower().endswith(exts)
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return dino_transform(img), idx


# ==============================================================================
# LOAD MODEL
# ==============================================================================
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Device: {device}")

print(f"Loading model: {args.model_path}")
ckpt      = torch.load(args.model_path, map_location=device, weights_only=False)
cfg        = ckpt['config']
K          = cfg['K']
LATENT_DIM = cfg['LATENT_DIM']
DINO_DIM   = cfg.get('DINO_DIM',   384)
TIMM_MODEL = cfg.get('TIMM_MODEL', 'vit_small_patch14_dinov2.lvd142m')
KAPPA      = args.kappa   # can override at eval time

centers_t = torch.tensor(ckpt['centers'], dtype=torch.float32, device=device)  # [P, K, d]
print(f"  K={K}  latent_dim={LATENT_DIM}  dino_dim={DINO_DIM}  kappa={KAPPA}")
print(f"  Centers shape: {centers_t.shape}")

print(f"Loading DINOv2 via timm: {TIMM_MODEL}")
dino_model = timm.create_model(
    TIMM_MODEL, pretrained=True,
    num_classes=0, global_pool='', img_size=IMG_SIZE
).to(device).eval()
for p in dino_model.parameters():
    p.requires_grad_(False)
print("DINOv2 loaded and frozen.")

projector = PatchProjector(DINO_DIM, LATENT_DIM).to(device)
projector.load_state_dict(ckpt['projector'])
projector.eval()
print("Projector loaded.")


# ==============================================================================
# INFERENCE FUNCTION
# ==============================================================================
@torch.no_grad()
def score_dataset(folder, label_value):
    """
    Returns:
        scores : np.array [N]  — anomaly score per image
        labels : np.array [N]  — label_value for all images in this folder
        paths  : list[str]
    """
    ds     = ImageFolder(folder)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    all_scores = []

    for dino_input, _ in loader:
        dino_input  = dino_input.to(device)
        feats       = dino_model.forward_features(dino_input)
        patch_feats = feats[:, 1:, :].contiguous()           # [B, P, 384]
        B           = patch_feats.shape[0]

        z = projector(patch_feats.reshape(B * NUM_PATCHES, -1)).reshape(B, NUM_PATCHES, -1)  # [B, P, d]

        # Distance to nearest center at each patch position: [B, P, K] -> [B, P]
        dists  = (z.unsqueeze(2) - centers_t.unsqueeze(0)).norm(dim=-1)
        m_p, _ = dists.min(dim=-1)   # [B, P]

        # Top-kappa mean
        top_k, _ = m_p.topk(KAPPA, dim=-1)
        scores    = top_k.mean(dim=-1).cpu().numpy()
        all_scores.append(scores)

    all_scores = np.concatenate(all_scores)
    labels     = np.full(len(all_scores), label_value, dtype=int)
    paths      = ds.paths
    return all_scores, labels, paths


# ==============================================================================
# SCORE NORMAL IMAGES
# ==============================================================================
print(f"\nScoring normal images: {args.normal_dir}")
normal_scores, normal_labels, normal_paths = score_dataset(args.normal_dir, label_value=0)
print(f"  {len(normal_scores)} images  "
      f"mean={normal_scores.mean():.4f}  std={normal_scores.std():.4f}")

# ==============================================================================
# SCORE ANOMALY IMAGES (if provided)
# ==============================================================================
has_anomaly = args.anomaly_dir is not None
if has_anomaly:
    print(f"\nScoring anomaly images: {args.anomaly_dir}")
    anomaly_scores, anomaly_labels, anomaly_paths = score_dataset(args.anomaly_dir, label_value=1)
    print(f"  {len(anomaly_scores)} images  "
          f"mean={anomaly_scores.mean():.4f}  std={anomaly_scores.std():.4f}")

    all_scores = np.concatenate([normal_scores, anomaly_scores])
    all_labels = np.concatenate([normal_labels, anomaly_labels])

    # Metrics
    auroc = roc_auc_score(all_labels, all_scores)
    aupr  = average_precision_score(all_labels, all_scores)
    print(f"\nAUROC: {auroc:.4f}")
    print(f"AUPR:  {aupr:.4f}")

# ==============================================================================
# PLOTS
# ==============================================================================

# --- Score distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(normal_scores, bins=50, alpha=0.7, color='steelblue', label='Normal')
if has_anomaly:
    ax.hist(anomaly_scores, bins=50, alpha=0.7, color='tomato', label='Anomaly')
ax.set_xlabel('Anomaly Score (top-κ mean patch distance)')
ax.set_ylabel('Count')
ax.set_title(f'PatchSVDD Score Distribution  (κ={KAPPA}, K={K})', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
dist_path = os.path.join(args.out_dir, 'score_distribution.png')
plt.savefig(dist_path, dpi=300)
print(f"\nSaved: {dist_path}")
plt.show()

if has_anomaly:
    # --- ROC curve ---
    fpr, tpr, _ = roc_curve(all_labels, all_scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUROC={auroc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('PatchSVDD ROC Curve', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(args.out_dir, 'roc_curve.png')
    plt.savefig(roc_path, dpi=300)
    print(f"Saved: {roc_path}")
    plt.show()

    # --- PR curve ---
    prec, rec, _ = precision_recall_curve(all_labels, all_scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(rec, prec, color='green', lw=2, label=f'PR (AUPR={aupr:.3f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('PatchSVDD Precision-Recall Curve', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    pr_path = os.path.join(args.out_dir, 'pr_curve.png')
    plt.savefig(pr_path, dpi=300)
    print(f"Saved: {pr_path}")
    plt.show()

# --- PCA of patch latent space (sample of normal + anomaly) ---
print("\nProjecting patch latents to 2D PCA for visualization...")

@torch.no_grad()
def get_latents_sample(folder, max_images=100):
    ds     = ImageFolder(folder)
    paths  = ds.paths[:max_images]
    latents = []
    for p in paths:
        img = Image.open(p).convert('RGB')
        x   = dino_transform(img).unsqueeze(0).to(device)
        f   = dino_model.forward_features(x)
        pf  = f[:, 1:, :].contiguous()
        z   = projector(pf.reshape(NUM_PATCHES, -1))   # [P, d]
        latents.append(z.cpu().numpy())
    return np.vstack(latents)   # [N*P, d]

normal_latents  = get_latents_sample(args.normal_dir, max_images=50)
normal_pca_labels = np.zeros(len(normal_latents))

if has_anomaly:
    anomaly_latents = get_latents_sample(args.anomaly_dir, max_images=50)
    anomaly_pca_labels = np.ones(len(anomaly_latents))
    all_latents = np.vstack([normal_latents, anomaly_latents])
    pca_labels  = np.concatenate([normal_pca_labels, anomaly_pca_labels])
else:
    all_latents = normal_latents
    pca_labels  = normal_pca_labels

pca    = PCA(n_components=2)
pts_2d = pca.fit_transform(all_latents)

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(pts_2d[pca_labels == 0, 0], pts_2d[pca_labels == 0, 1],
           c='steelblue', alpha=0.3, s=5, label='Normal patches')
if has_anomaly:
    ax.scatter(pts_2d[pca_labels == 1, 0], pts_2d[pca_labels == 1, 1],
               c='tomato', alpha=0.5, s=8, label='Anomaly patches')

# Plot cluster centers projected to PCA space
centers_np = ckpt['centers'].reshape(-1, LATENT_DIM)   # [P*K, d]
centers_2d = pca.transform(centers_np)
ax.scatter(centers_2d[:, 0], centers_2d[:, 1],
           c='black', marker='x', s=15, alpha=0.4, label='Cluster centers')

ax.set_title('PCA of Patch Latent Space (PatchSVDD)', fontweight='bold')
ax.set_xlabel('PCA 1')
ax.set_ylabel('PCA 2')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
pca_path = os.path.join(args.out_dir, 'pca_latent.png')
plt.savefig(pca_path, dpi=300)
print(f"Saved: {pca_path}")
plt.show()

# ==============================================================================
# TOP ANOMALIES
# ==============================================================================
if has_anomaly:
    print("\nTop 5 most anomalous images:")
    top5_idx = np.argsort(anomaly_scores)[::-1][:5]
    for rank, i in enumerate(top5_idx):
        print(f"  [{rank+1}] score={anomaly_scores[i]:.4f}  {anomaly_paths[i]}")

    print("\nTop 5 normal images closest to anomaly boundary:")
    top5_norm = np.argsort(normal_scores)[::-1][:5]
    for rank, i in enumerate(top5_norm):
        print(f"  [{rank+1}] score={normal_scores[i]:.4f}  {normal_paths[i]}")

print("\nDone.")
