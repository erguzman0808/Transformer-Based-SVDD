# -*- coding: utf-8 -*-
"""
PatchSVDD Dimensionality Reduction & Clustering Evaluation
===========================================================
Mirrors Dinov2_ClsSVDD_DimReduction.py but uses the trained PatchProjector
from Dinov2_ClsSVDD.py (or a standalone PatchSVDD model) for image-level
embeddings.

Each image is represented by the mean of its 256 patch latent vectors
(after the trained projector), giving a [N, latent_dim] array for PCA/UMAP.

Usage (local — single folder):
    python3 Dinov2_PatchSVDD_DimReduction.py \
        --model_path Models/patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth \
        --mode single \
        --data_dir /path/to/training/images

Usage (MVTec multi-class):
    python3 Dinov2_PatchSVDD_DimReduction.py \
        --model_path Models/patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth \
        --mode multi
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             confusion_matrix, silhouette_score, silhouette_samples)
from scipy.optimize import linear_sum_assignment
import umap.umap_ as umap
import matplotlib.pyplot as plt
import timm

# ==============================================================================
# ARGS
# ==============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--model_path', type=str,
                    default='Models/patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth')
parser.add_argument('--mode',       type=str, default='single', choices=['single', 'multi'],
                    help='"single" = one folder color-coded by filename; "multi" = MVTec categories.')
parser.add_argument('--data_dir',   type=str, default=None,
                    help='[single mode] Folder of training images.')
parser.add_argument('--cache',      type=str, default=None,
                    help='Cache file for extracted patch latents. Auto-named by mode if omitted.')
parser.add_argument('--max_images', type=int, default=None,
                    help='Limit number of images (useful for quick local tests).')
args = parser.parse_args()

_model_stem = os.path.splitext(os.path.basename(args.model_path))[0]

# ---- Environment: auto-detect cluster vs local ------------------------------
_CLUSTER_BASE = '/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images'
_LOCAL_BASE   = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images'
_DATA_BASE    = _CLUSTER_BASE if os.path.isdir(_CLUSTER_BASE) else _LOCAL_BASE

# ---- Single-folder config ---------------------------------------------------
SINGLE_DATA_DIR = os.path.join(_DATA_BASE, 'Outdoor_Training/Multi_Cluster_Clean_CP/class1')
SINGLE_CACHE    = f'{_model_stem}_single_cache.npz'

# ---- Multi-folder config (MVTec) --------------------------------------------
_MVTEC_BASE = os.path.join(_DATA_BASE, 'mvtec_anomaly_detection')
MULTI_CATEGORY_FOLDERS = {
    'bottle': f'{_MVTEC_BASE}/bottle/train/good',
    'pill':   f'{_MVTEC_BASE}/pill/train/good',
    'wood':   f'{_MVTEC_BASE}/wood/train/good',
}
MULTI_CATEGORY_COLORS = {
    'bottle': 'royalblue',
    'pill':   'tomato',
    'wood':   'forestgreen',
}
MULTI_CACHE = f'{_model_stem}_multi_cache.npz'

# Resolve effective values
MODE       = args.mode
CACHE_FILE = args.cache or (SINGLE_CACHE if MODE == 'single' else MULTI_CACHE)

# ==============================================================================
# ARCHITECTURE  (must match training)
# ==============================================================================
PATCH_SIZE  = 14
IMG_SIZE    = 224
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 256
DINO_DIM    = 384


class PatchProjector(nn.Module):
    def __init__(self, in_dim=DINO_DIM, latent_dim=128, hidden_dim=None):
        super().__init__()
        h = hidden_dim if hidden_dim is not None else in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.GELU(),
            nn.LayerNorm(h),
            nn.Linear(h, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


def infer_timm_model(dino_dim, fallback='vit_small_patch14_dinov2.lvd142m'):
    model_by_dim = {
        384:  'vit_small_patch14_dinov2.lvd142m',
        768:  'vit_base_patch14_dinov2.lvd142m',
        1024: 'vit_large_patch14_dinov2.lvd142m',
        1536: 'vit_giant_patch14_dinov2.lvd142m',
    }
    return model_by_dim.get(dino_dim, fallback)


# ==============================================================================
# DEVICE
# ==============================================================================
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

# ==============================================================================
# LOAD MODEL
# ==============================================================================
print(f"Loading PatchSVDD model: {args.model_path}")
ckpt       = torch.load(args.model_path, map_location=device, weights_only=False)
cfg        = ckpt['config']
LATENT_DIM = cfg['LATENT_DIM']
proj_key   = 'patch_projector' if 'patch_projector' in ckpt else 'projector'
proj_state = ckpt[proj_key]
DINO_DIM   = cfg.get('DINO_DIM', cfg.get('dino_dim', proj_state['net.0.weight'].shape[1]))
hidden_dim = proj_state['net.0.weight'].shape[0]
timm_model = cfg.get('TIMM_MODEL', cfg.get('timm_model', infer_timm_model(DINO_DIM)))

projector = PatchProjector(DINO_DIM, LATENT_DIM, hidden_dim).to(device)
projector.load_state_dict(proj_state)
projector.eval()
print(f"Patch projector loaded  (dino_dim={DINO_DIM}, hidden_dim={hidden_dim}, latent_dim={LATENT_DIM})")

print(f"Loading DINOv2 backbone: {timm_model}")
dino_model = timm.create_model(
    timm_model, pretrained=True,
    num_classes=0, global_pool='', img_size=IMG_SIZE
).to(device).eval()
for p in dino_model.parameters():
    p.requires_grad_(False)
print("DINOv2 loaded and frozen.")

# ==============================================================================
# TRANSFORMS & COLOR LABELING
# ==============================================================================
dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def path_to_color(image_path):
    if 'brick3_' in image_path or 'brick2_' in image_path or 'brick_' in image_path:
        return 'red'
    elif 'dark_' in image_path:
        return 'black'
    elif 'colorb_' in image_path:
        return 'orange'
    elif 'color_' in image_path or 'color2_' in image_path or 'color3_' in image_path:
        return 'blue'
    elif 'grass' in image_path:
        return 'green'
    else:
        return 'gray'


def get_image_paths(folder):
    exts = ('.png', '.jpg', '.jpeg')
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(exts):
                paths.append(os.path.join(root, f))
    return sorted(paths)


# ==============================================================================
# COLLECT IMAGE PATHS + PER-IMAGE COLOR LABELS  (mode-dependent)
# ==============================================================================
if MODE == 'single':
    data_dir    = args.data_dir or SINGLE_DATA_DIR
    image_paths = get_image_paths(data_dir)
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    print(f"[single] Found {len(image_paths)} images in: {data_dir}")
    _color_to_label = {}   # color IS the label in single mode

elif MODE == 'multi':
    image_paths   = []
    _multi_labels = []
    for _cat, _folder in MULTI_CATEGORY_FOLDERS.items():
        _paths = get_image_paths(_folder)
        print(f"[multi] {_cat}: {len(_paths)} images")
        image_paths.extend(_paths)
        _multi_labels.extend([_cat] * len(_paths))
    if args.max_images:
        image_paths   = image_paths[:args.max_images]
        _multi_labels = _multi_labels[:args.max_images]
    print(f"[multi] Total: {len(image_paths)} images")
    _color_to_label = {v: k for k, v in MULTI_CATEGORY_COLORS.items()}

else:
    raise ValueError(f"Unknown mode: {MODE!r}")

# ==============================================================================
# EXTRACT PATCH LATENTS  (mean of 256 patch latents per image → [N, latent_dim])
# ==============================================================================
if os.path.exists(CACHE_FILE):
    print(f"Loading cached latents: {CACHE_FILE}")
    cache      = np.load(CACHE_FILE, allow_pickle=True)
    latent_arr = cache['latent_arr']
    colors_arr = cache['colors_arr']
    print(f"Loaded {len(latent_arr)} cached latents.")
else:
    print("Extracting patch latents...")
    latent_list, color_list = [], []

    with torch.no_grad():
        for i, path in enumerate(image_paths):
            if i % 50 == 0:
                print(f"  {i+1}/{len(image_paths)}")

            img    = Image.open(path).convert('RGB')
            x      = dino_transform(img).unsqueeze(0).to(device)
            feats  = dino_model.forward_features(x)                    # [1, 257, DINO_DIM]
            patches = feats[:, 1:, :].contiguous()                     # [1, 256, DINO_DIM]
            z      = projector(patches.reshape(NUM_PATCHES, -1))       # [256, latent_dim]
            mean_z = z.mean(dim=0).cpu().numpy()                       # [latent_dim]

            latent_list.append(mean_z)

            if MODE == 'single':
                color_list.append(path_to_color(path))
            else:
                color_list.append(MULTI_CATEGORY_COLORS[_multi_labels[i]])

    latent_arr = np.vstack(latent_list)
    colors_arr = np.array(color_list)
    np.savez(CACHE_FILE, latent_arr=latent_arr, colors_arr=colors_arr)
    print(f"Saved cache: {CACHE_FILE}")

print(f"Latent array shape: {latent_arr.shape}")

# ==============================================================================
# PCA
# ==============================================================================
print("Running PCA...")
pca = PCA(n_components=2)
latent_pca = pca.fit_transform(latent_arr)
print(f"PCA variance explained: {sum(pca.explained_variance_ratio_):.2%}")

# ==============================================================================
# UMAP
# ==============================================================================
print("Running UMAP...")
umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
latent_umap  = umap_reducer.fit_transform(latent_arr)
print("UMAP done.")

# ==============================================================================
# CLUSTERING EVALUATION
# ==============================================================================
unique_colors = np.unique(colors_arr)
num_classes   = len(unique_colors)
label_to_id   = {c: i for i, c in enumerate(unique_colors)}
true_labels   = np.array([label_to_id[c] for c in colors_arr])

kmeans      = KMeans(n_clusters=num_classes, random_state=42, n_init=10)
cluster_ids = kmeans.fit_predict(latent_arr)

# Hungarian matching
cost_matrix = np.zeros((num_classes, num_classes), dtype=int)
for t, c in zip(true_labels, cluster_ids):
    cost_matrix[t, c] += 1
row_ind, col_ind  = linear_sum_assignment(-cost_matrix)
cluster_to_label  = {col_ind[i]: row_ind[i] for i in range(num_classes)}
id_to_label       = {v: k for k, v in label_to_id.items()}
predicted_labels  = np.array([cluster_to_label[c] for c in cluster_ids])

accuracy    = np.mean(predicted_labels == true_labels)
ari         = adjusted_rand_score(true_labels, cluster_ids)
nmi         = normalized_mutual_info_score(true_labels, cluster_ids)
conf_matrix = confusion_matrix(true_labels, predicted_labels)

# Silhouette
sil_n    = min(5000, len(latent_arr))
rng      = np.random.default_rng(42)
sil_idx  = rng.choice(len(latent_arr), size=sil_n, replace=False)
sil_global      = silhouette_score(latent_arr[sil_idx], cluster_ids[sil_idx])
sil_samples     = silhouette_samples(latent_arr[sil_idx], cluster_ids[sil_idx])
sil_per_cluster = {k: sil_samples[cluster_ids[sil_idx] == k].mean() for k in range(num_classes)}

print(f"\nClustering Accuracy (Hungarian): {accuracy:.2%}")
print(f"ARI:                             {ari:.4f}")
print(f"NMI:                             {nmi:.4f}")
print(f"Silhouette (global):             {sil_global:.4f}")
print("\nPer-cluster silhouette:")
for k in range(num_classes):
    print(f"  Cluster {k} ({id_to_label[cluster_to_label[k]]:<10}): {sil_per_cluster[k]:.4f}")
print("\nPer-class accuracy:")
for i, color in enumerate(unique_colors):
    mask = true_labels == i
    acc  = np.mean(predicted_labels[mask] == true_labels[mask])
    print(f"  {color:<10}: {acc:.2%}  ({mask.sum()} samples)")

cluster_palette = plt.cm.tab20(np.linspace(0, 1, num_classes))

# ==============================================================================
# PLOT — Confusion matrix
# ==============================================================================
fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
im = ax_cm.imshow(conf_matrix, cmap='Blues')
ax_cm.set_xticks(range(num_classes)); ax_cm.set_yticks(range(num_classes))
ax_cm.set_xticklabels(unique_colors, rotation=45, ha='right')
ax_cm.set_yticklabels(unique_colors)
ax_cm.set_xlabel("Predicted (cluster mapped)")
ax_cm.set_ylabel("True label")
ax_cm.set_title("PatchSVDD Clustering Confusion Matrix\n(Hungarian-matched)",
                fontsize=13, fontweight='bold')
plt.colorbar(im, ax=ax_cm)
for i in range(num_classes):
    for j in range(num_classes):
        ax_cm.text(j, i, str(conf_matrix[i, j]), ha='center', va='center',
                   color='white' if conf_matrix[i, j] > conf_matrix.max() / 2 else 'black')
plt.tight_layout()
plt.savefig("PatchSVDD_ConfusionMatrix.png", dpi=300, bbox_inches='tight')
print("\nSaved: PatchSVDD_ConfusionMatrix.png")
plt.show()

# ==============================================================================
# PLOT — Silhouette
# ==============================================================================
fig_sil, ax_sil = plt.subplots(figsize=(10, 6))
ax_sil.set_title("PatchSVDD Silhouette Plot per Cluster", fontsize=13, fontweight='bold')
ax_sil.set_xlabel("Silhouette coefficient")
ax_sil.set_ylabel("Cluster")
ax_sil.axvline(x=sil_global, color='red', linestyle='--',
               label=f"Global mean = {sil_global:.3f}")
y_lower, yticks, ytick_labels = 0, [], []
for k in range(num_classes):
    vals    = np.sort(sil_samples[cluster_ids[sil_idx] == k])
    y_upper = y_lower + len(vals)
    matched = id_to_label[cluster_to_label[k]]
    ax_sil.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         alpha=0.7, color=cluster_palette[k])
    yticks.append((y_lower + y_upper) / 2)
    ytick_labels.append(f"C{k} ({matched})")
    y_lower = y_upper + 5
ax_sil.set_yticks(yticks)
ax_sil.set_yticklabels(ytick_labels)
ax_sil.legend()
plt.tight_layout()
plt.savefig("PatchSVDD_Silhouette.png", dpi=300, bbox_inches='tight')
print("Saved: PatchSVDD_Silhouette.png")
plt.show()

# ==============================================================================
# PLOT — 2x2 PCA & UMAP (ground truth + clusters)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(18, 14))

for col, (pts, space, xl, yl) in enumerate([
    (latent_pca,  "PCA",  "PCA Component 1",  "PCA Component 2"),
    (latent_umap, "UMAP", "UMAP Component 1", "UMAP Component 2"),
]):
    # Ground truth
    ax = axes[0][col]
    ax.set_title(f"2D {space} — Ground Truth Labels (PatchSVDD mean patch latent)",
                 fontsize=13, fontweight='bold')
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(True, alpha=0.3)
    for color in unique_colors:
        mask = colors_arr == color
        ax.scatter(pts[mask, 0], pts[mask, 1], c=color, alpha=0.6,
                   label=_color_to_label.get(color, color), s=30)
    legend_title = "Category" if MODE == 'multi' else "Terrain Type"
    ax.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left')

    # K-Means clusters
    ax = axes[1][col]
    ax.set_title(f"2D {space} — K-Means Clusters (k={num_classes})",
                 fontsize=13, fontweight='bold')
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(True, alpha=0.3)
    for k in range(num_classes):
        mask    = cluster_ids == k
        matched = id_to_label[cluster_to_label[k]]
        ax.scatter(pts[mask, 0], pts[mask, 1], color=cluster_palette[k],
                   alpha=0.6, label=f"Cluster {k} -> {matched}", s=30)
    ax.legend(title="Cluster (matched label)", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig("PatchSVDD_PCA_UMAP.png", dpi=300, bbox_inches='tight')
print("Saved: PatchSVDD_PCA_UMAP.png")
plt.show()

# ==============================================================================
# SUMMARY
# ==============================================================================
print("\n" + "="*60)
print(f"Model:               {args.model_path}")
print(f"Mode:                {MODE}")
print(f"Latent dimension:    {LATENT_DIM}")
print(f"Images:              {len(image_paths)}")
print(f"Classes:             {num_classes}")
print(f"Representation:      mean(z_patch) over 256 patches")
print(f"PCA variance:        {sum(pca.explained_variance_ratio_):.2%}")
print(f"Clustering accuracy: {accuracy:.2%}")
print(f"ARI:                 {ari:.4f}")
print(f"NMI:                 {nmi:.4f}")
print(f"Silhouette:          {sil_global:.4f}")
print("="*60)
