# -*- coding: utf-8 -*-
"""
ClsSVDD Dimensionality Reduction & Clustering Evaluation
=========================================================
Mirrors Dinov2_PatchSVDD_DimReduction.py but uses the trained CLSProjector
from Dinov2_ClsSVDD.py for image-level embeddings.

Each image is represented by z_cls = CLSProjector(CLS token) — a single
[latent_dim] vector extracted directly, with no averaging over 256 patches.

Usage (local):
    python3 Dinov2_ClsSVDD_DimReduction.py \
        --model_path combined_svdd_vitb14_K3_nu0.05_eta0.1_lambda1.0.pth \
        --data_dir /Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/Outdoor_Training/augmented_data_RGB/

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
                             confusion_matrix, silhouette_score, silhouette_samples,
                             roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, f1_score)
from scipy.optimize import linear_sum_assignment
import umap.umap_ as umap
import matplotlib.pyplot as plt
import timm

# ==============================================================================
# ARGS
# ==============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--model_path', type=str,
                    default='Models/combined_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth')
parser.add_argument('--mode',       type=str, default='single', choices=['single', 'multi'],
                    help='"single" = one folder color-coded by filename; "multi" = MVTec categories.')
parser.add_argument('--data_dir',   type=str, default=None,
                    help='[single mode] Folder of training images.')
parser.add_argument('--cache',      type=str, default=None,
                    help='Cache file for extracted CLS latents. Auto-named by mode if omitted.')
parser.add_argument('--max_images', type=int, default=None,
                    help='Limit number of images (useful for quick local tests).')
parser.add_argument('--aug_viz',      action='store_true',
                    help='Overlay augmented training images in the latent space and distance histogram.')
parser.add_argument('--aug_repeats',  type=float, default=1.0,
                    help='Augmented copies per image. <1 = random fraction; >=1 = integer repeats (default 1).')
parser.add_argument('--aug_strength', type=str, default='strong', choices=['mild', 'strong'],
                    help='mild = training augmentations; strong = OOD augmentations (default: strong).')
parser.add_argument('--eval_anomaly', action='store_true',
                    help='Compute normal vs anomaly distance histograms and ROC/PR metrics per category.')
parser.add_argument('--anomaly_dir', type=str, default=None,
                    help='[single mode] Folder of anomaly images for --eval_anomaly.')
args = parser.parse_args()

_model_stem = os.path.splitext(os.path.basename(args.model_path))[0]

# ---- Environment: auto-detect cluster vs local ------------------------------
_CLUSTER_BASE = '/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images'
_LOCAL_BASE   = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images'
_DATA_BASE    = _CLUSTER_BASE if os.path.isdir(_CLUSTER_BASE) else _LOCAL_BASE

# ---- Single-folder config ---------------------------------------------------
SINGLE_DATA_DIR = os.path.join(_DATA_BASE, 'Outdoor_Training/Multi_Cluster_Clean_CP/class1')
SINGLE_CACHE    = f'{_model_stem}_single_cache.npz'

# ---- Multi-folder config (all 15 MVTec categories) --------------------------
_MVTEC_BASE = os.path.join(_DATA_BASE, 'mvtec_anomaly_detection')
MULTI_CATEGORY_FOLDERS = {
    cat: f'{_MVTEC_BASE}/{cat}/train/good'
    for cat in [
        'bottle', 'cable', 'capsule', 'carpet', 'grid',
        'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
        'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
    ]
}
MULTI_CATEGORY_COLORS = {
    'bottle':     'royalblue',
    'cable':      'darkorange',
    'capsule':    'mediumpurple',
    'carpet':     'deepskyblue',
    'grid':       'crimson',
    'hazelnut':   'limegreen',
    'leather':    'gold',
    'metal_nut':  'saddlebrown',
    'pill':       'tomato',
    'screw':      'hotpink',
    'tile':       'teal',
    'toothbrush': 'navy',
    'transistor': 'olive',
    'wood':       'forestgreen',
    'zipper':     'darkviolet',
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
DINO_DIM    = 384


class CLSProjector(nn.Module):
    def __init__(self, in_dim=DINO_DIM, latent_dim=DINO_DIM, hidden_dim=None):
        super().__init__()
        h = hidden_dim if hidden_dim is not None else in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.GELU(),
            nn.LayerNorm(h),
            nn.Linear(h, latent_dim),
        )

    def forward(self, x):
        return self.net(x)   # [B, latent_dim]


def infer_timm_model(dino_dim, fallback='vit_small_patch14_dinov2.lvd142m'):
    model_by_dim = {
        384: 'vit_small_patch14_dinov2.lvd142m',
        768: 'vit_base_patch14_dinov2.lvd142m',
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
print(f"Loading ClsSVDD model: {args.model_path}")
ckpt       = torch.load(args.model_path, map_location=device, weights_only=False)
cfg        = ckpt['config']
LATENT_DIM = cfg['LATENT_DIM']
DINO_DIM   = cfg.get('DINO_DIM', cfg.get('dino_dim', ckpt['cls_projector']['net.0.weight'].shape[1]))
hidden_dim = ckpt['cls_projector']['net.0.weight'].shape[0]
timm_model = cfg.get('TIMM_MODEL', cfg.get('timm_model', infer_timm_model(DINO_DIM)))

cls_projector = CLSProjector(DINO_DIM, LATENT_DIM, hidden_dim).to(device)
cls_projector.load_state_dict(ckpt['cls_projector'])
cls_projector.eval()
print(f"CLS projector loaded  (dino_dim={DINO_DIM}, hidden_dim={hidden_dim}, latent_dim={LATENT_DIM})")

cls_centers_np = ckpt.get('cls_centers', None)   # [K, latent_dim] or None
if cls_centers_np is not None:
    print(f"SVDD centers loaded: {cls_centers_np.shape}")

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

# Mild = same augmentation used during training
_aug_mild = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomApply([
        transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1),
                                interpolation=transforms.InterpolationMode.BICUBIC)
    ], p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
    transforms.RandomGrayscale(p=0.1),
])

# Strong = OOD augmentations that push latents out of the training distribution
_aug_strong_pil = transforms.Compose([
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
_aug_strong_tensor = transforms.RandomApply(
    [transforms.RandomErasing(p=1.0, scale=(0.1, 0.4), ratio=(0.3, 3.0), value=0)], p=0.5
)

def _apply_aug(img):
    """Apply selected augmentation pipeline to a PIL image, return tensor."""
    if args.aug_strength == 'strong':
        img = _aug_strong_pil(img)
        x   = dino_transform(img)
        x   = _aug_strong_tensor(x)
    else:
        img = _aug_mild(img)
        x   = dino_transform(img)
    return x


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
    image_paths  = []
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
# EXTRACT CLS LATENTS  (one vector per image — no patch averaging)
# ==============================================================================
if os.path.exists(CACHE_FILE):
    print(f"Loading cached latents: {CACHE_FILE}")
    cache      = np.load(CACHE_FILE, allow_pickle=True)
    latent_arr = cache['latent_arr']
    colors_arr = cache['colors_arr']
    print(f"Loaded {len(latent_arr)} cached latents.")
else:
    print("Extracting CLS latents...")
    latent_list, color_list = [], []

    with torch.no_grad():
        for i, path in enumerate(image_paths):
            if i % 50 == 0:
                print(f"  {i+1}/{len(image_paths)}")

            img   = Image.open(path).convert('RGB')
            x     = dino_transform(img).unsqueeze(0).to(device)
            feats = dino_model.forward_features(x)    # [1, 257, 384]

            cls_feat = feats[:, 0, :]                 # [1, 384]  — CLS token only
            z_cls    = cls_projector(cls_feat)        # [1, latent_dim]

            latent_list.append(z_cls.squeeze(0).cpu().numpy())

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
# EXTRACT AUGMENTED LATENTS  (--aug_viz, always fresh — stochastic)
# ==============================================================================
aug_latents = None
aug_colors  = None
if args.aug_viz:
    if args.aug_repeats < 1.0:
        n_sample  = max(1, int(len(image_paths) * args.aug_repeats))
        aug_paths = list(np.random.choice(image_paths, size=n_sample, replace=False))
        if MODE == 'multi':
            _idx_map  = {p: i for i, p in enumerate(image_paths)}
            aug_mlabels = [_multi_labels[_idx_map[p]] for p in aug_paths]
    else:
        aug_paths   = image_paths * int(args.aug_repeats)
        if MODE == 'multi':
            aug_mlabels = _multi_labels * int(args.aug_repeats)

    print(f"\nExtracting {len(aug_paths)} augmented latents (strength={args.aug_strength})...")
    _aug_list, _aug_col_list = [], []
    with torch.no_grad():
        for i, path in enumerate(aug_paths):
            if i % 50 == 0:
                print(f"  {i+1}/{len(aug_paths)}")
            img = Image.open(path).convert('RGB')
            x   = _apply_aug(img).unsqueeze(0).to(device)
            feats    = dino_model.forward_features(x)
            cls_feat = feats[:, 0, :]
            z_cls    = cls_projector(cls_feat)
            _aug_list.append(z_cls.squeeze(0).cpu().numpy())
            if MODE == 'single':
                _aug_col_list.append(path_to_color(path))
            else:
                _aug_col_list.append(MULTI_CATEGORY_COLORS[aug_mlabels[i]])
    aug_latents = np.vstack(_aug_list)
    aug_colors  = np.array(_aug_col_list)
    print(f"Augmented latents shape: {aug_latents.shape}")
# ==============================================================================
# PCA  (fit on original + augmented combined when aug_viz is on)
# ==============================================================================
print("Running PCA...")
_fit_arr   = np.vstack([latent_arr, aug_latents]) if aug_latents is not None else latent_arr
pca        = PCA(n_components=2)
_all_pca   = pca.fit_transform(_fit_arr)
latent_pca = _all_pca[:len(latent_arr)]
aug_pca    = _all_pca[len(latent_arr):] if aug_latents is not None else None
print(f"PCA variance explained: {sum(pca.explained_variance_ratio_):.2%}")

# ==============================================================================
# UMAP  (fit on original + augmented combined when aug_viz is on)
# ==============================================================================
print("Running UMAP...")
umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
_all_umap    = umap_reducer.fit_transform(_fit_arr)
latent_umap  = _all_umap[:len(latent_arr)]
aug_umap     = _all_umap[len(latent_arr):] if aug_latents is not None else None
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
row_ind, col_ind     = linear_sum_assignment(-cost_matrix)
cluster_to_label     = {col_ind[i]: row_ind[i] for i in range(num_classes)}
id_to_label          = {v: k for k, v in label_to_id.items()}
predicted_labels     = np.array([cluster_to_label[c] for c in cluster_ids])

accuracy    = np.mean(predicted_labels == true_labels)
ari         = adjusted_rand_score(true_labels, cluster_ids)
nmi         = normalized_mutual_info_score(true_labels, cluster_ids)
conf_matrix = confusion_matrix(true_labels, predicted_labels)

# Silhouette
sil_n    = min(5000, len(latent_arr))
rng      = np.random.default_rng(42)
sil_idx  = rng.choice(len(latent_arr), size=sil_n, replace=False)
sil_global   = silhouette_score(latent_arr[sil_idx], cluster_ids[sil_idx])
sil_samples  = silhouette_samples(latent_arr[sil_idx], cluster_ids[sil_idx])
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
ax_cm.set_title("ClsSVDD Clustering Confusion Matrix\n(Hungarian-matched)",
                fontsize=13, fontweight='bold')
plt.colorbar(im, ax=ax_cm)
for i in range(num_classes):
    for j in range(num_classes):
        ax_cm.text(j, i, str(conf_matrix[i, j]), ha='center', va='center',
                   color='white' if conf_matrix[i, j] > conf_matrix.max() / 2 else 'black')
plt.tight_layout()
plt.savefig("ClsSVDD_ConfusionMatrix.png", dpi=300, bbox_inches='tight')
print("\nSaved: ClsSVDD_ConfusionMatrix.png")
plt.show()

# ==============================================================================
# PLOT — Silhouette
# ==============================================================================
fig_sil, ax_sil = plt.subplots(figsize=(10, 6))
ax_sil.set_title("ClsSVDD Silhouette Plot per Cluster", fontsize=13, fontweight='bold')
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
plt.savefig("ClsSVDD_Silhouette.png", dpi=300, bbox_inches='tight')
print("Saved: ClsSVDD_Silhouette.png")
plt.show()

# ==============================================================================
# PLOT — 2x2 PCA & UMAP (ground truth + clusters)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(18, 14))

for col, (pts, aug_pts, space, xl, yl) in enumerate([
    (latent_pca,  aug_pca,  "PCA",  "PCA Component 1",  "PCA Component 2"),
    (latent_umap, aug_umap, "UMAP", "UMAP Component 1", "UMAP Component 2"),
]):
    # Ground truth (+ augmented overlay if aug_viz)
    ax = axes[0][col]
    title_suffix = " + Augmented" if aug_latents is not None else ""
    ax.set_title(f"2D {space} — Ground Truth Labels{title_suffix} (ClsSVDD z_cls)",
                 fontsize=13, fontweight='bold')
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(True, alpha=0.3)
    for color in unique_colors:
        mask = colors_arr == color
        ax.scatter(pts[mask, 0], pts[mask, 1], c=color, alpha=0.6,
                   label=_color_to_label.get(color, color), s=30)
    if aug_latents is not None and aug_pts is not None:
        for color in np.unique(aug_colors):
            mask = aug_colors == color
            ax.scatter(aug_pts[mask, 0], aug_pts[mask, 1], c=color,
                       marker='X', alpha=0.55, s=45, edgecolors='black', linewidths=0.4,
                       label=f'{_color_to_label.get(color, color)} aug')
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
plt.savefig("ClsSVDD_PCA_UMAP.png", dpi=300, bbox_inches='tight')
print("Saved: ClsSVDD_PCA_UMAP.png")
plt.show()

# ==============================================================================
# DISTANCE-TO-CENTER HISTOGRAM  (only when aug_viz + cls_centers available)
# ==============================================================================
if aug_latents is not None and cls_centers_np is not None:
    def _svdd_distance(latents, centers):
        diffs = latents[:, None, :] - centers[None, :, :]
        return np.linalg.norm(diffs, axis=-1).min(axis=1)

    orig_dists = _svdd_distance(latent_arr, cls_centers_np)
    aug_dists  = _svdd_distance(aug_latents, cls_centers_np)
    r_threshold = float(np.max(orig_dists))
    print(f"\nDistance threshold (max training): {r_threshold:.4f}")

    def _norm_hist(dists, bins):
        counts, _ = np.histogram(dists, bins=bins)
        return counts / counts.max() if counts.max() > 0 else counts.astype(float)

    _all_d  = np.concatenate([orig_dists, aug_dists])
    _x_max  = np.percentile(_all_d, 99) * 1.1
    _bins   = np.linspace(0, _x_max, 40)

    unique_cats = np.unique(colors_arr)
    N_COLS = min(len(unique_cats), 4)
    N_ROWS = int(np.ceil(len(unique_cats) / N_COLS))

    fig_dist, axes_d = plt.subplots(N_ROWS, N_COLS,
                                    figsize=(5 * N_COLS, 4 * N_ROWS), sharey=True)
    fig_dist.suptitle(
        f"Distance to SVDD Center — Training vs Augmented  (strength={args.aug_strength})",
        fontsize=13, fontweight='bold')
    axes_d_flat = np.array(axes_d).flatten()

    for i, cat_color in enumerate(unique_cats):
        ax = axes_d_flat[i]
        cat_mask     = colors_arr  == cat_color
        aug_cat_mask = aug_colors  == cat_color
        cat_label    = _color_to_label.get(cat_color, cat_color)

        nd_orig = _norm_hist(orig_dists[cat_mask], _bins)
        nd_aug  = _norm_hist(aug_dists[aug_cat_mask] if aug_cat_mask.sum() else np.array([0.0]), _bins)

        ax.bar(_bins[:-1], nd_orig, width=np.diff(_bins), align='edge',
               color='steelblue', alpha=0.35, edgecolor='none')
        ax.step(np.append(_bins[:-1], _bins[-1]), np.append(nd_orig, 0),
                color='steelblue', lw=1.5, where='post',
                label=f'Training (n={cat_mask.sum()})')

        ax.bar(_bins[:-1], nd_aug, width=np.diff(_bins), align='edge',
               color='tomato', alpha=0.45, edgecolor='none')
        ax.step(np.append(_bins[:-1], _bins[-1]), np.append(nd_aug, 0),
                color='tomato', lw=1.5, where='post',
                label=f'Augmented (n={aug_cat_mask.sum()})')

        ax.axvline(r_threshold, color='royalblue', lw=1.5, ls='--',
                   label=f'Threshold: {r_threshold:.3f}')
        ax.set_title(cat_label, fontsize=10, fontweight='bold')
        ax.set_xlabel("Distance to center"); ax.set_ylabel("Density")
        ax.set_ylim(0, 1.05); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    for j in range(len(unique_cats), len(axes_d_flat)):
        axes_d_flat[j].set_visible(False)

    plt.tight_layout()
    plt.savefig("ClsSVDD_DistHist_AugViz.png", dpi=300, bbox_inches='tight')
    print("Saved: ClsSVDD_DistHist_AugViz.png")
    plt.show()

# ==============================================================================
# ANOMALY EVALUATION — Normal vs Anomaly distance histograms + ROC/PR metrics
# Activated with --eval_anomaly.
# Multi mode: uses MVTec test/good (normal) vs test/<defect> (anomaly) per category.
# Single mode: uses training images as normal + --anomaly_dir as anomaly.
# ==============================================================================
if args.eval_anomaly:
    if cls_centers_np is None:
        print("[eval_anomaly] Skipped: no SVDD centers found in checkpoint.")
    else:
        # --- Build per-category {normal: [...], anomaly: [...]} path dicts ---
        if MODE == 'multi':
            cat_test_data = {}
            for cat in MULTI_CATEGORY_FOLDERS:
                test_base    = os.path.join(_MVTEC_BASE, cat, 'test')
                normal_paths = get_image_paths(os.path.join(test_base, 'good'))
                anomaly_paths = []
                if os.path.isdir(test_base):
                    for defect_dir in sorted(os.listdir(test_base)):
                        full_path = os.path.join(test_base, defect_dir)
                        if defect_dir != 'good' and os.path.isdir(full_path):
                            anomaly_paths += get_image_paths(full_path)
                cat_test_data[cat] = {'normal': normal_paths, 'anomaly': anomaly_paths}
        else:  # single
            if not args.anomaly_dir:
                print("[eval_anomaly] Skipped: --anomaly_dir required in single mode.")
                cat_test_data = None
            else:
                cat_test_data = {
                    'dataset': {
                        'normal':  image_paths,
                        'anomaly': get_image_paths(args.anomaly_dir),
                    }
                }

        if cat_test_data:
            # --- Helper: extract CLS latents for a list of paths ---
            def _extract_latents_for_eval(paths):
                vecs = []
                with torch.no_grad():
                    for p in paths:
                        img   = Image.open(p).convert('RGB')
                        x     = dino_transform(img).unsqueeze(0).to(device)
                        feats = dino_model.forward_features(x)
                        z     = cls_projector(feats[:, 0, :])
                        vecs.append(z.squeeze(0).cpu().numpy())
                return np.vstack(vecs) if vecs else np.empty((0, LATENT_DIM))

            def _svdd_dist_eval(latents):
                diffs = latents[:, None, :] - cls_centers_np[None, :, :]
                return np.linalg.norm(diffs, axis=-1).min(axis=1)

            cats = list(cat_test_data.keys())
            n_cats = len(cats)
            fig_ae, axes_ae = plt.subplots(n_cats, 2,
                                           figsize=(12, 4 * n_cats),
                                           squeeze=False)
            fig_ae.suptitle(
                "Anomaly Evaluation — Distance Histogram & ROC Curve per Category",
                fontsize=13, fontweight='bold')

            metrics_summary = {}
            for i, cat in enumerate(cats):
                norm_paths = cat_test_data[cat]['normal']
                anom_paths = cat_test_data[cat]['anomaly']
                print(f"\n[eval_anomaly] {cat}: {len(norm_paths)} normal, {len(anom_paths)} anomaly")

                norm_latents = _extract_latents_for_eval(norm_paths)
                anom_latents = _extract_latents_for_eval(anom_paths)

                if len(norm_latents) == 0 or len(anom_latents) == 0:
                    print(f"  [eval_anomaly] Skipping {cat}: empty split.")
                    axes_ae[i, 0].set_visible(False)
                    axes_ae[i, 1].set_visible(False)
                    continue

                norm_dists = _svdd_dist_eval(norm_latents)
                anom_dists = _svdd_dist_eval(anom_latents)

                scores = np.concatenate([norm_dists, anom_dists])
                labels = np.concatenate([
                    np.zeros(len(norm_dists)),
                    np.ones(len(anom_dists))
                ])

                roc_auc = roc_auc_score(labels, scores)
                pr_auc  = average_precision_score(labels, scores)
                fpr, tpr, thresh_roc = roc_curve(labels, scores)
                # F1_max: maximum F1 over all thresholds (threshold-free, ref [58])
                prec_pr, rec_pr, _ = precision_recall_curve(labels, scores)
                _f1_arr = 2 * prec_pr * rec_pr / (prec_pr + rec_pr + 1e-8)
                f1_max  = float(_f1_arr.max())
                # Youden's J optimal threshold (for histogram annotation)
                opt_thresh = thresh_roc[np.argmax(tpr - fpr)]

                metrics_summary[cat] = {
                    'ROC-AUC':       roc_auc,
                    'AP':            pr_auc,
                    'F1_max':        f1_max,
                    'Opt-Threshold': opt_thresh,
                    'N-normal':      len(norm_dists),
                    'N-anomaly':     len(anom_dists),
                }

                # ---- Histogram ----
                ax_h = axes_ae[i, 0]
                all_d = np.concatenate([norm_dists, anom_dists])
                bins  = np.linspace(all_d.min(), all_d.max(), 40)
                ax_h.hist(norm_dists, bins=bins, alpha=0.6, color='steelblue',
                          density=True, label=f'Normal (n={len(norm_dists)})')
                ax_h.hist(anom_dists, bins=bins, alpha=0.6, color='tomato',
                          density=True, label=f'Anomaly (n={len(anom_dists)})')
                ax_h.axvline(norm_dists.mean(), color='steelblue', ls='--', lw=1.5,
                             label=f'Normal mean={norm_dists.mean():.3f}')
                ax_h.axvline(anom_dists.mean(), color='tomato', ls='--', lw=1.5,
                             label=f'Anomaly mean={anom_dists.mean():.3f}')
                ax_h.axvline(opt_thresh, color='black', ls='-', lw=1.5,
                             label=f'Threshold={opt_thresh:.3f}')
                ax_h.set_title(f"{cat} — Distance Histogram  (F1_max={f1_max:.3f})",
                               fontsize=11, fontweight='bold')
                ax_h.set_xlabel("Distance to nearest SVDD center")
                ax_h.set_ylabel("Density")
                ax_h.legend(fontsize=8)
                ax_h.grid(True, alpha=0.3)

                # ---- ROC curve ----
                ax_r = axes_ae[i, 1]
                ax_r.plot(fpr, tpr, color='royalblue', lw=2,
                          label=f'AU-ROC = {roc_auc:.4f}')
                ax_r.plot([0, 1], [0, 1], 'k--', lw=1)
                ax_r.set_title(f"{cat} — ROC Curve  (AP={pr_auc:.4f}  F1_max={f1_max:.4f})",
                               fontsize=11, fontweight='bold')
                ax_r.set_xlabel("False Positive Rate")
                ax_r.set_ylabel("True Positive Rate")
                ax_r.legend(fontsize=9)
                ax_r.grid(True, alpha=0.3)
                ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1.05)

            plt.tight_layout()
            out_ae = f"{_model_stem}_AnomalyEval.png"
            plt.savefig(out_ae, dpi=300, bbox_inches='tight')
            print(f"\nSaved: {out_ae}")
            plt.show()

            # ---- Metrics table ----
            if metrics_summary:
                print("\n" + "=" * 76)
                print(f"{'Category':<20} {'AU-ROC':>9} {'AP':>9} "
                      f"{'F1_max':>9} {'Threshold':>12} {'N-norm':>8} {'N-anom':>8}")
                print("-" * 76)
                for cat, m in metrics_summary.items():
                    print(f"{cat:<20} {m['ROC-AUC']:>9.4f} {m['AP']:>9.4f} "
                          f"{m['F1_max']:>9.4f} {m['Opt-Threshold']:>12.4f} "
                          f"{m['N-normal']:>8} {m['N-anomaly']:>8}")
                print("=" * 76)

# ==============================================================================
# SUMMARY
# ==============================================================================
print("\n" + "="*60)
print(f"Model:               {args.model_path}")
print(f"Latent dimension:    {LATENT_DIM}")
print(f"Images:              {len(image_paths)}")
print(f"Terrain classes:     {num_classes}")
print(f"Representation:      z_cls (CLS token, no patch averaging)")
print(f"PCA variance:        {sum(pca.explained_variance_ratio_):.2%}")
print(f"Clustering accuracy: {accuracy:.2%}")
print(f"ARI:                 {ari:.4f}")
print(f"NMI:                 {nmi:.4f}")
print(f"Silhouette:          {sil_global:.4f}")
print("="*60)
