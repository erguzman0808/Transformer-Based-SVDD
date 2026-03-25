# -*- coding: utf-8 -*-
"""
ClsSVDD Deploy Visualization — MVTec (bottle / pill / wood)
============================================================
Reuses the training latent cache from Dinov2_ClsSVDD_DimReduction.py.
Fits PCA and UMAP on training data, then projects all three MVTec test
categories (bottle, pill, wood) — normal + every anomaly subfolder —
into the same latent space.

Plot layout  (2 rows × 2 cols):
  Row 0 — Training points colored by category (background reference)
  Row 1 — Training (gray) + normal test (filled circle) + anomalies
           (distinct marker per anomaly type), all colored by category

Usage:
    python3 Dinov2_ClsSVDD_DeployViz.py \
        --model_path clssvdd_patchrecon_vitb14_K3_nu0.05_eta0.1_lambda1.pth \
        --cache      clssvdd_latents_cache_mvtec.npz

    # Optionally override the MVTec base path:
    python3 Dinov2_ClsSVDD_DeployViz.py \
        --model_path clssvdd_patchrecon_vitb14_K3_nu0.05_eta0.1_lambda1.pth \
        --cache      clssvdd_latents_cache_mvtec.npz \
        --mvtec_base /path/to/mvtec_anomaly_detection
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
import umap.umap_ as umap
import matplotlib.pyplot as plt

from sklearn.metrics import (roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve,
                             classification_report, confusion_matrix, f1_score,
                             silhouette_score, silhouette_samples)
import timm

# ==============================================================================
# ARGS
# ==============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--model_path', type=str, required=True)
parser.add_argument('--cache',      type=str, default=None,
                    help='Training latent cache from Dinov2_ClsSVDD_DimReduction.py. Defaults to {model_stem}_multi_cache.npz.')
parser.add_argument('--mvtec_base', type=str, default=None,
                    help='Override auto-detected MVTec base path.')
parser.add_argument('--category', type=str, nargs='+', default=None,
                    help='One or more MVTec categories to include '
                         '(e.g. --category bottle pill wood). Default: all available.')
parser.add_argument('--deploy_cache', type=str, default=None,
                    help='Cache file for test-set latents. Defaults to deploy_mvtec_cache_{category}.npz.')
parser.add_argument('--max_images',   type=int, default=None,
                    help='Cap images per split (useful for quick testing).')
parser.add_argument('--K',            type=int, default=None,
                    help='If set, fit K-Means with K clusters on training latents and evaluate '
                         'using distance-to-nearest-center (mirrors Dinov2_DimReduction.py --eval_anomaly). '
                         'E.g. --K 100 for fine-grained coverage of the training distribution.')
parser.add_argument('--aug_viz',      action='store_true',
                    help='Replace anomaly data with augmented normal images.')
parser.add_argument('--aug_repeats',  type=float, default=5,
                    help='Augmented copies per training image. Integer (e.g. 3) repeats each image N times. '
                         'Fraction < 1 (e.g. 0.5) randomly samples that fraction of training images once (default 5).')
parser.add_argument('--aug_strength', type=str, default='mild',
                    choices=['mild', 'strong'],
                    help='mild = training augmentations; strong = OOD augmentations that push representations out-of-distribution (default: mild).')
parser.add_argument('--preview_aug',  action='store_true',
                    help='Save a grid showing original vs augmented training images, then exit.')
args = parser.parse_args()

_model_stem = os.path.splitext(os.path.basename(args.model_path))[0]

# ==============================================================================
# AUTO-DETECT MVTEC PATH  (cluster vs local)
# ==============================================================================
_CLUSTER_BASE = '/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images'
_LOCAL_BASE   = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images'
_DATA_BASE    = _CLUSTER_BASE if os.path.isdir(_CLUSTER_BASE) else _LOCAL_BASE
_MVTEC        = args.mvtec_base or os.path.join(_DATA_BASE, 'mvtec_anomaly_detection')
print(f"MVTec base: {_MVTEC}")

# ==============================================================================
# TEST CATEGORIES — auto-detected from MVTec directory
# ==============================================================================
ANOMALY_MARKERS = ['X', '^', 'D', 's', 'P', '*', 'v', '<', '>']

# Auto-detect all available MVTec categories
_ALL_MVTEC_CATS = sorted([
    d for d in os.listdir(_MVTEC)
    if os.path.isdir(os.path.join(_MVTEC, d, 'train', 'good'))
]) if os.path.isdir(_MVTEC) else []

# Apply --category filter (list or None = all)
_selected_cats = args.category if args.category else _ALL_MVTEC_CATS
_unknown = [c for c in _selected_cats if c not in _ALL_MVTEC_CATS]
if _unknown:
    raise ValueError(f"Unknown categories: {_unknown}. Available: {_ALL_MVTEC_CATS}")

# Fixed colors for original 3 categories (kept to stay consistent with training caches)
_FIXED_COLORS = {'bottle': 'royalblue', 'pill': 'tomato', 'wood': 'forestgreen'}
_PALETTE = [
    'royalblue', 'tomato', 'forestgreen', 'darkorange', 'mediumpurple',
    'deepskyblue', 'crimson', 'limegreen', 'gold', 'saddlebrown',
    'hotpink', 'teal', 'navy', 'olive', 'darkviolet',
]
_palette_extra = [c for c in _PALETTE if c not in _FIXED_COLORS.values()]
_extra_idx = 0

# Assign colors over ALL categories in sorted order first so the mapping is
# consistent with DimReduction.py regardless of which subset is selected.
_all_cat_colors = {}
_extra_idx_all  = 0
for _cat in sorted(_ALL_MVTEC_CATS):
    if _cat in _FIXED_COLORS:
        _all_cat_colors[_cat] = _FIXED_COLORS[_cat]
    else:
        _all_cat_colors[_cat] = _palette_extra[_extra_idx_all % len(_palette_extra)]
        _extra_idx_all += 1

# Build categories dict dynamically — auto-discover anomaly subdirs per category
categories = {}
for cat in _selected_cats:
    _color = _all_cat_colors.get(cat, _palette_extra[0])
    _test_base = os.path.join(_MVTEC, cat, 'test')
    _anomaly_dirs = {}
    if os.path.isdir(_test_base):
        for _d in sorted(os.listdir(_test_base)):
            if _d != 'good' and os.path.isdir(os.path.join(_test_base, _d)):
                _anomaly_dirs[_d] = os.path.join(_test_base, _d)
    categories[cat] = {
        'color':     _color,
        'train':     os.path.join(_MVTEC, cat, 'train', 'good'),
        'normal':    os.path.join(_MVTEC, cat, 'test', 'good'),
        'anomalies': _anomaly_dirs,
    }

print(f"Selected categories ({len(_selected_cats)}): {_selected_cats}")

# Default cache names are unique to the model and category selection
_cache_suffix = '_'.join(_selected_cats) if args.category else 'all'
_train_cache  = args.cache          or f'{_model_stem}_multi_cache.npz'
_deploy_cache = args.deploy_cache or f'{_model_stem}_deploy_{_cache_suffix}.npz'

# ==============================================================================
# ARCHITECTURE  (must match training)
# ==============================================================================
PATCH_SIZE = 14
IMG_SIZE   = 518
DINO_DIM   = 384  # overridden from checkpoint below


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
        return self.net(x)


# ==============================================================================
# DEVICE & MODEL
# ==============================================================================
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

print(f"Loading ClsSVDD model: {args.model_path}")
ckpt       = torch.load(args.model_path, map_location=device, weights_only=False)
cfg        = ckpt['config']
LATENT_DIM = cfg['LATENT_DIM']
DINO_DIM   = cfg.get('DINO_DIM', DINO_DIM)

hidden_dim    = ckpt['cls_projector']['net.0.weight'].shape[0]
cls_projector = CLSProjector(DINO_DIM, LATENT_DIM, hidden_dim).to(device)
cls_projector.load_state_dict(ckpt['cls_projector'])
cls_projector.eval()
print(f"CLS projector loaded (latent_dim={LATENT_DIM}, hidden_dim={hidden_dim})")

timm_model = cfg.get('TIMM_MODEL', 'vit_small_patch14_dinov2.lvd142m')
print(f"Loading DINOv2 backbone: {timm_model}")
dino_model = timm.create_model(
    timm_model, pretrained=True,
    num_classes=0, global_pool='', img_size=IMG_SIZE
).to(device).eval()
for p in dino_model.parameters():
    p.requires_grad_(False)
print("DINOv2 loaded and frozen.")

# ==============================================================================
# TRANSFORMS
# ==============================================================================
dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


# Mild = same augmentation pipeline used during training (Dinov2_ClsSVDD.py)
_spatial_aug_mild = transforms.Compose([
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

# Strong = OOD augmentations designed to push latents out of the training distribution.
# DINOv2 is invariant to mild geometric/photometric shifts (that's what it was trained with),
# so we use: large rotations, aggressive cropping, erasing, and pixel-level distortions.
# PIL-stage (applied before ToTensor):
_spatial_aug_strong = transforms.Compose([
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
# Tensor-stage (applied after ToTensor — RandomErasing requires a tensor):
_tensor_aug_strong = transforms.RandomApply(
    [transforms.RandomErasing(p=1.0, scale=(0.1, 0.4), ratio=(0.3, 3.0), value=0)], p=0.5
)

spatial_aug = _spatial_aug_strong if args.aug_strength == 'strong' else _spatial_aug_mild
print(f"Augmentation strength: {args.aug_strength}")


# ==============================================================================
# AUGMENTATION PREVIEW  (--preview_aug)
# Shows original + N augmented versions for a few training images, then exits.
# ==============================================================================
if args.preview_aug:
    import random as _random

    # Pick a source folder: use the first available category's train folder
    _preview_cat = args.category or 'bottle'
    _preview_folder = categories[_preview_cat]['train']
    _all_preview = sorted([
        os.path.join(_preview_folder, f)
        for f in os.listdir(_preview_folder)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    N_IMGS    = min(4, len(_all_preview))       # number of source images
    N_AUGS    = 6                               # augmented copies per image
    _selected = _random.sample(_all_preview, N_IMGS)

    fig_prev, axes_prev = plt.subplots(N_IMGS, N_AUGS + 1,
                                       figsize=(3 * (N_AUGS + 1), 3 * N_IMGS))
    fig_prev.suptitle(
        f"Augmentation Preview — strength={args.aug_strength}  "
        f"(col 0 = original, cols 1–{N_AUGS} = augmented)",
        fontsize=13, fontweight='bold'
    )

    _to_pil = transforms.ToPILImage()
    _unnorm  = transforms.Compose([
        transforms.Normalize(mean=[0., 0., 0.], std=[1/0.229, 1/0.224, 1/0.225]),
        transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1., 1., 1.]),
    ])

    for row, img_path in enumerate(_selected):
        orig = Image.open(img_path).convert('RGB')
        orig_disp = orig.resize((IMG_SIZE, IMG_SIZE))

        axes_prev[row][0].imshow(orig_disp)
        axes_prev[row][0].set_title('original', fontsize=8)
        axes_prev[row][0].axis('off')

        for col in range(1, N_AUGS + 1):
            aug_img = spatial_aug(orig)
            # Apply tensor-stage erasing if strong, then unnormalize for display
            x_t = dino_transform(aug_img)
            if args.aug_strength == 'strong':
                x_t = _tensor_aug_strong(x_t)
            disp = _to_pil(_unnorm(x_t).clamp(0, 1))
            axes_prev[row][col].imshow(disp)
            axes_prev[row][col].set_title(f'aug {col}', fontsize=8)
            axes_prev[row][col].axis('off')

    plt.tight_layout()
    _out_prev = f"aug_preview_{args.aug_strength}.png"
    plt.savefig(_out_prev, dpi=150, bbox_inches='tight')
    print(f"Saved augmentation preview: {_out_prev}")
    plt.show()
    import sys; sys.exit(0)


def get_image_paths(folder):
    exts = ('.png', '.jpg', '.jpeg')
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(exts):
                paths.append(os.path.join(root, f))
    return sorted(paths)


def extract_latent_single(path):
    img      = Image.open(path).convert('RGB')
    x        = dino_transform(img).unsqueeze(0).to(device)
    feats    = dino_model.forward_features(x)   # [1, N+1, D]
    cls_feat = feats[:, 0, :]                   # [1, D]
    z        = cls_projector(cls_feat)           # [1, latent_dim]
    return z.squeeze(0).cpu().numpy()


def extract_latent_augmented(path):
    """Apply spatial_aug (PIL) + optional tensor_aug, then extract latent."""
    img = Image.open(path).convert('RGB')
    img = spatial_aug(img)                              # PIL-stage augmentations
    x   = dino_transform(img).unsqueeze(0)             # → [1, 3, H, W] tensor
    if args.aug_strength == 'strong':
        x = _tensor_aug_strong(x.squeeze(0)).unsqueeze(0)   # RandomErasing (tensor-stage)
    x       = x.to(device)
    feats   = dino_model.forward_features(x)
    cls_feat = feats[:, 0, :]
    z        = cls_projector(cls_feat)
    return z.squeeze(0).cpu().numpy()


# ==============================================================================
# LOAD TRAINING LATENTS
# ==============================================================================
print("")
if os.path.exists(_train_cache):
    print(f"Loading training cache: {_train_cache}")
    _d = np.load(_train_cache, allow_pickle=True)
    train_latents = _d['latent_arr']
    train_colors  = _d['colors_arr']
else:
    raise FileNotFoundError(
        f"Training cache not found: {_train_cache}\n"
        "Run Dinov2_ClsSVDD_DimReduction.py --mode multi first."
    )
print(f"Training latents: {train_latents.shape}  categories: {np.unique(train_colors)}")
if len(train_latents) == 0:
    raise RuntimeError(
        f"Training cache is empty: {_train_cache}\n"
        "Delete it and re-run:  python3 Dinov2_ClsSVDD_DimReduction.py --mode multi"
    )

# When a subset of categories is requested, restrict training points to those categories
if args.category is not None:
    _selected_colors = [categories[cat]['color'] for cat in _selected_cats]
    _mask = np.isin(train_colors, _selected_colors)
    train_latents = train_latents[_mask]
    train_colors  = train_colors[_mask]
    print(f"Filtered training to {_selected_cats}: {train_latents.shape[0]} points")
    if len(train_latents) == 0:
        raise RuntimeError(
            f"No training points found for {_selected_cats} in cache: {_train_cache}\n"
            "The cache was likely generated with a different set of categories.\n"
            "Delete it and re-run:  python3 Dinov2_ClsSVDD_DimReduction.py --mode multi"
        )

# ==============================================================================
# BUILD FLAT TEST-SET LIST  (all categories, normal + anomalies)
# ==============================================================================
all_paths      = []
all_category   = []
all_split      = []
all_colors     = []
all_markers    = []
all_is_anomaly = []

for cat, cfg_cat in categories.items():
    color = cfg_cat['color']

    # Normal (test/good)
    paths = get_image_paths(cfg_cat['normal'])
    if args.max_images:
        paths = paths[:args.max_images]
    print(f"  {cat}/normal         : {len(paths)} images")
    all_paths.extend(paths)
    all_category.extend([cat]     * len(paths))
    all_split.extend(['normal']   * len(paths))
    all_colors.extend([color]     * len(paths))
    all_markers.extend(['o']      * len(paths))
    all_is_anomaly.extend([False] * len(paths))

    if args.aug_viz:
        # Replace anomaly subfolders with augmented copies of training images
        train_paths = get_image_paths(cfg_cat['train'])
        if args.max_images:
            train_paths = train_paths[:args.max_images]
        if args.aug_repeats < 1.0:
            # Fraction mode: randomly sample that fraction of training images (no repeats)
            n_sample  = max(1, int(len(train_paths) * args.aug_repeats))
            aug_paths = list(np.random.choice(train_paths, size=n_sample, replace=False))
        else:
            # Integer mode: repeat each training image N times
            aug_paths = train_paths * int(args.aug_repeats)
        print(f"  {cat}/augmented      : {len(aug_paths)} images  (aug_repeats={args.aug_repeats}, {len(train_paths)} training)")
        all_paths.extend(aug_paths)
        all_category.extend([cat]          * len(aug_paths))
        all_split.extend(['augmented']     * len(aug_paths))
        all_colors.extend([color]          * len(aug_paths))
        all_markers.extend(['X']           * len(aug_paths))
        all_is_anomaly.extend([True]       * len(aug_paths))
    else:
        # Anomaly subfolders
        for idx, (anom_name, anom_folder) in enumerate(cfg_cat['anomalies'].items()):
            if not os.path.isdir(anom_folder):
                print(f"  [skip] {cat}/{anom_name}: folder not found")
                continue
            paths = get_image_paths(anom_folder)
            if args.max_images:
                paths = paths[:args.max_images]
            marker = ANOMALY_MARKERS[idx % len(ANOMALY_MARKERS)]
            print(f"  {cat}/{anom_name:<20}: {len(paths)} images  marker={marker}")
            all_paths.extend(paths)
            all_category.extend([cat]      * len(paths))
            all_split.extend([anom_name]   * len(paths))
            all_colors.extend([color]      * len(paths))
            all_markers.extend([marker]    * len(paths))
            all_is_anomaly.extend([True]   * len(paths))

print(f"\nTotal test images: {len(all_paths)}")

all_category   = np.array(all_category)
all_split      = np.array(all_split)
all_colors     = np.array(all_colors)
all_markers    = np.array(all_markers)
all_is_anomaly = np.array(all_is_anomaly)

# ==============================================================================
# EXTRACT TEST LATENTS  (with caching)
# ==============================================================================
if args.aug_viz:
    # Augmentation is stochastic — always extract fresh, no caching
    print(f"\nExtracting {len(all_paths)} images (augmented mode, no cache)...")
    test_latents = []
    aug_set = set(np.where(all_is_anomaly)[0])   # indices that are augmented
    with torch.no_grad():
        for i, (path, is_aug) in enumerate(zip(all_paths, all_is_anomaly)):
            if i % 50 == 0:
                print(f"  {i+1}/{len(all_paths)}")
            if is_aug:
                test_latents.append(extract_latent_augmented(path))
            else:
                test_latents.append(extract_latent_single(path))
    test_latents = np.vstack(test_latents)
elif os.path.exists(_deploy_cache):
    print(f"\nLoading deploy cache: {_deploy_cache}")
    _dc = np.load(_deploy_cache, allow_pickle=True)
    test_latents = _dc['latent_arr']
    print(f"Loaded {len(test_latents)} latents from cache.")
else:
    print(f"\nExtracting {len(all_paths)} test images...")
    test_latents = []
    with torch.no_grad():
        for i, path in enumerate(all_paths):
            if i % 50 == 0:
                print(f"  {i+1}/{len(all_paths)}")
            test_latents.append(extract_latent_single(path))
    test_latents = np.vstack(test_latents)
    np.savez(_deploy_cache, latent_arr=test_latents)
    print(f"Saved deploy cache: {_deploy_cache}")

print(f"Test latents shape: {test_latents.shape}")

# ==============================================================================
# FIT PCA & UMAP ON TRAINING + TEST (all data combined)
# ==============================================================================
all_latents = np.vstack([train_latents, test_latents])   # [N_train + N_test, D]
N_train     = len(train_latents)

print("\nFitting PCA on train + test data...")
pca        = PCA(n_components=2)
all_pca    = pca.fit_transform(all_latents)
train_pca  = all_pca[:N_train]
test_pca   = all_pca[N_train:]
print(f"PCA variance explained: {sum(pca.explained_variance_ratio_):.2%}")

print("Fitting UMAP on train + test data...")
umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1, n_jobs=1)
all_umap     = umap_reducer.fit_transform(all_latents)
train_umap   = all_umap[:N_train]
test_umap    = all_umap[N_train:]
print("UMAP done.")

# ==============================================================================
# HELPER — draw one panel
# ==============================================================================
def draw_panel(ax, train_2d, test_2d, title, xlabel, ylabel, show_train_colors=False):
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(True, alpha=0.3)

    if show_train_colors:
        # Row 0: training colored by category
        for color in np.unique(train_colors):
            mask = train_colors == color
            # Map color → category name for legend
            cat_name = next((c for c, v in categories.items() if v['color'] == color), color)
            ax.scatter(train_2d[mask, 0], train_2d[mask, 1],
                       c=color, alpha=0.5, s=20, label=f'train: {cat_name}')
        ax.legend(title='Training', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    else:
        # Row 1: training as gray background
        ax.scatter(train_2d[:, 0], train_2d[:, 1],
                   c='lightgray', alpha=0.3, s=15, label=f'Training (N={len(train_2d)})', zorder=1)

        legend_handles = []
        for cat, cfg_cat in categories.items():
            color = cfg_cat['color']

            # Normal points — small filled circle
            mask = (all_category == cat) & (~all_is_anomaly)
            if mask.sum():
                h = ax.scatter(test_2d[mask, 0], test_2d[mask, 1],
                               c=color, marker='o', alpha=0.6, s=30,
                               edgecolors='none', zorder=2, label=f'{cat} — normal')
                legend_handles.append(h)

            # Augmented or anomaly points
            if args.aug_viz:
                mask = (all_category == cat) & (all_split == 'augmented')
                if mask.sum():
                    h = ax.scatter(test_2d[mask, 0], test_2d[mask, 1],
                                   c=color, marker='X', alpha=0.75, s=50,
                                   edgecolors='black', linewidths=0.4, zorder=3,
                                   label=f'{cat} — augmented')
                    legend_handles.append(h)
            else:
                for idx, anom_name in enumerate(cfg_cat['anomalies']):
                    mask = (all_category == cat) & (all_split == anom_name)
                    if mask.sum() == 0:
                        continue
                    marker = ANOMALY_MARKERS[idx % len(ANOMALY_MARKERS)]
                    h = ax.scatter(test_2d[mask, 0], test_2d[mask, 1],
                                   c=color, marker=marker, alpha=0.85, s=65,
                                   edgecolors='black', linewidths=0.5, zorder=3,
                                   label=f'{cat} — {anom_name}')
                    legend_handles.append(h)

        ax.legend(handles=legend_handles, fontsize=7,
                  bbox_to_anchor=(1.05, 1), loc='upper left',
                  title='Category — Split', title_fontsize=8)


# ==============================================================================
# PLOT
#   Single category → 1×2 (PCA | UMAP), overlay only
#   All categories  → 2×2 (training row + overlay row)
# ==============================================================================
spaces = [
    (train_pca,  test_pca,  "PCA",  "PCA Component 1",  "PCA Component 2"),
    (train_umap, test_umap, "UMAP", "UMAP Component 1", "UMAP Component 2"),
]

_cat_title = ', '.join(c.capitalize() for c in _selected_cats)
if len(_selected_cats) == 1:
    # Single category: one row, two columns
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    fig.suptitle(f"ClsSVDD Latent Space — {_cat_title} Test Set",
                 fontsize=15, fontweight='bold')
    for col, (tr_2d, ts_2d, space, xl, yl) in enumerate(spaces):
        draw_panel(axes[col], tr_2d, ts_2d,
                   f"2D {space} — Training + {_cat_title} overlay",
                   xl, yl, show_train_colors=False)
else:
    # Multiple categories: two rows, two columns
    fig, axes = plt.subplots(2, 2, figsize=(22, 16))
    fig.suptitle(f"ClsSVDD Latent Space — MVTec Test Set: {_cat_title}",
                 fontsize=15, fontweight='bold', y=1.01)
    for col, (tr_2d, ts_2d, space, xl, yl) in enumerate(spaces):
        draw_panel(axes[0][col], tr_2d, ts_2d,
                   f"2D {space} — Training (category color)", xl, yl,
                   show_train_colors=True)
        draw_panel(axes[1][col], tr_2d, ts_2d,
                   f"2D {space} — Training + Test overlay", xl, yl,
                   show_train_colors=False)

plt.tight_layout()
out_path = f"ClsSVDD_DeployViz_MVTec_{_cache_suffix}.png"
plt.savefig(out_path, dpi=300, bbox_inches='tight')
print(f"\nSaved: {out_path}")
plt.show()

# ==============================================================================
# DISTANCE-TO-CENTER VISUALIZATION
# ==============================================================================
# Uses the saved SVDD cluster centers and R_final to compute each sample's
# distance to its nearest hypersphere center in latent space.
# Shows three panels:
#   1. KDE of distances — training vs normal vs each anomaly type
#   2. PCA scatter colored by continuous distance (heatmap view)
#   3. Per-split box plot ranked by median distance
# ==============================================================================
print("\nComputing SVDD distances to cluster centers...")

cls_centers_np = ckpt.get('cls_centers', ckpt.get('centers'))   # [K, latent_dim]
NU             = ckpt['config']['NU']

def svdd_distance(latents, centers):
    """Min distance from each latent to any cluster center. Returns [N]."""
    diffs = latents[:, None, :] - centers[None, :, :]   # [N, K, D]
    dists = np.linalg.norm(diffs, axis=-1)               # [N, K]
    return dists.min(axis=1)                             # [N]

train_dists = svdd_distance(train_latents, cls_centers_np)
test_dists  = svdd_distance(test_latents,  cls_centers_np)

# Threshold = max of training distances (100th quantile)
r_threshold = float(np.max(train_dists))
print(f"Empirical threshold (max training distance): {r_threshold:.4f}")


# Build per-split distance arrays for plotting
split_labels   = []   # human-readable name
split_dists    = []   # array of distances
split_is_anom  = []   # bool

split_labels.append('Training (normal)')
split_dists.append(train_dists)
split_is_anom.append(False)

for cat, cfg_cat in categories.items():
    # Normal test
    mask = (all_category == cat) & (~all_is_anomaly)
    if mask.sum():
        split_labels.append(f'{cat} — normal')
        split_dists.append(test_dists[mask])
        split_is_anom.append(False)

    # Each anomaly type
    for anom_name in cfg_cat['anomalies']:
        mask = (all_category == cat) & (all_split == anom_name)
        if mask.sum():
            split_labels.append(f'{cat} — {anom_name}')
            split_dists.append(test_dists[mask])
            split_is_anom.append(True)


def _norm_hist(dists, bins):
    counts, edges = np.histogram(dists, bins=bins)
    norm = counts / counts.max() if counts.max() > 0 else counts.astype(float)
    return norm, edges

# Build per-category training distance lookup (so each subplot only shows its own category's training)
cat_train_dists = {}
for cat, cfg_cat in categories.items():
    cat_color = cfg_cat['color']
    cat_mask  = train_colors == cat_color
    cat_train_dists[cat] = train_dists[cat_mask] if cat_mask.sum() else train_dists

# Per-category z-score stats (mean + std of training distances per category)
# Used to normalize test distances so all categories are on the same scale
# before computing the overall pooled evaluation.
cat_train_stats = {}
for cat, cfg_cat in categories.items():
    d = cat_train_dists[cat]
    cat_train_stats[cat] = {'mean': d.mean(), 'std': max(d.std(), 1e-8)}

# Build normalized test scores: z = (dist - cat_mean) / cat_std
test_dists_norm = np.empty_like(test_dists)
for cat in categories:
    cat_mask = all_category == cat
    if cat_mask.sum() > 0:
        m = cat_train_stats[cat]['mean']
        s = cat_train_stats[cat]['std']
        test_dists_norm[cat_mask] = (test_dists[cat_mask] - m) / s

# Build per-category normal lookup
cat_normal_dists = {}
for cat, cfg_cat in categories.items():
    mask = (all_category == cat) & (~all_is_anomaly)
    if mask.sum():
        cat_normal_dists[cat] = test_dists[mask]

# Collect one entry per anomaly type (or augmented group): (cat, label, dists)
anom_entries = []
if args.aug_viz:
    for cat in categories:
        mask = (all_category == cat) & (all_split == 'augmented')
        if mask.sum():
            anom_entries.append((cat, 'augmented', test_dists[mask]))
else:
    for cat, cfg_cat in categories.items():
        for anom_name in cfg_cat['anomalies']:
            mask = (all_category == cat) & (all_split == anom_name)
            if mask.sum():
                anom_entries.append((cat, anom_name, test_dists[mask]))

# Grid layout — 4 columns
N_COLS = 4
N_ROWS = int(np.ceil(len(anom_entries) / N_COLS))

_all_dists = np.concatenate([train_dists, test_dists])
_x_max     = np.percentile(_all_dists, 99) * 1.1
_bins      = np.linspace(0, _x_max, 40)

fig_dist, axes = plt.subplots(N_ROWS, N_COLS,
                               figsize=(5 * N_COLS, 4 * N_ROWS),
                               sharey=True)
fig_dist.suptitle("Score Distributions per Anomaly Type\n(Training · Normal · Anomaly)",
                  fontsize=14, fontweight='bold')
axes_flat = axes.flatten()

for i, (cat, anom_name, anom_dists) in enumerate(anom_entries):
    ax = axes_flat[i]

    this_train = cat_train_dists.get(cat, train_dists)
    norm_d  = _norm_hist(this_train, _bins)
    cat_nd  = _norm_hist(cat_normal_dists.get(cat, np.array([0.0])), _bins)
    anom_nd = _norm_hist(anom_dists, _bins)

    # Training — gray transparent
    ax.bar(_bins[:-1], norm_d[0],  width=np.diff(_bins), align='edge',
           color='gray', alpha=0.2, edgecolor='none', zorder=1)
    ax.step(np.append(_bins[:-1], _bins[-1]), np.append(norm_d[0], 0),
            color='gray', lw=1.2, where='post',
            label=f'Training (n={len(this_train)})', zorder=2)

    # Normal — green
    ax.bar(_bins[:-1], cat_nd[0], width=np.diff(_bins), align='edge',
           color='mediumseagreen', alpha=0.45, edgecolor='none', zorder=3)
    ax.step(np.append(_bins[:-1], _bins[-1]), np.append(cat_nd[0], 0),
            color='mediumseagreen', lw=1.5, where='post',
            label=f'{cat} normal (n={len(cat_normal_dists.get(cat, []))})', zorder=4)

    # Anomaly — red
    ax.bar(_bins[:-1], anom_nd[0], width=np.diff(_bins), align='edge',
           color='tomato', alpha=0.55, edgecolor='none', zorder=5)
    ax.step(np.append(_bins[:-1], _bins[-1]), np.append(anom_nd[0], 0),
            color='tomato', lw=1.5, where='post',
            label=f'{anom_name} (n={len(anom_dists)})', zorder=6)

    ax.axvline(r_threshold, color='royalblue', lw=1.5, ls='--', zorder=7,
               label=f'Threshold: {r_threshold:.3f}')
    ax.set_title(f'{cat} — {anom_name}', fontsize=10, fontweight='bold')
    ax.set_xlabel("Distance to center", fontsize=8)
    ax.set_ylabel("Density", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)

# Hide unused subplots
for j in range(len(anom_entries), len(axes_flat)):
    axes_flat[j].set_visible(False)

plt.tight_layout()
out_dist = f"ClsSVDD_DistViz_MVTec_{_cache_suffix}.png"
plt.savefig(out_dist, dpi=300, bbox_inches='tight')
print(f"Saved: {out_dist}")
plt.show()

# ==============================================================================
# EVALUATION
# ==============================================================================
# Ground truth: 0 = normal, 1 = anomaly
# Score: z-scored SVDD distance per category (normalizes cross-category scale
#        differences so the pooled overall metric is meaningful)
# Threshold: Youden's J optimal on the normalized scores
# ==============================================================================
y_true  = all_is_anomaly.astype(int)   # [N_test]
y_score = test_dists_norm              # [N_test] — z-scored per category

fpr, tpr, thresh_roc = roc_curve(y_true, y_score)
opt_thresh = thresh_roc[np.argmax(tpr - fpr)]   # Youden's J
y_pred = (y_score >= opt_thresh).astype(int)

auroc = roc_auc_score(y_true, y_score)
auprc = average_precision_score(y_true, y_score)
prec, rec, _ = precision_recall_curve(y_true, y_score)
_f1_pooled = 2 * prec * rec / (prec + rec + 1e-8)
f1_max_pooled = float(_f1_pooled.max())

# Per-category AUROCs, AUPRCs, and F1_max (computed on raw distances — same scale within category)
per_cat_auroc, per_cat_auprc, per_cat_f1max = {}, {}, {}
for cat in categories:
    cat_mask = all_category == cat
    if cat_mask.sum() == 0 or y_true[cat_mask].sum() == 0:
        continue
    per_cat_auroc[cat] = roc_auc_score(y_true[cat_mask], test_dists[cat_mask])
    per_cat_auprc[cat] = average_precision_score(y_true[cat_mask], test_dists[cat_mask])
    _p, _r, _ = precision_recall_curve(y_true[cat_mask], test_dists[cat_mask])
    _f1s = 2 * _p * _r / (_p + _r + 1e-8)
    per_cat_f1max[cat] = float(_f1s.max())

mean_auroc  = float(np.mean(list(per_cat_auroc.values()))) if per_cat_auroc  else float('nan')
mean_auprc  = float(np.mean(list(per_cat_auprc.values()))) if per_cat_auprc  else float('nan')
mean_f1max  = float(np.mean(list(per_cat_f1max.values()))) if per_cat_f1max  else float('nan')

print("\n" + "="*60)
print("EVALUATION — Overall")
print(f"  Mean AU-ROC  (avg of per-cat)    : {mean_auroc:.4f}  ← primary metric")
print(f"  Mean AP      (avg of per-cat)    : {mean_auprc:.4f}")
print(f"  Mean F1_max  (avg of per-cat)    : {mean_f1max:.4f}")
print(f"  Pooled AU-ROC (z-scored)         : {auroc:.4f}")
print(f"  Pooled AP     (z-scored)         : {auprc:.4f}")
print(f"  Pooled F1_max (z-scored)         : {f1_max_pooled:.4f}")
print(f"  Youden threshold (norm. space)   : {opt_thresh:.4f}")
print("\nPer-category normalization stats (mean, std of training dists):")
for cat, s in cat_train_stats.items():
    print(f"  {cat:<8}  mean={s['mean']:.4f}  std={s['std']:.4f}")
print("\nClassification Report (at Youden threshold on pooled z-scores):")
print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly'], digits=4))
print("Confusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

# Per-category breakdown
print("\nPer-category AU-ROC / AP / F1_max:")
for cat in categories:
    if cat not in per_cat_auroc:
        continue
    print(f"  {cat:<8}  AU-ROC={per_cat_auroc[cat]:.4f}  AP={per_cat_auprc[cat]:.4f}  F1_max={per_cat_f1max[cat]:.4f}")

# Per-anomaly-type breakdown
if args.aug_viz:
    print("\nPer-category AUROC (augmented vs normal):")
    for cat in categories:
        cat_mask = all_category == cat
        if cat_mask.sum() == 0 or y_true[cat_mask].sum() == 0:
            continue
        a = roc_auc_score(y_true[cat_mask], y_score[cat_mask])
        print(f"  {cat:<8}  AUROC={a:.4f}")
else:
    print("\nPer-anomaly-type AUROC:")
    for cat, cfg_cat in categories.items():
        for anom_name in cfg_cat['anomalies']:
            mask = (all_category == cat) & ((all_split == anom_name) | (~all_is_anomaly))
            if mask.sum() == 0 or y_true[mask].sum() == 0:
                continue
            a = roc_auc_score(y_true[mask], y_score[mask])
            print(f"  {cat}/{anom_name:<20}  AUROC={a:.4f}")

# ROC + PR curves
fig_roc, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
fig_roc.suptitle("ROC & Precision-Recall Curves", fontsize=13, fontweight='bold')

ax_roc.plot(fpr, tpr, color='steelblue', lw=2,
            label=f'Pooled AUROC (z-scored) = {auroc:.4f}')
ax_roc.axhline(mean_auroc, color='darkorange', lw=1.5, ls='--',
               label=f'Mean per-cat AUROC = {mean_auroc:.4f}')
ax_roc.plot([0, 1], [0, 1], 'k--', lw=1)
ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curve"); ax_roc.legend(fontsize=9); ax_roc.grid(True, alpha=0.3)

ax_pr.plot(rec, prec, color='tomato', lw=2,
           label=f'Pooled AUPRC (z-scored) = {auprc:.4f}')
ax_pr.axhline(mean_auprc, color='darkorange', lw=1.5, ls='--',
              label=f'Mean per-cat AUPRC = {mean_auprc:.4f}')
ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
ax_pr.set_title("Precision-Recall Curve"); ax_pr.legend(fontsize=9); ax_pr.grid(True, alpha=0.3)

plt.tight_layout()
out_roc = f"ClsSVDD_ROC_MVTec_{_cache_suffix}.png"
plt.savefig(out_roc, dpi=300, bbox_inches='tight')
print(f"\nSaved: {out_roc}")
plt.show()

# ==============================================================================
# PER-CATEGORY ANOMALY EVALUATION — Distance histogram + ROC curve + metrics
# Aggregates all anomaly subtypes per category into a single normal vs anomaly
# view, matching the layout added to Dinov2_ClsSVDD_DimReduction.py.
# ==============================================================================
print("\nPer-category anomaly evaluation...")

eval_cats   = list(categories.keys())
n_eval_cats = len(eval_cats)

fig_cae, axes_cae = plt.subplots(n_eval_cats, 2,
                                  figsize=(12, 4 * n_eval_cats),
                                  squeeze=False)
fig_cae.suptitle(
    "Per-Category Anomaly Evaluation — Distance Histogram & ROC Curve",
    fontsize=13, fontweight='bold')

cat_eval_metrics = {}
for i, cat in enumerate(eval_cats):
    cat_mask  = all_category == cat
    norm_mask = cat_mask & (~all_is_anomaly)
    anom_mask = cat_mask & all_is_anomaly

    if norm_mask.sum() == 0 or anom_mask.sum() == 0:
        print(f"  [{cat}] Skipped: missing normal or anomaly split.")
        axes_cae[i, 0].set_visible(False)
        axes_cae[i, 1].set_visible(False)
        continue

    norm_dists_cat = test_dists[norm_mask]
    anom_dists_cat = test_dists[anom_mask]

    scores_cat = np.concatenate([norm_dists_cat, anom_dists_cat])
    labels_cat = np.concatenate([
        np.zeros(len(norm_dists_cat)),
        np.ones(len(anom_dists_cat))
    ])

    roc_auc_cat = roc_auc_score(labels_cat, scores_cat)
    pr_auc_cat  = average_precision_score(labels_cat, scores_cat)
    fpr_cat, tpr_cat, thresh_cat = roc_curve(labels_cat, scores_cat)
    # F1_max: maximum F1 over all thresholds (threshold-free, ref [58])
    prec_pr_cat, rec_pr_cat, _ = precision_recall_curve(labels_cat, scores_cat)
    _f1_arr_cat = 2 * prec_pr_cat * rec_pr_cat / (prec_pr_cat + rec_pr_cat + 1e-8)
    f1_max_cat  = float(_f1_arr_cat.max())
    # Youden's J for histogram threshold line
    opt_thresh_cat = thresh_cat[np.argmax(tpr_cat - fpr_cat)]

    cat_eval_metrics[cat] = {
        'AU-ROC':        roc_auc_cat,
        'AP':            pr_auc_cat,
        'F1_max':        f1_max_cat,
        'Opt-Threshold': opt_thresh_cat,
        'N-normal':      int(norm_mask.sum()),
        'N-anomaly':     int(anom_mask.sum()),
    }

    # ---- Distance histogram ----
    ax_h = axes_cae[i, 0]
    all_d_cat = np.concatenate([norm_dists_cat, anom_dists_cat])
    bins_cat  = np.linspace(all_d_cat.min(), all_d_cat.max(), 40)
    ax_h.hist(norm_dists_cat, bins=bins_cat, alpha=0.6, color='steelblue',
              density=True, label=f'Normal (n={len(norm_dists_cat)})')
    ax_h.hist(anom_dists_cat, bins=bins_cat, alpha=0.6, color='tomato',
              density=True, label=f'Anomaly (n={len(anom_dists_cat)})')
    ax_h.axvline(norm_dists_cat.mean(), color='steelblue', ls='--', lw=1.5,
                 label=f'Normal mean={norm_dists_cat.mean():.3f}')
    ax_h.axvline(anom_dists_cat.mean(), color='tomato', ls='--', lw=1.5,
                 label=f'Anomaly mean={anom_dists_cat.mean():.3f}')
    ax_h.axvline(opt_thresh_cat, color='black', ls='-', lw=1.5,
                 label=f'Threshold={opt_thresh_cat:.3f}')
    ax_h.set_title(f"{cat} — Distance Histogram  (F1_max={f1_max_cat:.3f})",
                   fontsize=11, fontweight='bold')
    ax_h.set_xlabel("Distance to nearest SVDD center")
    ax_h.set_ylabel("Density")
    ax_h.legend(fontsize=8)
    ax_h.grid(True, alpha=0.3)

    # ---- ROC curve ----
    ax_r = axes_cae[i, 1]
    ax_r.plot(fpr_cat, tpr_cat, color='royalblue', lw=2,
              label=f'ROC-AUC = {roc_auc_cat:.4f}')
    ax_r.plot([0, 1], [0, 1], 'k--', lw=1)
    ax_r.set_title(f"{cat} — ROC Curve  (AP={pr_auc_cat:.4f}  F1_max={f1_max_cat:.4f})",
                   fontsize=11, fontweight='bold')
    ax_r.set_xlabel("False Positive Rate")
    ax_r.set_ylabel("True Positive Rate")
    ax_r.legend(fontsize=9)
    ax_r.grid(True, alpha=0.3)
    ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1.05)

plt.tight_layout()
out_cae = f"ClsSVDD_CategoryEval_MVTec_{_cache_suffix}.png"
plt.savefig(out_cae, dpi=300, bbox_inches='tight')
print(f"Saved: {out_cae}")
plt.show()

# ---- Metrics table ----
if cat_eval_metrics:
    print("\n" + "=" * 76)
    print(f"{'Category':<12} {'AU-ROC':>9} {'AP':>9} "
          f"{'F1_max':>9} {'Threshold':>12} {'N-norm':>8} {'N-anom':>8}")
    print("-" * 76)
    for cat, m in cat_eval_metrics.items():
        print(f"{cat:<12} {m['AU-ROC']:>9.4f} {m['AP']:>9.4f} "
              f"{m['F1_max']:>9.4f} {m['Opt-Threshold']:>12.4f} "
              f"{m['N-normal']:>8} {m['N-anomaly']:>8}")
    print("=" * 76)

# ==============================================================================
# K-MEANS EVALUATION  (--K flag)
# Mirrors Dinov2_DimReduction.py --eval_anomaly approach.
# Fits K-Means on SVDD training latents, uses distance to nearest center as
# the anomaly score.  Lets you evaluate with K >> SVDD K (e.g. --K 100).
# ==============================================================================
if args.K is not None:
    print(f"\n{'='*60}")
    print(f"K-MEANS EVALUATION (K={args.K})")
    print(f"{'='*60}")

    print(f"Fitting K-Means (K={args.K}) on {len(train_latents)} training latents...")
    kmeans_km = KMeans(n_clusters=args.K, random_state=42, n_init=10)
    kmeans_km.fit(train_latents)
    km_centers      = kmeans_km.cluster_centers_   # [K, latent_dim]
    km_train_labels = kmeans_km.labels_             # [N_train] cluster assignment per image
    sil_n        = min(5000, len(train_latents))
    sil_idx      = np.random.default_rng(42).choice(len(train_latents), size=sil_n, replace=False)
    sil_vals     = silhouette_samples(train_latents[sil_idx], km_train_labels[sil_idx])
    sil_km       = sil_vals.mean()
    print(f"K-Means fit complete.  Silhouette score (K={args.K}, training): {sil_km:.4f}")

    # ── Silhouette figure ────────────────────────────────────────────────────
    _sil_labels  = km_train_labels[sil_idx]
    _cluster_sizes_sil = np.bincount(_sil_labels, minlength=args.K)
    _non_empty   = np.where(_cluster_sizes_sil > 0)[0]
    _cmap_sil    = plt.cm.tab20 if args.K <= 20 else plt.cm.hsv
    _k_colors    = _cmap_sil(np.linspace(0, 1, args.K))

    fig_sil_km, ax_sil_km = plt.subplots(figsize=(12, max(6, len(_non_empty) * 0.22)))
    fig_sil_km.suptitle(
        f"K-Means Silhouette  (K={args.K}, training, global={sil_km:.3f})",
        fontsize=13, fontweight='bold')
    ax_sil_km.axvline(sil_km, color='red', linestyle='--', lw=1.5,
                      label=f"Global mean = {sil_km:.3f}")
    ax_sil_km.axvline(0, color='black', linestyle='-', lw=0.8)

    y_lower = 0
    for k in _non_empty:
        vals    = np.sort(sil_vals[_sil_labels == k])
        y_upper = y_lower + len(vals)
        ax_sil_km.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                                 alpha=0.75, color=_k_colors[k])
        y_lower = y_upper + 2   # small gap between clusters

    ax_sil_km.set_xlabel("Silhouette coefficient", fontsize=11)
    ax_sil_km.set_ylabel(f"Clusters (K={args.K})", fontsize=11)
    ax_sil_km.set_yticks([])
    ax_sil_km.legend(fontsize=10)
    ax_sil_km.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    out_sil_km = f"ClsSVDD_KMeans{args.K}_Silhouette_{_cache_suffix}.png"
    plt.savefig(out_sil_km, dpi=200, bbox_inches='tight')
    print(f"Saved: {out_sil_km}")
    plt.show()

    def _kmeans_dist(latents, centers):
        """Min Euclidean distance from each latent to any K-Means center."""
        diffs = latents[:, None, :] - centers[None, :, :]   # [N, K, D]
        dists = np.linalg.norm(diffs, axis=-1)               # [N, K]
        return dists.min(axis=1)                             # [N]

    train_dists_km = _kmeans_dist(train_latents, km_centers)
    test_dists_km  = _kmeans_dist(test_latents,  km_centers)

    # ── Per-category z-score normalization ──────────────────────────────────
    cat_train_stats_km = {}
    cat_train_dists_km = {}
    for cat, cfg_cat in categories.items():
        cat_color = cfg_cat['color']
        cat_mask  = train_colors == cat_color
        d = train_dists_km[cat_mask] if cat_mask.sum() else train_dists_km
        cat_train_dists_km[cat]  = d
        cat_train_stats_km[cat] = {'mean': d.mean(), 'std': max(d.std(), 1e-8)}

    test_dists_norm_km = np.empty_like(test_dists_km)
    for cat in categories:
        cat_mask = all_category == cat
        if cat_mask.sum():
            m = cat_train_stats_km[cat]['mean']
            s = cat_train_stats_km[cat]['std']
            test_dists_norm_km[cat_mask] = (test_dists_km[cat_mask] - m) / s

    # Build per-category normal distance lookup
    cat_normal_dists_km = {}
    for cat, cfg_cat in categories.items():
        mask = (all_category == cat) & (~all_is_anomaly)
        if mask.sum():
            cat_normal_dists_km[cat] = test_dists_km[mask]

    # Collect anomaly entries
    anom_entries_km = []
    if args.aug_viz:
        for cat in categories:
            mask = (all_category == cat) & (all_split == 'augmented')
            if mask.sum():
                anom_entries_km.append((cat, 'augmented', test_dists_km[mask]))
    else:
        for cat, cfg_cat in categories.items():
            for anom_name in cfg_cat['anomalies']:
                mask = (all_category == cat) & (all_split == anom_name)
                if mask.sum():
                    anom_entries_km.append((cat, anom_name, test_dists_km[mask]))

    # ── Score distribution grid ─────────────────────────────────────────────
    _all_d_km  = np.concatenate([train_dists_km, test_dists_km])
    _x_max_km  = np.percentile(_all_d_km, 99) * 1.1
    _bins_km   = np.linspace(0, _x_max_km, 40)

    def _nh_km(dists, bins):
        counts, _ = np.histogram(dists, bins=bins)
        return counts / counts.max() if counts.max() > 0 else counts.astype(float)

    N_COLS_KM = 4
    N_ROWS_KM = max(1, int(np.ceil(len(anom_entries_km) / N_COLS_KM)))
    fig_km, axes_km = plt.subplots(N_ROWS_KM, N_COLS_KM,
                                    figsize=(5 * N_COLS_KM, 4 * N_ROWS_KM),
                                    sharey=True)
    fig_km.suptitle(
        f"K-Means Score Distributions per Anomaly Type  (K={args.K})\n"
        "(Training · Normal · Anomaly)",
        fontsize=14, fontweight='bold')
    axes_km_flat = np.array(axes_km).flatten()

    for i, (cat, anom_name, anom_dists_km) in enumerate(anom_entries_km):
        ax = axes_km_flat[i]
        tr_d  = cat_train_dists_km.get(cat, train_dists_km)
        nor_d = cat_normal_dists_km.get(cat, np.array([0.0]))

        ax.bar(_bins_km[:-1], _nh_km(tr_d,  _bins_km), width=np.diff(_bins_km),
               align='edge', color='gray', alpha=0.2, edgecolor='none', zorder=1)
        ax.step(np.append(_bins_km[:-1], _bins_km[-1]), np.append(_nh_km(tr_d, _bins_km), 0),
                color='gray', lw=1.2, where='post', label=f'Training (n={len(tr_d)})', zorder=2)

        ax.bar(_bins_km[:-1], _nh_km(nor_d, _bins_km), width=np.diff(_bins_km),
               align='edge', color='mediumseagreen', alpha=0.45, edgecolor='none', zorder=3)
        ax.step(np.append(_bins_km[:-1], _bins_km[-1]), np.append(_nh_km(nor_d, _bins_km), 0),
                color='mediumseagreen', lw=1.5, where='post',
                label=f'{cat} normal (n={len(nor_d)})', zorder=4)

        ax.bar(_bins_km[:-1], _nh_km(anom_dists_km, _bins_km), width=np.diff(_bins_km),
               align='edge', color='tomato', alpha=0.55, edgecolor='none', zorder=5)
        ax.step(np.append(_bins_km[:-1], _bins_km[-1]),
                np.append(_nh_km(anom_dists_km, _bins_km), 0),
                color='tomato', lw=1.5, where='post',
                label=f'{anom_name} (n={len(anom_dists_km)})', zorder=6)

        ax.set_title(f'{cat} — {anom_name}', fontsize=10, fontweight='bold')
        ax.set_xlabel(f"Distance to nearest K-Means center (K={args.K})", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)

    for j in range(len(anom_entries_km), len(axes_km_flat)):
        axes_km_flat[j].set_visible(False)

    plt.tight_layout()
    out_dist_km = f"ClsSVDD_KMeans{args.K}_DistGrid_{_cache_suffix}.png"
    plt.savefig(out_dist_km, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_dist_km}")
    plt.show()

    # ── Pooled ROC + PR ─────────────────────────────────────────────────────
    y_true_km  = all_is_anomaly.astype(int)
    y_score_km = test_dists_norm_km

    fpr_km, tpr_km, thresh_km = roc_curve(y_true_km, y_score_km)
    opt_thresh_km = thresh_km[np.argmax(tpr_km - fpr_km)]
    auroc_km = roc_auc_score(y_true_km, y_score_km)
    auprc_km = average_precision_score(y_true_km, y_score_km)
    prec_km, rec_km, _ = precision_recall_curve(y_true_km, y_score_km)
    f1_max_pooled_km = float((2 * prec_km * rec_km / (prec_km + rec_km + 1e-8)).max())

    # Per-category AUROC / AP / F1_max (on raw km distances — same scale within category)
    per_cat_auroc_km, per_cat_auprc_km, per_cat_f1max_km = {}, {}, {}
    for cat in categories:
        cat_mask = all_category == cat
        if cat_mask.sum() == 0 or y_true_km[cat_mask].sum() == 0:
            continue
        per_cat_auroc_km[cat]  = roc_auc_score(y_true_km[cat_mask], test_dists_km[cat_mask])
        per_cat_auprc_km[cat]  = average_precision_score(y_true_km[cat_mask], test_dists_km[cat_mask])
        _p, _r, _ = precision_recall_curve(y_true_km[cat_mask], test_dists_km[cat_mask])
        per_cat_f1max_km[cat] = float((2 * _p * _r / (_p + _r + 1e-8)).max())

    mean_auroc_km = float(np.mean(list(per_cat_auroc_km.values()))) if per_cat_auroc_km else float('nan')
    mean_auprc_km = float(np.mean(list(per_cat_auprc_km.values()))) if per_cat_auprc_km else float('nan')
    mean_f1max_km = float(np.mean(list(per_cat_f1max_km.values()))) if per_cat_f1max_km else float('nan')

    fig_roc_km, (ax_roc_km, ax_pr_km) = plt.subplots(1, 2, figsize=(12, 5))
    fig_roc_km.suptitle(f"K-Means (K={args.K}) — ROC & Precision-Recall Curves",
                        fontsize=13, fontweight='bold')

    ax_roc_km.plot(fpr_km, tpr_km, color='steelblue', lw=2,
                   label=f'Pooled AUROC (z-scored) = {auroc_km:.4f}')
    ax_roc_km.axhline(mean_auroc_km, color='darkorange', lw=1.5, ls='--',
                      label=f'Mean per-cat AUROC = {mean_auroc_km:.4f}')
    ax_roc_km.plot([0, 1], [0, 1], 'k--', lw=1)
    ax_roc_km.set_xlabel("False Positive Rate"); ax_roc_km.set_ylabel("True Positive Rate")
    ax_roc_km.set_title("ROC Curve"); ax_roc_km.legend(fontsize=9); ax_roc_km.grid(True, alpha=0.3)

    ax_pr_km.plot(rec_km, prec_km, color='tomato', lw=2,
                  label=f'Pooled AUPRC (z-scored) = {auprc_km:.4f}')
    ax_pr_km.axhline(mean_auprc_km, color='darkorange', lw=1.5, ls='--',
                     label=f'Mean per-cat AUPRC = {mean_auprc_km:.4f}')
    ax_pr_km.set_xlabel("Recall"); ax_pr_km.set_ylabel("Precision")
    ax_pr_km.set_title("Precision-Recall Curve"); ax_pr_km.legend(fontsize=9); ax_pr_km.grid(True, alpha=0.3)

    plt.tight_layout()
    out_roc_km = f"ClsSVDD_KMeans{args.K}_ROC_{_cache_suffix}.png"
    plt.savefig(out_roc_km, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_roc_km}")
    plt.show()

    # ── Per-category distance histogram + ROC ───────────────────────────────
    eval_cats_km = list(categories.keys())
    fig_cae_km, axes_cae_km = plt.subplots(len(eval_cats_km), 2,
                                            figsize=(12, 4 * len(eval_cats_km)),
                                            squeeze=False)
    fig_cae_km.suptitle(
        f"K-Means (K={args.K}) — Per-Category Distance Histogram & ROC Curve",
        fontsize=13, fontweight='bold')

    cat_eval_metrics_km = {}
    for i, cat in enumerate(eval_cats_km):
        cat_mask  = all_category == cat
        norm_mask = cat_mask & (~all_is_anomaly)
        anom_mask = cat_mask & all_is_anomaly

        if norm_mask.sum() == 0 or anom_mask.sum() == 0:
            axes_cae_km[i, 0].set_visible(False)
            axes_cae_km[i, 1].set_visible(False)
            continue

        norm_d_cat = test_dists_km[norm_mask]
        anom_d_cat = test_dists_km[anom_mask]
        scores_cat = np.concatenate([norm_d_cat, anom_d_cat])
        labels_cat = np.concatenate([np.zeros(len(norm_d_cat)), np.ones(len(anom_d_cat))])

        roc_auc_cat_km  = roc_auc_score(labels_cat, scores_cat)
        pr_auc_cat_km   = average_precision_score(labels_cat, scores_cat)
        fpr_c, tpr_c, thr_c = roc_curve(labels_cat, scores_cat)
        _p_c, _r_c, _  = precision_recall_curve(labels_cat, scores_cat)
        f1_max_c        = float((2 * _p_c * _r_c / (_p_c + _r_c + 1e-8)).max())
        opt_thr_c       = thr_c[np.argmax(tpr_c - fpr_c)]

        cat_eval_metrics_km[cat] = {
            'AU-ROC':        roc_auc_cat_km,
            'AP':            pr_auc_cat_km,
            'F1_max':        f1_max_c,
            'Opt-Threshold': opt_thr_c,
            'N-normal':      int(norm_mask.sum()),
            'N-anomaly':     int(anom_mask.sum()),
        }

        # Distance histogram
        ax_h = axes_cae_km[i, 0]
        bins_c = np.linspace(min(norm_d_cat.min(), anom_d_cat.min()),
                             max(norm_d_cat.max(), anom_d_cat.max()), 40)
        ax_h.hist(norm_d_cat, bins=bins_c, alpha=0.6, color='steelblue', density=True,
                  label=f'Normal (n={len(norm_d_cat)})')
        ax_h.hist(anom_d_cat, bins=bins_c, alpha=0.6, color='tomato', density=True,
                  label=f'Anomaly (n={len(anom_d_cat)})')
        ax_h.axvline(norm_d_cat.mean(), color='steelblue', ls='--', lw=1.5,
                     label=f'Normal mean={norm_d_cat.mean():.3f}')
        ax_h.axvline(anom_d_cat.mean(), color='tomato', ls='--', lw=1.5,
                     label=f'Anomaly mean={anom_d_cat.mean():.3f}')
        ax_h.axvline(opt_thr_c, color='black', ls='-', lw=1.5,
                     label=f'Threshold={opt_thr_c:.3f}')
        ax_h.set_title(f"{cat} — Distance Histogram  (F1_max={f1_max_c:.3f})",
                       fontsize=11, fontweight='bold')
        ax_h.set_xlabel(f"Distance to nearest K-Means center (K={args.K})")
        ax_h.set_ylabel("Density")
        ax_h.legend(fontsize=8); ax_h.grid(True, alpha=0.3)

        # ROC curve
        ax_r = axes_cae_km[i, 1]
        ax_r.plot(fpr_c, tpr_c, color='royalblue', lw=2,
                  label=f'ROC-AUC = {roc_auc_cat_km:.4f}')
        ax_r.plot([0, 1], [0, 1], 'k--', lw=1)
        ax_r.set_title(f"{cat} — ROC Curve  (AP={pr_auc_cat_km:.4f}  F1_max={f1_max_c:.4f})",
                       fontsize=11, fontweight='bold')
        ax_r.set_xlabel("False Positive Rate"); ax_r.set_ylabel("True Positive Rate")
        ax_r.legend(fontsize=9); ax_r.grid(True, alpha=0.3)
        ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1.05)

    plt.tight_layout()
    out_cae_km = f"ClsSVDD_KMeans{args.K}_CategoryEval_{_cache_suffix}.png"
    plt.savefig(out_cae_km, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_cae_km}")
    plt.show()

    # ── Print summary ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"K-MEANS EVALUATION SUMMARY (K={args.K})")
    print(f"  Silhouette score (training)      : {sil_km:.4f}")
    print(f"  Mean AU-ROC  (avg of per-cat)    : {mean_auroc_km:.4f}  ← primary metric")
    print(f"  Mean AP      (avg of per-cat)    : {mean_auprc_km:.4f}")
    print(f"  Mean F1_max  (avg of per-cat)    : {mean_f1max_km:.4f}")
    print(f"  Pooled AU-ROC (z-scored)         : {auroc_km:.4f}")
    print(f"  Pooled AP     (z-scored)         : {auprc_km:.4f}")
    print(f"  Pooled F1_max (z-scored)         : {f1_max_pooled_km:.4f}")
    print(f"\nPer-category normalization stats (mean, std of training dists):")
    for cat, s in cat_train_stats_km.items():
        print(f"  {cat:<8}  mean={s['mean']:.4f}  std={s['std']:.4f}")
    print(f"\nPer-anomaly-type AUROC:")
    for cat, cfg_cat in categories.items():
        if args.aug_viz:
            mask = (all_category == cat) & (all_split == 'augmented')
            if mask.sum() and y_true_km[mask].sum():
                a = roc_auc_score(y_true_km[mask], test_dists_km[mask])
                print(f"  {cat}/augmented            AUROC={a:.4f}")
        else:
            for anom_name in cfg_cat['anomalies']:
                norm_mask_a = (all_category == cat) & (~all_is_anomaly)
                anom_mask_a = (all_category == cat) & (all_split == anom_name)
                if norm_mask_a.sum() == 0 or anom_mask_a.sum() == 0:
                    continue
                combined_mask = norm_mask_a | anom_mask_a
                a = roc_auc_score(y_true_km[combined_mask], test_dists_km[combined_mask])
                print(f"  {cat}/{anom_name:<20}  AUROC={a:.4f}")

    if cat_eval_metrics_km:
        print(f"\n{'='*76}")
        print(f"{'Category':<12} {'AU-ROC':>9} {'AP':>9} "
              f"{'F1_max':>9} {'Threshold':>12} {'N-norm':>8} {'N-anom':>8}")
        print("-" * 76)
        for cat, m in cat_eval_metrics_km.items():
            print(f"{cat:<12} {m['AU-ROC']:>9.4f} {m['AP']:>9.4f} "
                  f"{m['F1_max']:>9.4f} {m['Opt-Threshold']:>12.4f} "
                  f"{m['N-normal']:>8} {m['N-anomaly']:>8}")
        print("=" * 76)

# ==============================================================================
# SUMMARY
# ==============================================================================
print("\n" + "="*60)
print(f"Model:           {args.model_path}")
print(f"Training images: {len(train_latents)}")
print(f"Test images:     {len(test_latents)}")
for cat in categories:
    n_norm = (all_category == cat) & (~all_is_anomaly)
    n_anom = (all_category == cat) & all_is_anomaly
    print(f"  {cat:<8}  normal={n_norm.sum()}  anomaly={n_anom.sum()}")
print(f"Latent dim:      {LATENT_DIM}")
print(f"PCA variance:    {sum(pca.explained_variance_ratio_):.2%}")
print("="*60)
