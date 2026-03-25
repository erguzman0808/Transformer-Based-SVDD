# -*- coding: utf-8 -*-
"""
Dinov2_ClsSVDD_ClusterAnalysis.py
──────────────────────────────────
Cluster analysis of the *trained* ClsSVDD latent space (z_cls).

Uses the K centers learned during Phase-1 K-Means (stored in the .pth checkpoint)
to assign every training image to a cluster, then produces the same suite of
diagnostic plots as Dinov2_ClusterAnalysis.py (which analyses the raw DINOv2 space).

Key differences vs. Dinov2_ClusterAnalysis.py
──────────────────────────────────────────────
• Features are z_cls = CLSProjector(CLS token), not the raw DINOv2 CLS token.
• Cluster assignments come from the trained SVDD centers (distance-to-nearest),
  not from a freshly-run KMeans.
• A 5th figure shows per-cluster distance histograms with R0 / R_final overlaid,
  giving an SVDD-specific view of "how tight is each cluster?"

Modes
──────
  single  — one folder; images colored by sub-directory (or filename prefix).
  multi   — MVTec categories; images colored by category (same as base script).

Usage
──────
# Single-folder mode (training data)
python3 Dinov2_ClsSVDD_ClusterAnalysis.py \\
    --model_path clssvdd_patchrecon_vitb14_K100_nu0.05_eta0.1_lambda1.pth \\
    --mode single \\
    --data_dir /path/to/training/images

# MVTec multi-category mode
python3 Dinov2_ClsSVDD_ClusterAnalysis.py \\
    --model_path clssvdd_patchrecon_vitb14_K100_nu0.05_eta0.1_lambda1.pth \\
    --mode multi

# Subset of MVTec categories + PCA instead of UMAP
python3 Dinov2_ClsSVDD_ClusterAnalysis.py \\
    --model_path clssvdd_patchrecon_vitb14_K100_nu0.05_eta0.1_lambda1.pth \\
    --mode multi --category bottle pill wood \\
    --dim_reduce pca
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import umap.umap_ as umap
import matplotlib.pyplot as plt
import timm

# ==============================================================================
# ARGS
# ==============================================================================
parser = argparse.ArgumentParser(
    description='Cluster analysis of a trained ClsSVDD latent space.')
parser.add_argument('--model_path', type=str, required=True,
                    help='Path to the trained .pth checkpoint.')
parser.add_argument('--mode',       type=str, default='single',
                    choices=['single', 'multi'],
                    help='"single" = one folder; "multi" = MVTec categories (default: single).')
parser.add_argument('--data_dir',   type=str, default=None,
                    help='[single mode] Folder of training images.')
parser.add_argument('--category',   type=str, nargs='+', default=None,
                    help='[multi mode] Subset of MVTec categories (default: all).')
parser.add_argument('--dim_reduce', type=str, default='umap',
                    choices=['pca', 'umap'],
                    help='2-D embedding method (default: umap).')
parser.add_argument('--no_cache',   action='store_true',
                    help='Force re-extraction of latents (ignore existing cache).')
parser.add_argument('--cache',      type=str, default=None,
                    help='Cache file for z_cls latents. Auto-named if omitted.')
parser.add_argument('--save_dir',   type=str, default='clssvdd_cluster_analysis',
                    help='Output directory for figures (default: clssvdd_cluster_analysis/).')
parser.add_argument('--mvtec_base', type=str, default=None,
                    help='Override auto-detected MVTec base path.')
parser.add_argument('--samples_per_cluster', type=int, default=6,
                    help='Images to show per cluster in the sample grid (default: 6).')
parser.add_argument('--no_samples', action='store_true',
                    help='Skip Figure 7 (cluster image sample grids) — faster.')
parser.add_argument('--deploy_cache', type=str, default=None,
                    help='Use an existing deploy cache (latent_arr key, test split). '
                         'Paths are reconstructed from the MVTec test directory '
                         'in the same order as Dinov2_ClsSVDD_DeployViz.py.')
parser.add_argument('--include_test', action='store_true',
                    help='[multi mode] Extract and overlay test/good (circles) and '
                         'test/anomaly (X) images in the scatter plot. '
                         'Embedded jointly with training data so they share one manifold.')
parser.add_argument('--no_center_embed', action='store_true',
                    help='Fit the UMAP/PCA on data only, then project SVDD centers '
                         'with transform() instead of including them in fit_transform. '
                         'Use this to match the manifold produced by DeployViz.py.')
args = parser.parse_args()

_model_stem = os.path.splitext(os.path.basename(args.model_path))[0]
os.makedirs(args.save_dir, exist_ok=True)

# ==============================================================================
# AUTO-DETECT PATHS
# ==============================================================================
_CLUSTER_BASE = '/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images'
_LOCAL_BASE   = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images'
_DATA_BASE    = _CLUSTER_BASE if os.path.isdir(_CLUSTER_BASE) else _LOCAL_BASE
_MVTEC        = args.mvtec_base or os.path.join(_DATA_BASE, 'mvtec_anomaly_detection')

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
# ARCHITECTURE  (must mirror Dinov2_ClsSVDD.py)
# ==============================================================================
class CLSProjector(nn.Module):
    def __init__(self, in_dim, latent_dim, hidden_dim=None):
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
# LOAD CHECKPOINT
# ==============================================================================
print(f"\nLoading checkpoint: {args.model_path}")
ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
cfg  = ckpt['config']

K          = cfg['K']
DINO_DIM   = cfg.get('DINO_DIM', cfg.get('dino_dim',
             ckpt['cls_projector']['net.0.weight'].shape[1]))
LATENT_DIM = cfg.get('LATENT_DIM', cfg.get('latent_dim', DINO_DIM))
hidden_dim = ckpt['cls_projector']['net.0.weight'].shape[0]
timm_model = cfg.get('TIMM_MODEL', cfg.get('timm_model', {
    384: 'vit_small_patch14_dinov2.lvd142m',
    768: 'vit_base_patch14_dinov2.lvd142m',
    1024: 'vit_large_patch14_dinov2.lvd142m',
    1536: 'vit_giant_patch14_dinov2.lvd142m',
}.get(DINO_DIM, 'vit_base_patch14_dinov2.lvd142m')))

# Trained SVDD centers & radii
cls_centers_np = ckpt.get('cls_centers', ckpt.get('centers'))   # [K, latent_dim]
R0_cls         = ckpt.get('R0_cls',      None)
R_final_cls    = ckpt.get('R_final_cls', None)

if cls_centers_np is None:
    raise ValueError("Checkpoint has no 'cls_centers' key — was this saved by Dinov2_ClsSVDD.py?")

print(f"  K={K}  DINO_DIM={DINO_DIM}  LATENT_DIM={LATENT_DIM}")
print(f"  cls_centers: {cls_centers_np.shape}")
if R_final_cls is not None:
    print(f"  R0_cls range:     [{R0_cls.min():.4f}, {R0_cls.max():.4f}]")
    print(f"  R_final_cls range:[{R_final_cls.min():.4f}, {R_final_cls.max():.4f}]")

# Load projector
cls_projector = CLSProjector(DINO_DIM, LATENT_DIM, hidden_dim).to(device)
cls_projector.load_state_dict(ckpt['cls_projector'])
cls_projector.eval()
print("CLSProjector loaded.")

# Load DINOv2 backbone
IMG_SIZE = 518
print(f"Loading DINOv2 backbone: {timm_model}")
dino_model = timm.create_model(
    timm_model, pretrained=True,
    num_classes=0, global_pool='', img_size=IMG_SIZE
).to(device).eval()
for p in dino_model.parameters():
    p.requires_grad_(False)
print("DINOv2 backbone loaded and frozen.")

dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# ==============================================================================
# HELPERS
# ==============================================================================
def get_image_paths(folder, extensions=('.png', '.jpg', '.jpeg')):
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(extensions):
                paths.append(os.path.join(root, f))
    return sorted(paths)


def extract_zcls(paths):
    """Extract z_cls = CLSProjector(CLS token) for each image path."""
    vecs = []
    with torch.inference_mode():
        for i, p in enumerate(paths):
            if i % 50 == 0:
                print(f"  [{i+1}/{len(paths)}] {os.path.basename(p)}")
            img = Image.open(p).convert('RGB')
            t   = dino_transform(img).unsqueeze(0).to(device)
            # Get CLS token from DINOv2 — matches training (Dinov2_ClsSVDD.py)
            out     = dino_model.forward_features(t)
            cls_tok = out[:, 0, :]                          # [1, DINO_DIM]
            z_cls = cls_projector(cls_tok)                  # [1, LATENT_DIM]
            vecs.append(z_cls.cpu().numpy().flatten())
    return np.vstack(vecs)


def assign_clusters(feats, centers):
    """Assign each feature vector to its nearest center."""
    centers_t = torch.tensor(centers, dtype=torch.float32)
    feats_t   = torch.tensor(feats,   dtype=torch.float32)
    # Euclidean distances: [N, K]
    dists = torch.cdist(feats_t, centers_t)           # [N, K]
    assignments = dists.argmin(dim=1).numpy()         # [N]
    min_dists   = dists.min(dim=1).values.numpy()     # [N]
    return assignments, min_dists, dists.numpy()


def reduce_2d(X, method='umap', seed=42):
    """Fit reducer on X and return (embedding, reducer)."""
    if method == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1, n_jobs=1)
        return reducer.fit_transform(X), reducer
    reducer = PCA(n_components=2, random_state=seed)
    return reducer.fit_transform(X), reducer


def cluster_purity(cluster_ids, label_ids, n_labels, K):
    """purity[k] = fraction of dominant label; dominant[k] = that label index."""
    purity   = np.zeros(K)
    dominant = np.zeros(K, dtype=int)
    for k in range(K):
        mask = cluster_ids == k
        if mask.sum() == 0:
            continue
        counts      = np.bincount(label_ids[mask], minlength=n_labels)
        dominant[k] = counts.argmax()
        purity[k]   = counts.max() / mask.sum()
    return purity, dominant

# ==============================================================================
# DATA LOADING
# ==============================================================================
_PALETTE = [
    'royalblue', 'tomato', 'forestgreen', 'darkorange', 'mediumpurple',
    'deepskyblue', 'crimson', 'limegreen', 'gold', 'saddlebrown',
    'hotpink', 'teal', 'navy', 'olive', 'darkviolet',
]

if args.mode == 'single':
    # ── Single folder ──────────────────────────────────────────────────────────
    data_dir = args.data_dir or os.path.join(
        _DATA_BASE, 'Outdoor_Training/Multi_Cluster_Clean_CP/class1')
    print(f"\n[single mode] Data dir: {data_dir}")
    all_paths = get_image_paths(data_dir)

    # Label by immediate parent directory (sub-folder name) or 'root'
    def _label(p):
        parent = os.path.basename(os.path.dirname(p))
        return parent if parent != os.path.basename(data_dir) else 'root'

    raw_labels   = [_label(p) for p in all_paths]
    label_names  = sorted(set(raw_labels))
    label_ids    = np.array([label_names.index(l) for l in raw_labels])
    label_colors = {l: _PALETTE[i % len(_PALETTE)] for i, l in enumerate(label_names)}
    print(f"  {len(all_paths)} images, {len(label_names)} sub-folders: {label_names}")
    cache_file = args.cache or f'{_model_stem}_single_zcls_cache.npz'

else:
    # ── MVTec multi-category ───────────────────────────────────────────────────
    _ALL_CATS = sorted([
        d for d in os.listdir(_MVTEC)
        if os.path.isdir(os.path.join(_MVTEC, d, 'train', 'good'))
    ]) if os.path.isdir(_MVTEC) else []

    label_names = args.category if args.category else _ALL_CATS
    unknown     = [c for c in label_names if c not in _ALL_CATS]
    if unknown:
        raise ValueError(f"Unknown categories: {unknown}. Available: {_ALL_CATS}")

    print(f"\n[multi mode] Categories ({len(label_names)}): {label_names}")
    # Assign colors using the same global sorted mapping as DeployViz/DimReduction
    # so that label_colors matches colors_arr stored in *_multi_cache.npz
    _FIXED_COLORS  = {'bottle': 'royalblue', 'pill': 'tomato', 'wood': 'forestgreen'}
    _palette_extra = [c for c in _PALETTE if c not in _FIXED_COLORS.values()]
    _all_cat_colors, _extra_idx = {}, 0
    for _cat in sorted(_ALL_CATS):
        if _cat in _FIXED_COLORS:
            _all_cat_colors[_cat] = _FIXED_COLORS[_cat]
        else:
            _all_cat_colors[_cat] = _palette_extra[_extra_idx % len(_palette_extra)]
            _extra_idx += 1
    label_colors = {l: _all_cat_colors[l] for l in label_names}

    # ── Path building: deploy cache → test split (normal + anomalies)
    #                  otherwise    → train/good only
    # Mirrors the exact iteration order of Dinov2_ClsSVDD_DeployViz.py
    all_paths      = []
    label_ids_list = []
    all_split_list = []   # 'normal' or anomaly name — used in captions

    if args.deploy_cache:
        print("  [deploy_cache mode] Building paths from test split (normal + anomalies)")
        for cat in label_names:
            test_base = os.path.join(_MVTEC, cat, 'test')
            # normal
            normal_paths = get_image_paths(os.path.join(test_base, 'good'))
            all_paths.extend(normal_paths)
            label_ids_list.extend([label_names.index(cat)] * len(normal_paths))
            all_split_list.extend(['normal'] * len(normal_paths))
            print(f"  {cat}/normal    : {len(normal_paths)}")
            # anomaly subdirs in sorted order (matches DeployViz)
            if os.path.isdir(test_base):
                for anom in sorted(os.listdir(test_base)):
                    anom_dir = os.path.join(test_base, anom)
                    if anom == 'good' or not os.path.isdir(anom_dir):
                        continue
                    anom_paths = get_image_paths(anom_dir)
                    all_paths.extend(anom_paths)
                    label_ids_list.extend([label_names.index(cat)] * len(anom_paths))
                    all_split_list.extend([anom] * len(anom_paths))
                    print(f"  {cat}/{anom:<20}: {len(anom_paths)}")
    else:
        print("  [train mode] Building paths from train/good")
        for cat in label_names:
            paths = get_image_paths(os.path.join(_MVTEC, cat, 'train', 'good'))
            all_paths.extend(paths)
            label_ids_list.extend([label_names.index(cat)] * len(paths))
            all_split_list.extend(['train'] * len(paths))
            print(f"  {cat}: {len(paths)} images")

    label_ids  = np.array(label_ids_list)
    all_splits = np.array(all_split_list)
    cache_file = args.cache or f'{_model_stem}_multi_zcls_cache.npz'

all_labels = np.array([label_names[i] for i in label_ids])
print(f"\nTotal images: {len(all_paths)}")

# ==============================================================================
# EXTRACT / LOAD LATENTS
# ==============================================================================
if args.deploy_cache:
    # Load from deploy cache — key is 'latent_arr' (saved by DeployViz)
    print(f"\nLoading deploy cache: {args.deploy_cache}")
    _dc   = np.load(args.deploy_cache, allow_pickle=True)
    feats = _dc['latent_arr']
    print(f"Loaded {len(feats)} vectors (dim={feats.shape[1]}).")
    if len(feats) != len(all_paths):
        raise ValueError(
            f"Cache has {len(feats)} entries but reconstructed path list has "
            f"{len(all_paths)} — check --category matches the original deploy run.")
elif not args.no_cache and os.path.exists(cache_file):
    print(f"\nLoading cached z_cls latents: {cache_file}")
    _d          = np.load(cache_file, allow_pickle=True)
    _raw        = _d.get('feats', _d.get('latent_arr'))
    _colors_arr = _d.get('colors_arr', None)
    print(f"Loaded {len(_raw)} vectors (dim={_raw.shape[1]}).")
    if len(_raw) == len(all_paths):
        feats = _raw
    elif _colors_arr is not None:
        # Multi-category cache (has colors_arr) — filter to selected categories
        _sel_colors = [label_colors[l] for l in label_names]
        _mask = np.isin(_colors_arr, _sel_colors)
        feats = _raw[_mask]
        print(f"  Filtered {len(_raw)} → {len(feats)} vectors for {label_names}.")
        if len(feats) != len(all_paths):
            raise ValueError(
                f"After color-filtering: {len(feats)} vectors but {len(all_paths)} paths. "
                f"Check --category matches the categories in the cache.")
    else:
        print(f"  Cache size mismatch ({len(_raw)} cached vs {len(all_paths)} paths) "
              f"— re-extracting for current category selection.")
        feats = extract_zcls(all_paths)
        np.savez(cache_file, feats=feats)
        print(f"  Saved updated cache: {cache_file}")
else:
    print("\nExtracting z_cls latents...")
    feats = extract_zcls(all_paths)
    np.savez(cache_file, feats=feats)
    print(f"Saved cache: {cache_file}")

print(f"Feature matrix: {feats.shape}")

# ==============================================================================
# TEST LATENTS FOR OVERLAY  (--include_test, multi mode, no deploy_cache)
# ==============================================================================
test_feats_normal  = None
test_feats_anomaly = None

if args.include_test and args.mode == 'multi' and not args.deploy_cache:
    _test_paths_n, _test_paths_a = [], []
    for cat in label_names:
        _test_base = os.path.join(_MVTEC, cat, 'test')
        _normal_dir = os.path.join(_test_base, 'good')
        if os.path.isdir(_normal_dir):
            _test_paths_n.extend(get_image_paths(_normal_dir))
        if os.path.isdir(_test_base):
            for _anom in sorted(os.listdir(_test_base)):
                _anom_dir = os.path.join(_test_base, _anom)
                if _anom != 'good' and os.path.isdir(_anom_dir):
                    _test_paths_a.extend(get_image_paths(_anom_dir))
    print(f"\nExtracting test latents — normal: {len(_test_paths_n)}  anomaly: {len(_test_paths_a)}")
    if _test_paths_n:
        test_feats_normal  = extract_zcls(_test_paths_n)
    if _test_paths_a:
        test_feats_anomaly = extract_zcls(_test_paths_a)

# ==============================================================================
# ASSIGN TO TRAINED SVDD CENTERS
# ==============================================================================
print(f"\nAssigning {len(feats)} images to K={K} trained SVDD centers...")
cluster_ids, min_dists, all_dists = assign_clusters(feats, cls_centers_np)

# Silhouette on a sample (skip if single label — not meaningful)
if len(label_names) > 1:
    sil_n   = min(5000, len(feats))
    sil_idx = np.random.default_rng(42).choice(len(feats), size=sil_n, replace=False)
    sil = silhouette_score(feats[sil_idx], cluster_ids[sil_idx])
    print(f"Silhouette score (K={K}): {sil:.4f}")
else:
    sil = float('nan')

purity, dominant = cluster_purity(cluster_ids, label_ids, len(label_names), K)

# Per-label cluster statistics
label_cluster_counts = np.zeros(len(label_names), dtype=int)  # clusters dominated
label_cluster_spans  = np.zeros(len(label_names), dtype=int)  # clusters appeared in
label_cluster_map    = {l: [] for l in label_names}

for k in range(K):
    dom_label = label_names[dominant[k]]
    label_cluster_counts[dominant[k]] += 1
    label_cluster_map[dom_label].append(k)

for i, lbl in enumerate(label_names):
    mask = label_ids == i
    label_cluster_spans[i] = len(np.unique(cluster_ids[mask]))

# Composition matrix [n_labels, K]
comp_matrix = np.zeros((len(label_names), K), dtype=int)
for k in range(K):
    mask = cluster_ids == k
    counts = np.bincount(label_ids[mask], minlength=len(label_names))
    comp_matrix[:, k] = counts

# Print summary
print(f"\n  {'Label':<22} {'N':>5} {'Clusters owned':>15} {'Clusters spanned':>17} {'Cluster IDs owned'}")
print(f"  {'-'*22} {'-'*5} {'-'*15} {'-'*17} {'-'*20}")
for i, lbl in enumerate(label_names):
    n       = (label_ids == i).sum()
    owned   = label_cluster_counts[i]
    spanned = label_cluster_spans[i]
    ids     = str(sorted(label_cluster_map[lbl]))
    print(f"  {lbl:<22} {n:>5} {owned:>15} {spanned:>17}   {ids}")

print(f"\n  Pure clusters  (purity ≥ 0.9): {(purity >= 0.9).sum()} / {K}")
print(f"  Mixed clusters (purity < 0.5): {(purity < 0.5).sum()} / {K}")
print(f"  Empty clusters:                {(np.bincount(cluster_ids, minlength=K) == 0).sum()} / {K}")

# ==============================================================================
# 2-D EMBEDDING  (feats + centers embedded together so they share one manifold)
# ==============================================================================
print(f"\nComputing {args.dim_reduce.upper()} 2-D embedding...")
_data_parts = [feats]
if test_feats_normal  is not None: _data_parts.append(test_feats_normal)
if test_feats_anomaly is not None: _data_parts.append(test_feats_anomaly)

if args.no_center_embed:
    # Fit on data only, project centers separately with transform()
    print("  Centers excluded from fit (--no_center_embed); projecting with transform().")
    _data_embed, _reducer = reduce_2d(np.vstack(_data_parts), method=args.dim_reduce)
    centers2d = _reducer.transform(cls_centers_np)
else:
    # Default: fit on data + centers jointly
    _data_embed, _reducer = reduce_2d(
        np.vstack(_data_parts + [cls_centers_np]), method=args.dim_reduce)
    centers2d = _data_embed[sum(len(p) for p in _data_parts):]
    _data_embed = _data_embed[:sum(len(p) for p in _data_parts)]

_off    = len(feats)
embed2d = _data_embed[:_off]
test_embed_normal  = None
test_embed_anomaly = None
if test_feats_normal is not None:
    test_embed_normal = _data_embed[_off:_off + len(test_feats_normal)]
    _off += len(test_feats_normal)
if test_feats_anomaly is not None:
    test_embed_anomaly = _data_embed[_off:_off + len(test_feats_anomaly)]
print("Embedding done.")

# ==============================================================================
# FIGURE 1: Scatter — label ground-truth (left) vs SVDD cluster (right)
# ==============================================================================
cmap_k   = plt.cm.tab20 if K <= 20 else plt.cm.hsv
k_colors = cmap_k(np.linspace(0, 1, K))

fig1, axes1 = plt.subplots(1, 2, figsize=(22, 8))
title_sil = f"sil={sil:.3f}" if not np.isnan(sil) else ""
fig1.suptitle(
    f"ClsSVDD Latent Space (z_cls) — K={K}  ({args.dim_reduce.upper()}"
    + (f", {title_sil})" if title_sil else ")"),
    fontsize=14, fontweight='bold')

# Helper: overlay test points on a given axes
def _overlay_test(ax):
    if test_embed_normal is not None:
        ax.scatter(test_embed_normal[:, 0], test_embed_normal[:, 1],
                   marker='o', s=60, c='limegreen', edgecolors='black',
                   linewidths=0.7, zorder=6, alpha=0.9, label='Test — normal')
    if test_embed_anomaly is not None:
        ax.scatter(test_embed_anomaly[:, 0], test_embed_anomaly[:, 1],
                   marker='X', s=70, c='red', edgecolors='black',
                   linewidths=0.7, zorder=6, alpha=0.9, label='Test — anomaly')

# Left — label ground truth
ax = axes1[0]
_test_suffix = " + Test overlay" if args.include_test else ""
ax.set_title(f"Label ground truth{_test_suffix}", fontsize=11)
for lbl in label_names:
    mask = all_labels == lbl
    ax.scatter(embed2d[mask, 0], embed2d[mask, 1],
               c=label_colors[lbl], alpha=0.5, s=15, label=lbl)
_overlay_test(ax)
ax.set_xlabel(f"{args.dim_reduce.upper()} 1"); ax.set_ylabel(f"{args.dim_reduce.upper()} 2")
ax.legend(title="Label", bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, markerscale=2)
ax.grid(True, alpha=0.2)

# Right — SVDD cluster assignment
ax = axes1[1]
ax.set_title(f"SVDD Cluster assignment  (K={K} trained centers){_test_suffix}", fontsize=11)
for k in range(K):
    mask = cluster_ids == k
    if not mask.any():
        continue
    dom  = label_names[dominant[k]]
    pur  = purity[k]
    lbl  = f"C{k}→{dom[:6]}({pur:.0%})" if mask.sum() / len(feats) >= 0.01 else None
    ax.scatter(embed2d[mask, 0], embed2d[mask, 1],
               color=k_colors[k], alpha=0.5, s=15, label=lbl)
ax.scatter(
    *centers2d.T,
    marker='x', s=80, c='black', linewidths=1.5, zorder=5, label='Centers'
)
_overlay_test(ax)
ax.set_xlabel(f"{args.dim_reduce.upper()} 1"); ax.set_ylabel(f"{args.dim_reduce.upper()} 2")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, title="Cluster → dominant",
          bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=5, markerscale=2)
ax.grid(True, alpha=0.2)

plt.tight_layout()
out1 = os.path.join(args.save_dir, f"K{K:03d}_01_Scatter_{args.dim_reduce}.png")
plt.savefig(out1, dpi=200, bbox_inches='tight')
print(f"\nSaved: {out1}")
plt.show()

# ==============================================================================
# FIGURE 2: Heatmap — % of each label's images per cluster
# ==============================================================================
label_totals = comp_matrix.sum(axis=1, keepdims=True).clip(min=1)
pct_matrix   = comp_matrix / label_totals * 100

fig2_w = max(16, K * 0.45)
fig2_h = max(5,  len(label_names) * 0.55)
fig2, ax2 = plt.subplots(figsize=(fig2_w, fig2_h))
ax2.set_title(
    f"Label Distribution Across SVDD Clusters  (K={K})\n"
    f"Each row sums to 100% — columns that split a row reveal local sub-groups",
    fontsize=11, fontweight='bold')

im = ax2.imshow(pct_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
ax2.set_yticks(range(len(label_names)))
ax2.set_yticklabels(label_names, fontsize=8)
ax2.set_xticks(range(K))
ax2.set_xticklabels([f"C{k}" for k in range(K)], fontsize=6, rotation=90)
ax2.set_xlabel("SVDD Cluster ID"); ax2.set_ylabel("Label")
plt.colorbar(im, ax=ax2, label="% of label images in cluster", shrink=0.8)

for i in range(len(label_names)):
    for k in range(K):
        v = pct_matrix[i, k]
        if v >= 5:
            ax2.text(k, i, f"{v:.0f}", ha='center', va='center', fontsize=5,
                     color='white' if v > 60 else 'black')

plt.tight_layout()
out2 = os.path.join(args.save_dir, f"K{K:03d}_02_LabelHeatmap.png")
plt.savefig(out2, dpi=200, bbox_inches='tight')
print(f"Saved: {out2}")
plt.show()

# ==============================================================================
# FIGURE 3: Bar chart — clusters owned per label
# ==============================================================================
n_labels = len(label_names)
baseline = K / n_labels if n_labels > 0 else K

fig3, ax3 = plt.subplots(figsize=(max(10, n_labels * 0.75), 5))
ax3.set_title(
    f"SVDD Clusters Owned per Label  (K={K})\n"
    f"Dashed line = uniform baseline ({baseline:.1f} clusters/label)",
    fontsize=11, fontweight='bold')

bars = ax3.bar(
    range(n_labels),
    label_cluster_counts,
    color=[label_colors[l] for l in label_names],
    edgecolor='k', linewidth=0.5)
ax3.axhline(baseline, color='black', linestyle='--', linewidth=1.2,
            label=f"Uniform baseline ({baseline:.1f})")

ax3.set_xticks(range(n_labels))
ax3.set_xticklabels(label_names, rotation=45, ha='right', fontsize=8)
ax3.set_ylabel("Number of SVDD clusters owned (dominant label)")
ax3.set_ylim(0, max(label_cluster_counts.max() + 1, int(baseline) + 2))
ax3.legend(fontsize=9)
ax3.grid(True, axis='y', alpha=0.3)

for bar, cnt in zip(bars, label_cluster_counts):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
             str(cnt), ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
out3 = os.path.join(args.save_dir, f"K{K:03d}_03_ClustersPerLabel.png")
plt.savefig(out3, dpi=200, bbox_inches='tight')
print(f"Saved: {out3}")
plt.show()

# ==============================================================================
# FIGURE 4: Per-label zoom — points colored by which SVDD cluster they fell into
# ==============================================================================
n_cols  = min(4, n_labels)
n_rows  = (n_labels + n_cols - 1) // n_cols if n_labels > 0 else 1
fig4, axes4 = plt.subplots(n_rows, n_cols,
                            figsize=(5 * n_cols, 4 * n_rows),
                            squeeze=False)
fig4.suptitle(
    f"Per-Label Local SVDD Clusters  (K={K})\n"
    f"Points colored by their SVDD cluster assignment",
    fontsize=13, fontweight='bold')

for idx, lbl in enumerate(label_names):
    ax   = axes4[idx // n_cols][idx % n_cols]
    mask = all_labels == lbl
    emb  = embed2d[mask]
    cids = cluster_ids[mask]
    uniq = np.unique(cids)

    local_cmap = plt.cm.Set1(np.linspace(0, 1, max(len(uniq), 2)))
    for j, k in enumerate(uniq):
        smask = cids == k
        frac  = smask.sum() / mask.sum()
        ax.scatter(emb[smask, 0], emb[smask, 1],
                   color=local_cmap[j], alpha=0.7, s=18,
                   label=f"C{k} ({frac:.0%})")

    owned   = label_cluster_counts[idx]
    spanned = label_cluster_spans[idx]
    ax.set_title(f"{lbl}  |  owned={owned}  spanned={spanned}",
                 fontsize=8, fontweight='bold')
    ax.set_xlabel(f"{args.dim_reduce.upper()} 1", fontsize=7)
    ax.set_ylabel(f"{args.dim_reduce.upper()} 2", fontsize=7)
    ax.legend(fontsize=5, markerscale=1.5, loc='best', title="SVDD cluster")
    ax.grid(True, alpha=0.2)
    ax.tick_params(labelsize=6)

for idx in range(n_labels, n_rows * n_cols):
    axes4[idx // n_cols][idx % n_cols].set_visible(False)

plt.tight_layout()
out4 = os.path.join(args.save_dir, f"K{K:03d}_04_PerLabelLocalClusters_{args.dim_reduce}.png")
plt.savefig(out4, dpi=200, bbox_inches='tight')
print(f"Saved: {out4}")
plt.show()

# ==============================================================================
# FIGURE 5: Per-cluster distance histograms with R0 / R_final overlaid
#           Shows how tight each SVDD hypersphere is and how many images are
#           inside vs. outside the radius.
# ==============================================================================
cluster_sizes = np.bincount(cluster_ids, minlength=K)
non_empty     = np.where(cluster_sizes > 0)[0]
n_show        = len(non_empty)

n_cols5 = min(10, n_show)
n_rows5 = (n_show + n_cols5 - 1) // n_cols5
fig5, axes5 = plt.subplots(n_rows5, n_cols5,
                            figsize=(2.5 * n_cols5, 2.5 * n_rows5),
                            squeeze=False)
fig5.suptitle(
    f"Per-Cluster Distance Distributions  (K={K})\n"
    f"Distances from each image's z_cls to its nearest SVDD center"
    + (" | vertical lines = R0 (dashed) and R_final (solid)" if R_final_cls is not None else ""),
    fontsize=11, fontweight='bold')

for j, k in enumerate(non_empty):
    ax  = axes5[j // n_cols5][j % n_cols5]
    mask = cluster_ids == k
    dists_k = min_dists[mask]
    dom_lbl = label_names[dominant[k]]

    ax.hist(dists_k, bins=20, color=k_colors[k], alpha=0.75, edgecolor='k', linewidth=0.3)

    if R_final_cls is not None:
        r0    = float(R0_cls[k])    if R0_cls.ndim > 0    else float(R0_cls)
        rfin  = float(R_final_cls[k]) if R_final_cls.ndim > 0 else float(R_final_cls)
        ax.axvline(r0,   color='navy',  linestyle='--', linewidth=1.0, label=f'R0={r0:.2f}')
        ax.axvline(rfin, color='crimson', linestyle='-',  linewidth=1.2, label=f'Rf={rfin:.2f}')
        pct_inside = (dists_k <= rfin).mean() * 100
        ax.text(0.97, 0.95, f"{pct_inside:.0f}%\ninside",
                transform=ax.transAxes, ha='right', va='top', fontsize=5, color='crimson')

    ax.set_title(f"C{k} ({cluster_sizes[k]})\n→{dom_lbl[:8]} ({purity[k]:.0%})",
                 fontsize=6, fontweight='bold')
    ax.tick_params(labelsize=5)
    ax.set_xlabel("dist", fontsize=5)
    if j == 0:
        ax.legend(fontsize=4)

for j in range(n_show, n_rows5 * n_cols5):
    axes5[j // n_cols5][j % n_cols5].set_visible(False)

plt.tight_layout()
out5 = os.path.join(args.save_dir, f"K{K:03d}_05_ClusterDistanceHistograms.png")
plt.savefig(out5, dpi=200, bbox_inches='tight')
print(f"Saved: {out5}")
plt.show()

# ==============================================================================
# FIGURE 6: Cluster size bar chart  (how many images per cluster)
# ==============================================================================
fig6, ax6 = plt.subplots(figsize=(max(14, K * 0.35), 4))
ax6.set_title(f"Images per SVDD Cluster  (K={K})", fontsize=12, fontweight='bold')
x     = np.arange(K)
bars6 = ax6.bar(x, cluster_sizes,
                color=[k_colors[k] for k in range(K)],
                edgecolor='k', linewidth=0.3)
ax6.axhline(len(feats) / K, color='black', linestyle='--', linewidth=1.2,
            label=f"Uniform ({len(feats)//K} imgs/cluster)")
ax6.set_xlabel("SVDD Cluster ID"); ax6.set_ylabel("Number of images")
ax6.set_xticks(x[::max(1, K // 20)])
ax6.set_xticklabels([f"C{k}" for k in x[::max(1, K // 20)]], rotation=90, fontsize=7)
ax6.legend(fontsize=9)
ax6.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
out6 = os.path.join(args.save_dir, f"K{K:03d}_06_ClusterSizes.png")
plt.savefig(out6, dpi=200, bbox_inches='tight')
print(f"Saved: {out6}")
plt.show()

# ==============================================================================
# FIGURE 7: Image sample grids — N closest images per cluster
#
#   Each page covers CLUSTERS_PER_PAGE clusters.
#   Each cluster block = title row + grid of sample images, each annotated with
#   its true category label and distance to the cluster center.
#   This answers "why did category X end up in cluster C?" visually.
# ==============================================================================
if not args.no_samples:
    N_SAMPLES       = args.samples_per_cluster   # images per cluster
    CLUSTERS_PER_PAGE = 10                        # clusters per saved figure
    IMG_THUMB        = 96                          # thumbnail side in pixels

    # all_dists[i, k] = distance from image i to center k
    # We want the N images with the smallest distance to their assigned center k
    all_paths_arr = np.array(all_paths)

    print(f"\nGenerating cluster sample grids ({N_SAMPLES} images/cluster)...")

    pages = [non_empty[i:i+CLUSTERS_PER_PAGE]
             for i in range(0, len(non_empty), CLUSTERS_PER_PAGE)]

    for page_idx, page_clusters in enumerate(pages):
        n_c   = len(page_clusters)
        fig7, axes7 = plt.subplots(
            n_c, N_SAMPLES + 1,           # +1 for the text-info column
            figsize=((N_SAMPLES + 1) * (IMG_THUMB / 40),
                      n_c * (IMG_THUMB / 40 + 0.6)),
            squeeze=False
        )
        fig7.suptitle(
            f"Cluster Image Samples  (K={K}, page {page_idx+1}/{len(pages)})\n"
            f"Columns: closest → farthest to center  |  caption: category  dist",
            fontsize=9, fontweight='bold')

        for row, k in enumerate(page_clusters):
            mask     = cluster_ids == k
            indices  = np.where(mask)[0]
            dists_k  = min_dists[indices]               # distances for this cluster
            order    = np.argsort(dists_k)              # closest first
            sel_idx  = indices[order[:N_SAMPLES]]       # global indices of top-N
            sel_dist = dists_k[order[:N_SAMPLES]]

            dom_lbl = label_names[dominant[k]]
            pur     = purity[k]

            # ── Info column (col 0) ────────────────────────────────────────────
            ax_info = axes7[row, 0]
            ax_info.axis('off')

            # Category breakdown for this cluster
            if cluster_sizes[k] > 0:
                cat_counts = np.bincount(label_ids[mask], minlength=len(label_names))
                breakdown  = sorted(
                    [(label_names[i], cat_counts[i])
                     for i in range(len(label_names)) if cat_counts[i] > 0],
                    key=lambda x: -x[1]
                )
                lines = [f"C{k}  ({cluster_sizes[k]} imgs)",
                         f"purity={pur:.0%}",
                         f"dom: {dom_lbl}"]
                lines += [f"  {cat}: {cnt}" for cat, cnt in breakdown[:6]]
                # If using deploy cache, also show normal vs anomaly split
                if args.deploy_cache and 'all_splits' in dir():
                    split_counts = {}
                    for s in all_splits[mask]:
                        split_counts[s] = split_counts.get(s, 0) + 1
                    normal_n = split_counts.pop('normal', 0)
                    anom_n   = sum(split_counts.values())
                    lines += [f"  norm={normal_n} anom={anom_n}"]
            else:
                lines = [f"C{k}  (empty)"]

            ax_info.text(0.05, 0.95, "\n".join(lines),
                         transform=ax_info.transAxes,
                         va='top', ha='left', fontsize=5.5,
                         fontfamily='monospace',
                         bbox=dict(boxstyle='round,pad=0.3',
                                   facecolor=label_colors.get(dom_lbl, 'lightgray'),
                                   alpha=0.35))

            # ── Image columns ──────────────────────────────────────────────────
            for col, (gidx, dist) in enumerate(zip(sel_idx, sel_dist)):
                ax_img = axes7[row, col + 1]
                try:
                    img = Image.open(all_paths_arr[gidx]).convert('RGB')
                    img = img.resize((IMG_THUMB, IMG_THUMB), Image.LANCZOS)
                    ax_img.imshow(np.array(img))
                except Exception:
                    ax_img.set_facecolor('lightgray')

                cat_lbl = all_labels[gidx]
                ax_img.set_title(f"{cat_lbl}\nd={dist:.2f}",
                                 fontsize=4.5, pad=1,
                                 color=label_colors.get(cat_lbl, 'black'))
                ax_img.axis('off')

            # Hide unused image columns (if fewer than N_SAMPLES in this cluster)
            for col in range(len(sel_idx), N_SAMPLES):
                axes7[row, col + 1].axis('off')

        plt.subplots_adjust(wspace=0.04, hspace=0.55)
        out7 = os.path.join(args.save_dir,
                            f"K{K:03d}_07_ClusterSamples_p{page_idx+1:02d}.png")
        plt.savefig(out7, dpi=180, bbox_inches='tight')
        print(f"  Saved: {out7}")
        plt.close(fig7)   # close to avoid memory build-up across many pages

    print(f"Cluster sample grids done ({len(pages)} pages).")

print(f"\nAll outputs saved to: {args.save_dir}/")
print("Done.")
