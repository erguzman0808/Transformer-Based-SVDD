import argparse
import torch
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             confusion_matrix, silhouette_score, silhouette_samples,
                             roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, f1_score)
from scipy.optimize import linear_sum_assignment
import umap.umap_ as umap
import os

# ============================================================================
# ARGUMENTS
# ============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--mode',         type=str, default='multi', choices=['single', 'multi'],
                    help='"single" = one folder color-coded by filename; "multi" = MVTec categories (default: multi).')
parser.add_argument('--category',     type=str, nargs='+', default=None,
                    help='[multi mode] One or more MVTec categories to include '
                         '(e.g. --category bottle pill wood). Default: all available.')
parser.add_argument('--aug_viz',      action='store_true',
                    help='Extract augmented latents and overlay on PCA/UMAP + show distance histogram')
parser.add_argument('--aug_repeats',  type=float, default=1.0,
                    help='If >=1: repeat each train image N times. If <1: random fraction of train images.')
parser.add_argument('--aug_strength', type=str, default='strong', choices=['mild', 'strong'],
                    help='Augmentation strength: mild or strong (default: strong)')
parser.add_argument('--preview_aug',  action='store_true',
                    help='Save a grid of original + augmented versions and exit (no latent extraction)')
parser.add_argument('--K',            type=int, default=None,
                    help='Override number of K-Means clusters. Default: number of unique categories.')
parser.add_argument('--eval_anomaly', action='store_true',
                    help='Compute normal vs anomaly distance histograms and ROC/PR metrics per category.')
parser.add_argument('--anomaly_dir',  type=str, default=None,
                    help='[single mode] Folder of anomaly images for --eval_anomaly.')
parser.add_argument('--cache',        type=str, default=None,
                    help='Path to an existing .npz cache file (e.g. DINOv2_cluster_analysis_all.npz). '
                         'Supports both DimReduction format (latent_array+colors_arr) and '
                         'ClusterAnalysis format (feats key only).')
args = parser.parse_args()

_model_stem = 'DINOv2'

# Device configuration
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.set_float32_matmul_precision("high")
print(f"Using device: {device}")

# ============================================================================
# LOAD DINOV2 MODEL
# ============================================================================
print("Loading DINOv2 model...")
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(device).eval()
print("DINOv2 model loaded successfully!")

# ============================================================================
# TRANSFORMS FOR DINOV2
# ============================================================================
IMG_SIZE = 518

dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# ---- Mild augmentation (PIL-stage only) ------------------------------------
_spatial_aug_mild = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=30, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
])

# ---- Strong augmentation: local defects (scratches, stains, blur patches) --
import random as _random
from PIL import ImageDraw, ImageFilter

import math as _math

def _add_scratches(img, n=3):
    """Draw thin random lines simulating surface scratches."""
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(n):
        x0, y0 = _random.randint(0, w), _random.randint(0, h)
        length  = _random.randint(w // 4, w // 2)
        angle   = _random.uniform(0, _math.pi)
        x1 = int(x0 + length * _math.cos(angle))
        y1 = int(y0 + length * _math.sin(angle))
        brightness = _random.randint(160, 255)
        color = (brightness, brightness, brightness)
        width = _random.randint(1, 5)
        draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
    return img

def _add_stains(img, n=2):
    """Draw semi-transparent elliptical blobs simulating stains."""
    overlay = img.copy()
    draw    = ImageDraw.Draw(overlay)
    w, h    = img.size
    for _ in range(n):
        cx, cy = _random.randint(0, w), _random.randint(0, h)
        rx = _random.randint(w // 8, w // 3)
        ry = _random.randint(h // 8, h // 3)
        r, g, b = _random.randint(60, 180), _random.randint(40, 130), _random.randint(10, 80)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(r, g, b))
    alpha = _random.uniform(0.3, 0.6)
    return Image.blend(img, overlay, alpha)

def _add_blur_patches(img, n=2):
    """Blur random rectangular patches of the image."""
    w, h = img.size
    for _ in range(n):
        pw = _random.randint(w // 5, w // 2)
        ph = _random.randint(h // 5, h // 2)
        x0 = _random.randint(0, w - pw)
        y0 = _random.randint(0, h - ph)
        patch  = img.crop((x0, y0, x0 + pw, y0 + ph))
        radius = _random.randint(8, 20)
        patch  = patch.filter(ImageFilter.GaussianBlur(radius=radius))
        img.paste(patch, (x0, y0))
    return img

def _apply_defect_aug(img):
    """Apply a random subset of defect augmentations to a PIL image."""
    if _random.random() < 0.8:
        img = _add_scratches(img, n=_random.randint(2, 6))
    if _random.random() < 0.7:
        img = _add_stains(img, n=_random.randint(1, 4))
    if _random.random() < 0.8:
        img = _add_blur_patches(img, n=_random.randint(1, 3))
    return img

def _apply_aug(path):
    """Open an image, apply augmentation, return DINOv2 input tensor (1, C, H, W)."""
    img = Image.open(path).convert('RGB')
    if args.aug_strength == 'mild':
        img = _spatial_aug_mild(img)
    else:
        img = _apply_defect_aug(img)
    x = dino_transform(img)
    return x.unsqueeze(0).to(device)


def load_image(image_path):
    image = Image.open(image_path).convert('RGB')
    return dino_transform(image)

def extract_dino_features(image_tensor):
    with torch.inference_mode():
        feats = dino_model.forward_features(image_tensor)
        latent_vector = feats["x_norm_clstoken"]
    return latent_vector

def get_image_paths(folder_path, extensions=(".png", ".jpg", ".jpeg")):
    image_paths = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(root, file))
    return sorted(image_paths)

# ============================================================================
# MODE SELECTION
#   'single'  — one folder, color-coded by filename patterns (original)
#   'multi'   — multiple named folders, each folder = one class
# ============================================================================
MODE = args.mode

# ---- Auto-detect cluster vs local -----------------------------------------
_CLUSTER_BASE = '/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images'
_LOCAL_BASE   = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images'
_DATA_BASE    = _CLUSTER_BASE if os.path.isdir(_CLUSTER_BASE) else _LOCAL_BASE

# ---- Single-folder config (used when MODE == 'single') --------------------
train_folder = os.path.join(_DATA_BASE, 'Outdoor_Training/augmented_data_RGB')
cache_file_single = f'{_model_stem}_single_cache.npz'

# ---- Multi-folder config (used when MODE == 'multi') ----------------------
_mvtec_base = os.path.join(_DATA_BASE, 'mvtec_anomaly_detection')

# Auto-detect all available MVTec categories (any subdir with train/good/)
_ALL_MVTEC_CATS = sorted([
    d for d in os.listdir(_mvtec_base)
    if os.path.isdir(os.path.join(_mvtec_base, d, 'train', 'good'))
]) if os.path.isdir(_mvtec_base) else ['bottle', 'pill', 'wood']

# Apply --category filter (now a list); default = all detected categories
_selected_cats = args.category if args.category else _ALL_MVTEC_CATS
_unknown = [c for c in _selected_cats if c not in _ALL_MVTEC_CATS]
if _unknown:
    raise ValueError(f"Unknown categories: {_unknown}. Available: {_ALL_MVTEC_CATS}")

# Auto-assign colors from tab20
_PALETTE = [
    'royalblue', 'tomato', 'forestgreen', 'darkorange', 'mediumpurple',
    'deepskyblue', 'crimson', 'limegreen', 'gold', 'saddlebrown',
    'hotpink', 'teal', 'navy', 'olive', 'darkviolet',
]
category_folders = {cat: f'{_mvtec_base}/{cat}/train/good' for cat in _selected_cats}
category_colors  = {cat: _PALETTE[i % len(_PALETTE)] for i, cat in enumerate(_selected_cats)}
print(f"Selected categories ({len(_selected_cats)}): {_selected_cats}")

_cache_suffix    = '_'.join(_selected_cats) if args.category else 'all'
cache_file_multi = f'{_model_stem}_multi_{_cache_suffix}_cache.npz'
if args.cache:
    cache_file_multi = args.cache

# ============================================================================
# BUILD IMAGE LIST & LABELS DEPENDING ON MODE
# ============================================================================
if MODE == 'single':
    cache_file = cache_file_single
    train_images = get_image_paths(train_folder)
    print(f"Found {len(train_images)} training images.")

    def _get_color(path):
        if 'brick3_' in path or 'brick2_' in path or 'brick_' in path:
            return 'red'
        elif 'dark_' in path:
            return 'black'
        elif 'colorb_' in path:
            return 'orange'
        elif 'color_' in path or 'color2_' in path or 'color3_' in path:
            return 'blue'
        elif 'grass' in path:
            return 'green'
        else:
            return 'gray'

elif MODE == 'multi':
    cache_file = cache_file_multi
    train_images = []
    _multi_labels = []
    for _cat, _folder in category_folders.items():
        _paths = get_image_paths(_folder)
        print(f"Found {len(_paths)} images for '{_cat}'")
        train_images.extend(_paths)
        _multi_labels.extend([_cat] * len(_paths))
    print(f"Total images: {len(train_images)}")

else:
    raise ValueError(f"Unknown MODE: {MODE!r}. Choose 'single' or 'multi'.")

# ============================================================================
# PREVIEW AUGMENTATION (--preview_aug: save grid and exit)
# ============================================================================
if args.preview_aug:
    import random
    sample_path = random.choice(train_images)
    orig = Image.open(sample_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    n_aug = 6
    fig_p, axes_p = plt.subplots(1, n_aug + 1, figsize=(3 * (n_aug + 1), 3))
    axes_p[0].imshow(orig); axes_p[0].set_title("Original"); axes_p[0].axis('off')
    for j in range(n_aug):
        aug_img = Image.open(sample_path).convert('RGB')
        if args.aug_strength == 'mild':
            aug_img = _spatial_aug_mild(aug_img)
        else:
            aug_img = _apply_defect_aug(aug_img)
        aug_img = aug_img.resize((IMG_SIZE, IMG_SIZE))
        axes_p[j + 1].imshow(aug_img)
        axes_p[j + 1].set_title(f"Aug {j+1} ({args.aug_strength})")
        axes_p[j + 1].axis('off')
    plt.suptitle(f"Augmentation preview: {os.path.basename(sample_path)}", fontsize=11)
    plt.tight_layout()
    out_path = f"DINOv2_AugPreview_{args.aug_strength}.png"
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Saved augmentation preview to: {out_path}")
    plt.show()
    import sys; sys.exit(0)

# ============================================================================
# EXTRACT DINOV2 FEATURES (with caching)
# ============================================================================
if os.path.exists(cache_file):
    print(f"\nLoading cached features from: {cache_file}")
    cache = np.load(cache_file, allow_pickle=True)
    # Support both DimReduction format (latent_array+colors_arr) and
    # ClusterAnalysis format (feats key, colors reconstructed from labels).
    if 'latent_array' in cache:
        latent_array = cache['latent_array']
        colors_arr   = cache['colors_arr']
    else:  # ClusterAnalysis format
        latent_array = cache['feats']
        if len(_multi_labels) != len(latent_array):
            raise ValueError(
                f"Cache '{cache_file}' has {len(latent_array)} features but the current "
                f"image scan found {len(_multi_labels)} images ({_selected_cats}).\n"
                f"The cache was likely built with a different category selection.\n"
                f"Delete '{cache_file}' and re-run to rebuild it for the current selection."
            )
        colors_arr = np.array([category_colors[lbl] for lbl in _multi_labels])
    print(f"Loaded {len(latent_array)} cached features.")
else:
    print("\nExtracting DINOv2 features...")
    latent_vectors = []
    colors = []
    with torch.no_grad():
        for i, image_path in enumerate(train_images):
            if i % 10 == 0:
                print(f"Processing image {i+1}/{len(train_images)}...")

            img = load_image(image_path).unsqueeze(0).to(device)
            latent = extract_dino_features(img)
            latent_vectors.append(latent.cpu().numpy().flatten())

            if MODE == 'single':
                colors.append(_get_color(image_path))
            else:  # multi
                colors.append(category_colors[_multi_labels[i]])

    latent_array = np.vstack(latent_vectors)
    colors_arr = np.array(colors)
    np.savez(cache_file, latent_array=latent_array, colors_arr=colors_arr)
    print(f"Saved feature cache to: {cache_file}")

print(f"Feature array shape: {latent_array.shape}")

# Build a color -> readable label mapping for the legend
if MODE == 'multi':
    _color_to_label = {v: k for k, v in category_colors.items()}
else:
    _color_to_label = {}   # color IS the label in single mode

def color_label(c):
    return _color_to_label.get(c, c)

# ============================================================================
# AUGMENTED FEATURE EXTRACTION (--aug_viz)
# ============================================================================
aug_latent_array = None
aug_colors_arr   = None

if args.aug_viz:
    # Build the list of paths to augment
    if args.aug_repeats < 1.0:
        n_sample = max(1, int(len(train_images) * args.aug_repeats))
        rng_paths = np.random.default_rng(0)
        aug_paths = list(rng_paths.choice(train_images, size=n_sample, replace=False))
        if MODE == 'multi':
            aug_path_labels = []
            for p in aug_paths:
                idx = train_images.index(p)
                aug_path_labels.append(_multi_labels[idx])
    else:
        n_repeat = int(args.aug_repeats)
        aug_paths = train_images * n_repeat
        if MODE == 'multi':
            aug_path_labels = _multi_labels * n_repeat

    print(f"\nExtracting augmented DINOv2 features ({len(aug_paths)} images, "
          f"strength={args.aug_strength})...")
    aug_vecs = []
    aug_colors = []
    with torch.no_grad():
        for i, path in enumerate(aug_paths):
            if i % 10 == 0:
                print(f"  Augmented {i+1}/{len(aug_paths)}...")
            x = _apply_aug(path)
            feat = extract_dino_features(x)
            aug_vecs.append(feat.cpu().numpy().flatten())
            if MODE == 'single':
                aug_colors.append(_get_color(path))
            else:
                aug_colors.append(category_colors[aug_path_labels[i]])

    aug_latent_array = np.vstack(aug_vecs)
    aug_colors_arr   = np.array(aug_colors)
    print(f"Augmented feature array shape: {aug_latent_array.shape}")

# ============================================================================
# PCA REDUCTION
# ============================================================================
print("\nPerforming PCA reduction...")
pca = PCA(n_components=2)

if args.aug_viz and aug_latent_array is not None:
    combined = np.vstack([latent_array, aug_latent_array])
    pca.fit(combined)
    latent_2d_pca = pca.transform(latent_array)
    aug_2d_pca    = pca.transform(aug_latent_array)
else:
    latent_2d_pca = pca.fit_transform(latent_array)

print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.2%}")

# ============================================================================
# UMAP REDUCTION
# ============================================================================
print("\nPerforming UMAP reduction...")
umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)

if args.aug_viz and aug_latent_array is not None:
    combined = np.vstack([latent_array, aug_latent_array])
    all_2d   = umap_reducer.fit_transform(combined)
    latent_2d_umap = all_2d[:len(latent_array)]
    aug_2d_umap    = all_2d[len(latent_array):]
else:
    latent_2d_umap = umap_reducer.fit_transform(latent_array)

print("UMAP reduction complete.")

# ============================================================================
# CLUSTERING EVALUATION
# ============================================================================
print("\nEvaluating clustering against ground-truth color labels...")

unique_colors = np.unique(colors_arr)
num_classes = args.K if args.K is not None else len(unique_colors)

# Map string labels to integer IDs
label_to_id = {c: i for i, c in enumerate(unique_colors)}
true_labels = np.array([label_to_id[c] for c in colors_arr])

# K-Means with k = num_classes (overridable via --K)
kmeans = KMeans(n_clusters=num_classes, random_state=42, n_init=10)
cluster_ids = kmeans.fit_predict(latent_array)
cluster_centers = kmeans.cluster_centers_   # shape (num_classes, D)

id_to_label      = {v: k for k, v in label_to_id.items()}
cluster_palette  = plt.cm.tab10(np.linspace(0, 1, max(num_classes, 2)))

# Hungarian matching is only valid when K == number of true label classes
_n_true_classes  = len(unique_colors)
_can_match        = num_classes > 1 and num_classes == _n_true_classes

if _can_match:
    # -- Hungarian matching: find the best cluster -> label assignment ------
    cost_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_id, cluster_id in zip(true_labels, cluster_ids):
        cost_matrix[true_id, cluster_id] += 1

    row_ind, col_ind     = linear_sum_assignment(-cost_matrix)
    cluster_to_label     = {col_ind[i]: row_ind[i] for i in range(num_classes)}
    predicted_labels     = np.array([cluster_to_label[c] for c in cluster_ids])

    accuracy    = np.mean(predicted_labels == true_labels)
    ari         = adjusted_rand_score(true_labels, cluster_ids)
    nmi         = normalized_mutual_info_score(true_labels, cluster_ids)
    conf_matrix = confusion_matrix(true_labels, predicted_labels)

    print(f"\nClustering Accuracy (Hungarian): {accuracy:.2%}")
    print(f"Adjusted Rand Index (ARI):       {ari:.4f}  (1.0 = perfect, 0 = random)")
    print(f"Normalized Mutual Info (NMI):    {nmi:.4f}  (1.0 = perfect, 0 = no info)")
    print("\nPer-class accuracy:")
    for i, color in enumerate(unique_colors):
        class_mask = true_labels == i
        class_acc  = np.mean(predicted_labels[class_mask] == true_labels[class_mask])
        print(f"  {color:<10}: {class_acc:.2%}  ({class_mask.sum()} samples)")

    # -- Confusion matrix plot ---------------------------------------------
    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    im = ax_cm.imshow(conf_matrix, cmap='Blues')
    ax_cm.set_xticks(range(num_classes)); ax_cm.set_yticks(range(num_classes))
    _cluster_labels = [f'Cluster {i}' for i in range(num_classes)]
    ax_cm.set_xticklabels(_cluster_labels, rotation=45, ha='right')
    ax_cm.set_yticklabels(_cluster_labels)
    ax_cm.set_xlabel("Predicted cluster"); ax_cm.set_ylabel("True cluster")
    ax_cm.set_title("Clustering Confusion Matrix\n(Hungarian-matched)", fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax_cm)
    for i in range(num_classes):
        for j in range(num_classes):
            ax_cm.text(j, i, str(conf_matrix[i, j]), ha='center', va='center',
                       color='white' if conf_matrix[i, j] > conf_matrix.max() / 2 else 'black')
    plt.tight_layout()
    _out_cm = f"{_model_stem}_{_cache_suffix}_ConfusionMatrix.png"
    plt.savefig(_out_cm, dpi=300, bbox_inches='tight')
    print(f"\nSaved confusion matrix to: {_out_cm}")
    plt.show()
else:
    cluster_to_label = {k: 0 for k in range(num_classes)}
    predicted_labels = cluster_ids.copy()
    accuracy = ari = nmi = float('nan')
    if num_classes == 1:
        print("\n[Single cluster] Clustering metrics skipped (requires ≥2 clusters).")
    else:
        print(f"\n[K={num_classes} > n_classes={_n_true_classes}] "
              "Hungarian matching skipped — silhouette still computed below.")

# -- Silhouette (always computed when K > 1) ------------------------------
if num_classes > 1:
    sil_sample_size = min(5000, len(latent_array))
    rng     = np.random.default_rng(42)
    sil_idx = rng.choice(len(latent_array), size=sil_sample_size, replace=False)
    sil_global  = silhouette_score(latent_array[sil_idx], cluster_ids[sil_idx])
    sil_samples = silhouette_samples(latent_array[sil_idx], cluster_ids[sil_idx])
    sil_per_cluster = {
        k: sil_samples[cluster_ids[sil_idx] == k].mean()
        for k in range(num_classes)
    }

    print(f"\nSilhouette Score (global):       {sil_global:.4f}  (1.0 = dense+separated, 0 = overlapping, -1 = wrong)")
    print("\nPer-cluster silhouette:")
    for k in range(num_classes):
        print(f"  Cluster {k}: {sil_per_cluster[k]:.4f}")

    # -- Silhouette plot ---------------------------------------------------
    fig_sil, ax_sil = plt.subplots(figsize=(10, 6))
    ax_sil.set_title("Silhouette Plot per Cluster", fontsize=13, fontweight='bold')
    ax_sil.set_xlabel("Silhouette coefficient"); ax_sil.set_ylabel("Cluster")
    ax_sil.axvline(x=sil_global, color='red', linestyle='--', label=f"Global mean = {sil_global:.3f}")
    y_lower, yticks, ytick_labels = 0, [], []
    for k in range(num_classes):
        vals    = np.sort(sil_samples[cluster_ids[sil_idx] == k])
        y_upper = y_lower + len(vals)
        ax_sil.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                             alpha=0.7, color=cluster_palette[k])
        yticks.append((y_lower + y_upper) / 2)
        ytick_labels.append(f"Cluster {k}")
        y_lower = y_upper + 5
    ax_sil.set_yticks(yticks); ax_sil.set_yticklabels(ytick_labels)
    ax_sil.legend()
    plt.tight_layout()
    _out_sil = f"{_model_stem}_{_cache_suffix}_Silhouette.png"
    plt.savefig(_out_sil, dpi=300, bbox_inches='tight')
    print(f"Saved silhouette plot to: {_out_sil}")
    plt.show()
else:
    sil_global = float('nan')

# ============================================================================
# VISUALIZATION — PCA & UMAP (ground truth colors + cluster overlay)
# ============================================================================
print("\nCreating visualizations...")

_n_rows = 2 if num_classes > 1 else 1
fig, axes = plt.subplots(_n_rows, 2, figsize=(18, 7 * _n_rows), squeeze=False)

for col, (latent_2d, aug_2d, space_name, xlabel, ylabel) in enumerate([
    (latent_2d_pca,  aug_2d_pca  if args.aug_viz else None, "PCA",  "PCA Component 1",  "PCA Component 2"),
    (latent_2d_umap, aug_2d_umap if args.aug_viz else None, "UMAP", "UMAP Component 1", "UMAP Component 2"),
]):
    # Top row: ground truth labels
    ax_gt = axes[0][col]
    ax_gt.set_title(f"2D {space_name} — Ground Truth Labels", fontsize=13, fontweight='bold')
    ax_gt.set_xlabel(xlabel)
    ax_gt.set_ylabel(ylabel)
    ax_gt.grid(True, alpha=0.3)
    for color in unique_colors:
        mask = colors_arr == color
        ax_gt.scatter(latent_2d[mask, 0], latent_2d[mask, 1],
                      c=color, alpha=0.6, label=color_label(color), s=30)
    if args.aug_viz and aug_2d is not None:
        ax_gt.scatter(aug_2d[:, 0], aug_2d[:, 1],
                      c='black', alpha=0.4, marker='x', s=25,
                      label=f'Augmented ({args.aug_strength})')
    legend_title = "Category" if MODE == 'multi' else "Terrain Type"
    ax_gt.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left')

    # Bottom row: K-Means cluster assignments (only when >1 class)
    if num_classes > 1:
        ax_cl = axes[1][col]
        ax_cl.set_title(f"2D {space_name} — K-Means Clusters (k={num_classes})", fontsize=13, fontweight='bold')
        ax_cl.set_xlabel(xlabel)
        ax_cl.set_ylabel(ylabel)
        ax_cl.grid(True, alpha=0.3)
        for k in range(num_classes):
            mask = cluster_ids == k
            matched_name = id_to_label[cluster_to_label[k]]
            ax_cl.scatter(latent_2d[mask, 0], latent_2d[mask, 1],
                          color=cluster_palette[k], alpha=0.6,
                          label=f"Cluster {k} → {matched_name}", s=30)
        if args.aug_viz and aug_2d is not None:
            ax_cl.scatter(aug_2d[:, 0], aug_2d[:, 1],
                          c='black', alpha=0.4, marker='x', s=25, label=f'Augmented ({args.aug_strength})')
        ax_cl.legend(title="Cluster (matched label)", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
_aug_tag     = "_aug" if args.aug_viz else ""
out_pca_umap = f"{_model_stem}_{_cache_suffix}_PCA_UMAP{_aug_tag}.png"
plt.savefig(out_pca_umap, dpi=300, bbox_inches='tight')
print(f"Saved visualization to: {out_pca_umap}")
plt.show()

# ============================================================================
# DISTANCE-TO-CENTER HISTOGRAM (--aug_viz only)
# Uses K-Means cluster centers as the reference centers (no SVDD here)
# Per-category: blue = training, red = augmented
# ============================================================================
if args.aug_viz and aug_latent_array is not None:
    print("\nComputing distance-to-nearest-cluster-center histograms...")

    def _dist_to_nearest_center(X):
        """Euclidean distance from each row of X to its nearest K-Means center."""
        diffs = X[:, None, :] - cluster_centers[None, :, :]   # (N, K, D)
        dists = np.linalg.norm(diffs, axis=-1)                 # (N, K)
        return dists.min(axis=1)                               # (N,)

    train_dists = _dist_to_nearest_center(latent_array)
    aug_dists   = _dist_to_nearest_center(aug_latent_array)

    # Per-category breakdown
    if MODE == 'multi':
        cats = list(category_folders.keys())
    else:
        cats = list(np.unique(colors_arr))

    n_cats = len(cats)
    fig_h, axes_h = plt.subplots(1, n_cats, figsize=(6 * n_cats, 5), sharey=False)
    if n_cats == 1:
        axes_h = [axes_h]

    all_train_d, all_aug_d = [], []

    for ax_h, cat in zip(axes_h, cats):
        if MODE == 'multi':
            cat_color = category_colors[cat]
            train_mask = colors_arr == cat_color
            aug_mask   = aug_colors_arr == cat_color
        else:
            train_mask = colors_arr == cat
            aug_mask   = aug_colors_arr == cat

        t_dists = train_dists[train_mask]
        a_dists = aug_dists[aug_mask]
        all_train_d.append(t_dists)
        all_aug_d.append(a_dists)

        combined_d = np.concatenate([t_dists, a_dists])
        bins = np.linspace(combined_d.min(), combined_d.max(), 40)

        ax_h.hist(t_dists, bins=bins, alpha=0.6, color='steelblue',
                  label=f'Train (n={len(t_dists)})', density=True)
        ax_h.hist(a_dists, bins=bins, alpha=0.6, color='tomato',
                  label=f'Augmented ({args.aug_strength}) (n={len(a_dists)})', density=True)
        ax_h.axvline(t_dists.mean(), color='blue',   linestyle='--', linewidth=1.5,
                     label=f'Train mean = {t_dists.mean():.2f}')
        ax_h.axvline(a_dists.mean(), color='red',    linestyle='--', linewidth=1.5,
                     label=f'Aug mean = {a_dists.mean():.2f}')
        ax_h.set_title(f"{cat}", fontsize=12, fontweight='bold')
        ax_h.set_xlabel("Distance to nearest K-Means center")
        ax_h.set_ylabel("Density")
        ax_h.legend(fontsize=8)

    plt.suptitle(
        f"Distance to Nearest Cluster Center  |  Augmentation: {args.aug_strength}",
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    out_hist = f"{_model_stem}_{_cache_suffix}_DistHist_{args.aug_strength}.png"
    plt.savefig(out_hist, dpi=300, bbox_inches='tight')
    print(f"Saved distance histogram to: {out_hist}")
    plt.show()

    # Overall summary
    all_t = np.concatenate(all_train_d)
    all_a = np.concatenate(all_aug_d)
    print(f"\nOverall distance stats (all categories):")
    print(f"  Train    — mean: {all_t.mean():.4f}  std: {all_t.std():.4f}  max: {all_t.max():.4f}")
    print(f"  Augmented— mean: {all_a.mean():.4f}  std: {all_a.std():.4f}  max: {all_a.max():.4f}")

# ============================================================================
# ANOMALY EVALUATION — DeployViz-style comprehensive evaluation
# Activated with --eval_anomaly.
# Multi mode : MVTec test/good (normal) vs test/<defect_type> per category.
#              Each defect subtype is kept separate for per-type AUROC.
# Single mode: training images as normal + --anomaly_dir as anomaly.
# Distance   : Euclidean distance to nearest K-Means cluster center.
# Metrics    : per-category AUROC/AP/F1_max + pooled z-scored AUROC + PR.
# ============================================================================
if args.eval_anomaly:

    def _dist_to_nearest_kmeans(X):
        diffs = X[:, None, :] - cluster_centers[None, :, :]
        return np.linalg.norm(diffs, axis=-1).min(axis=1)

    def _extract_features_for_eval(paths):
        vecs = []
        with torch.no_grad():
            for p in paths:
                img  = load_image(p).unsqueeze(0).to(device)
                feat = extract_dino_features(img)
                vecs.append(feat.cpu().numpy().flatten())
        return np.vstack(vecs) if vecs else np.empty((0, latent_array.shape[1]))

    # ------------------------------------------------------------------
    # Build flat test arrays (same structure as DeployViz)
    # ------------------------------------------------------------------
    all_paths_ev      = []
    all_category_ev   = []
    all_split_ev      = []
    all_is_anomaly_ev = []

    ANOMALY_MARKERS = ['X', '^', 'D', 's', 'P', '*', 'v', '<', '>']

    if MODE == 'multi':
        # Auto-discover anomaly subtypes per category
        cat_anomaly_dirs = {}
        for cat, train_folder_path in category_folders.items():
            cat_base  = os.path.dirname(os.path.dirname(train_folder_path))
            test_base = os.path.join(cat_base, 'test')
            normal_paths = get_image_paths(os.path.join(test_base, 'good'))
            all_paths_ev.extend(normal_paths)
            all_category_ev.extend([cat] * len(normal_paths))
            all_split_ev.extend(['normal'] * len(normal_paths))
            all_is_anomaly_ev.extend([False] * len(normal_paths))

            anom_dirs = {}
            if os.path.isdir(test_base):
                for defect in sorted(os.listdir(test_base)):
                    full = os.path.join(test_base, defect)
                    if defect != 'good' and os.path.isdir(full):
                        anom_paths = get_image_paths(full)
                        anom_dirs[defect] = full
                        all_paths_ev.extend(anom_paths)
                        all_category_ev.extend([cat] * len(anom_paths))
                        all_split_ev.extend([defect] * len(anom_paths))
                        all_is_anomaly_ev.extend([True] * len(anom_paths))
            cat_anomaly_dirs[cat] = anom_dirs

    else:  # single
        if not args.anomaly_dir:
            print("[eval_anomaly] Skipped: --anomaly_dir required in single mode.")
            args.eval_anomaly = False
        else:
            normal_paths = train_images
            anom_paths   = get_image_paths(args.anomaly_dir)
            all_paths_ev.extend(normal_paths)
            all_category_ev.extend(['dataset'] * len(normal_paths))
            all_split_ev.extend(['normal'] * len(normal_paths))
            all_is_anomaly_ev.extend([False] * len(normal_paths))
            all_paths_ev.extend(anom_paths)
            all_category_ev.extend(['dataset'] * len(anom_paths))
            all_split_ev.extend(['anomaly'] * len(anom_paths))
            all_is_anomaly_ev.extend([True] * len(anom_paths))
            cat_anomaly_dirs = {'dataset': {'anomaly': args.anomaly_dir}}

if args.eval_anomaly:
    all_category_ev   = np.array(all_category_ev)
    all_split_ev      = np.array(all_split_ev)
    all_is_anomaly_ev = np.array(all_is_anomaly_ev)

    _eval_cache_file = f"{_model_stem}_{_cache_suffix}_eval_feats_cache.npz"
    if os.path.exists(_eval_cache_file):
        print(f"\n[eval_anomaly] Loading cached test features from: {_eval_cache_file}")
        test_feats_ev = np.load(_eval_cache_file)['test_feats_ev']
        print(f"Loaded {len(test_feats_ev)} cached test features.")
    else:
        print(f"\n[eval_anomaly] Extracting features for {len(all_paths_ev)} test images...")
        test_feats_ev = _extract_features_for_eval(all_paths_ev)
        np.savez(_eval_cache_file, test_feats_ev=test_feats_ev)
        print(f"Saved test feature cache to: {_eval_cache_file}")

    test_dists_ev  = _dist_to_nearest_kmeans(test_feats_ev)   # [N_test]
    train_dists_ev = _dist_to_nearest_kmeans(latent_array)    # [N_train]

    # ------------------------------------------------------------------
    # Z-score normalize per category (for pooled cross-category metric)
    # ------------------------------------------------------------------
    eval_cats = list(dict.fromkeys(all_category_ev))   # preserve order, unique

    cat_train_dists_ev = {}
    cat_train_stats_ev = {}
    for cat in eval_cats:
        if MODE == 'multi':
            cat_color = category_colors.get(cat)
            cat_mask  = colors_arr == cat_color if cat_color else np.ones(len(latent_array), bool)
        else:
            cat_mask = np.ones(len(latent_array), bool)
        d = train_dists_ev[cat_mask] if cat_mask.sum() else train_dists_ev
        cat_train_dists_ev[cat] = d
        cat_train_stats_ev[cat] = {'mean': d.mean(), 'std': max(d.std(), 1e-8)}

    test_dists_norm_ev = np.empty_like(test_dists_ev)
    for cat in eval_cats:
        m = cat_train_stats_ev[cat]['mean']
        s = cat_train_stats_ev[cat]['std']
        mask = all_category_ev == cat
        test_dists_norm_ev[mask] = (test_dists_ev[mask] - m) / s

    # ------------------------------------------------------------------
    # Per-anomaly-type histogram grid (4 columns, training/normal/anomaly)
    # ------------------------------------------------------------------
    anom_entries_ev = []
    for cat in eval_cats:
        for split_name in np.unique(all_split_ev[all_category_ev == cat]):
            if split_name == 'normal':
                continue
            mask = (all_category_ev == cat) & (all_split_ev == split_name)
            if mask.sum():
                anom_entries_ev.append((cat, split_name, test_dists_ev[mask]))

    cat_normal_dists_ev = {}
    for cat in eval_cats:
        mask = (all_category_ev == cat) & (~all_is_anomaly_ev)
        if mask.sum():
            cat_normal_dists_ev[cat] = test_dists_ev[mask]

    _all_d_ev = np.concatenate([train_dists_ev, test_dists_ev])
    _x_max_ev = np.percentile(_all_d_ev, 99) * 1.1
    _bins_ev  = np.linspace(0, _x_max_ev, 40)

    def _norm_hist_ev(dists, bins):
        counts, edges = np.histogram(dists, bins=bins)
        norm = counts / counts.max() if counts.max() > 0 else counts.astype(float)
        return norm, edges

    N_COLS_EV = 4
    N_ROWS_EV = max(1, int(np.ceil(len(anom_entries_ev) / N_COLS_EV)))
    fig_ev, axes_ev = plt.subplots(N_ROWS_EV, N_COLS_EV,
                                   figsize=(5 * N_COLS_EV, 4 * N_ROWS_EV),
                                   sharey=True)
    fig_ev.suptitle(
        "Score Distributions per Anomaly Type\n(Training · Normal · Anomaly)",
        fontsize=14, fontweight='bold')
    axes_ev_flat = np.array(axes_ev).flatten()

    for i, (cat, anom_name, anom_d) in enumerate(anom_entries_ev):
        ax = axes_ev_flat[i]
        tr_d  = cat_train_dists_ev.get(cat, train_dists_ev)
        nor_d = cat_normal_dists_ev.get(cat, np.array([0.0]))

        tr_n,  _ = _norm_hist_ev(tr_d,    _bins_ev)
        nor_n, _ = _norm_hist_ev(nor_d,   _bins_ev)
        an_n,  _ = _norm_hist_ev(anom_d,  _bins_ev)

        ax.bar(_bins_ev[:-1], tr_n,  width=np.diff(_bins_ev), align='edge',
               color='gray', alpha=0.2, edgecolor='none', zorder=1)
        ax.step(np.append(_bins_ev[:-1], _bins_ev[-1]), np.append(tr_n, 0),
                color='gray', lw=1.2, where='post',
                label=f'Training (n={len(tr_d)})', zorder=2)

        ax.bar(_bins_ev[:-1], nor_n, width=np.diff(_bins_ev), align='edge',
               color='mediumseagreen', alpha=0.45, edgecolor='none', zorder=3)
        ax.step(np.append(_bins_ev[:-1], _bins_ev[-1]), np.append(nor_n, 0),
                color='mediumseagreen', lw=1.5, where='post',
                label=f'{cat} normal (n={len(nor_d)})', zorder=4)

        ax.bar(_bins_ev[:-1], an_n,  width=np.diff(_bins_ev), align='edge',
               color='tomato', alpha=0.55, edgecolor='none', zorder=5)
        ax.step(np.append(_bins_ev[:-1], _bins_ev[-1]), np.append(an_n, 0),
                color='tomato', lw=1.5, where='post',
                label=f'{anom_name} (n={len(anom_d)})', zorder=6)

        ax.set_title(f'{cat} — {anom_name}', fontsize=10, fontweight='bold')
        ax.set_xlabel("Distance to nearest K-Means center", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)

    for j in range(len(anom_entries_ev), len(axes_ev_flat)):
        axes_ev_flat[j].set_visible(False)

    plt.tight_layout()
    _out_dist_ev = f"{_model_stem}_{_cache_suffix}_AnomalyDistGrid.png"
    plt.savefig(_out_dist_ev, dpi=300, bbox_inches='tight')
    print(f"Saved: {_out_dist_ev}")
    plt.show()

    # ------------------------------------------------------------------
    # Pooled ROC + PR curves (z-scored distances)
    # ------------------------------------------------------------------
    y_true_ev  = all_is_anomaly_ev.astype(int)
    y_score_ev = test_dists_norm_ev

    fpr_ev, tpr_ev, thresh_ev = roc_curve(y_true_ev, y_score_ev)
    opt_thresh_ev = thresh_ev[np.argmax(tpr_ev - fpr_ev)]
    auroc_ev = roc_auc_score(y_true_ev, y_score_ev)
    auprc_ev = average_precision_score(y_true_ev, y_score_ev)
    prec_ev, rec_ev, _ = precision_recall_curve(y_true_ev, y_score_ev)
    f1_pooled_ev = float((2 * prec_ev * rec_ev / (prec_ev + rec_ev + 1e-8)).max())

    # Per-category AUROC / AP / F1_max
    per_cat_auroc_ev, per_cat_auprc_ev, per_cat_f1_ev = {}, {}, {}
    for cat in eval_cats:
        mask = all_category_ev == cat
        if mask.sum() == 0 or y_true_ev[mask].sum() == 0:
            continue
        per_cat_auroc_ev[cat] = roc_auc_score(y_true_ev[mask], test_dists_ev[mask])
        per_cat_auprc_ev[cat] = average_precision_score(y_true_ev[mask], test_dists_ev[mask])
        _p, _r, _ = precision_recall_curve(y_true_ev[mask], test_dists_ev[mask])
        per_cat_f1_ev[cat] = float((2 * _p * _r / (_p + _r + 1e-8)).max())

    mean_auroc_ev = float(np.mean(list(per_cat_auroc_ev.values()))) if per_cat_auroc_ev else float('nan')
    mean_auprc_ev = float(np.mean(list(per_cat_auprc_ev.values()))) if per_cat_auprc_ev else float('nan')
    mean_f1_ev    = float(np.mean(list(per_cat_f1_ev.values())))    if per_cat_f1_ev    else float('nan')

    fig_roc_ev, (ax_roc_ev, ax_pr_ev) = plt.subplots(1, 2, figsize=(12, 5))
    fig_roc_ev.suptitle("ROC & Precision-Recall Curves (z-scored distances)",
                        fontsize=13, fontweight='bold')

    ax_roc_ev.plot(fpr_ev, tpr_ev, color='steelblue', lw=2,
                   label=f'Pooled AUROC (z-scored) = {auroc_ev:.4f}')
    ax_roc_ev.axhline(mean_auroc_ev, color='darkorange', lw=1.5, ls='--',
                      label=f'Mean per-cat AUROC = {mean_auroc_ev:.4f}')
    ax_roc_ev.plot([0, 1], [0, 1], 'k--', lw=1)
    ax_roc_ev.set_xlabel("False Positive Rate"); ax_roc_ev.set_ylabel("True Positive Rate")
    ax_roc_ev.set_title("ROC Curve"); ax_roc_ev.legend(fontsize=9); ax_roc_ev.grid(True, alpha=0.3)

    ax_pr_ev.plot(rec_ev, prec_ev, color='tomato', lw=2,
                  label=f'Pooled AUPRC (z-scored) = {auprc_ev:.4f}')
    ax_pr_ev.axhline(mean_auprc_ev, color='darkorange', lw=1.5, ls='--',
                     label=f'Mean per-cat AUPRC = {mean_auprc_ev:.4f}')
    ax_pr_ev.set_xlabel("Recall"); ax_pr_ev.set_ylabel("Precision")
    ax_pr_ev.set_title("Precision-Recall Curve"); ax_pr_ev.legend(fontsize=9); ax_pr_ev.grid(True, alpha=0.3)

    plt.tight_layout()
    _out_roc_ev = f"{_model_stem}_{_cache_suffix}_AnomalyROC.png"
    plt.savefig(_out_roc_ev, dpi=300, bbox_inches='tight')
    print(f"Saved: {_out_roc_ev}")
    plt.show()

    # ------------------------------------------------------------------
    # Print summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATION — Overall")
    print(f"  Mean AU-ROC  (avg of per-cat)  : {mean_auroc_ev:.4f}  ← primary metric")
    print(f"  Mean AP      (avg of per-cat)  : {mean_auprc_ev:.4f}")
    print(f"  Mean F1_max  (avg of per-cat)  : {mean_f1_ev:.4f}")
    print(f"  Pooled AU-ROC (z-scored)       : {auroc_ev:.4f}")
    print(f"  Pooled AP     (z-scored)       : {auprc_ev:.4f}")
    print(f"  Pooled F1_max (z-scored)       : {f1_pooled_ev:.4f}")

    print("\nPer-category AU-ROC / AP / F1_max:")
    for cat in eval_cats:
        if cat not in per_cat_auroc_ev:
            continue
        print(f"  {cat:<12}  AU-ROC={per_cat_auroc_ev[cat]:.4f}  "
              f"AP={per_cat_auprc_ev[cat]:.4f}  F1_max={per_cat_f1_ev[cat]:.4f}")

    print("\nPer-anomaly-type AUROC:")
    for cat in eval_cats:
        for split_name in np.unique(all_split_ev[all_category_ev == cat]):
            if split_name == 'normal':
                continue
            mask = (all_category_ev == cat) & \
                   ((all_split_ev == split_name) | (~all_is_anomaly_ev & (all_category_ev == cat)))
            if mask.sum() == 0 or y_true_ev[mask].sum() == 0:
                continue
            a = roc_auc_score(y_true_ev[mask], test_dists_ev[mask])
            print(f"  {cat}/{split_name:<20}  AUROC={a:.4f}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Per-cluster evaluation (only when --K overrides natural n_classes)
    # For each cluster k, score = d(x, center_k) — shows which cluster
    # best separates normal from anomaly independently.
    # ------------------------------------------------------------------
    if args.K is not None and num_classes > _n_true_classes:
        print(f"\n{'='*60}")
        print(f"PER-CLUSTER EVALUATION (K={num_classes})")
        print(f"  Each cluster shows only its assigned samples.")
        print(f"{'='*60}")

        # Assign each test image to its nearest cluster center
        test_cluster_assign = np.argmin(
            np.linalg.norm(test_feats_ev[:, None, :] - cluster_centers[None, :, :], axis=-1),
            axis=1
        )   # [N_test]  — values in 0..K-1

        # d(x, center_k) for every test image and every k
        test_dists_per_cluster = np.linalg.norm(
            test_feats_ev[:, None, :] - cluster_centers[None, :, :], axis=-1
        )   # [N_test, K]

        N_COLS_CL = min(num_classes, 4)
        N_ROWS_CL = int(np.ceil(num_classes / N_COLS_CL))
        fig_cl, axes_cl = plt.subplots(N_ROWS_CL, N_COLS_CL,
                                       figsize=(5 * N_COLS_CL, 4 * N_ROWS_CL),
                                       squeeze=False)
        fig_cl.suptitle(f"Per-Cluster Score Distributions (K={num_classes})\n"
                        "Training assigned · Normal assigned · Anomaly by type",
                        fontsize=13, fontweight='bold')
        axes_cl_flat = axes_cl.flatten()

        def _nh(d, b):
            c, _ = np.histogram(d, bins=b)
            return c / c.max() if c.max() > 0 else c.astype(float)

        for k in range(num_classes):
            ax = axes_cl_flat[k]

            # Only samples assigned to cluster k
            train_mask_k = cluster_ids == k
            test_norm_k  = (~all_is_anomaly_ev) & (test_cluster_assign == k)
            test_anom_k  =  all_is_anomaly_ev   & (test_cluster_assign == k)

            tr_d  = test_dists_per_cluster[train_mask_k[: len(test_dists_per_cluster)], k] \
                    if False else \
                    np.linalg.norm(latent_array[train_mask_k] - cluster_centers[k], axis=-1)
            nor_d = test_dists_per_cluster[test_norm_k, k]
            an_d  = test_dists_per_cluster[test_anom_k, k]

            if len(tr_d) == 0 and len(nor_d) == 0 and len(an_d) == 0:
                axes_cl_flat[k].set_visible(False)
                continue

            _all_d_cl = np.concatenate([d for d in [tr_d, nor_d, an_d] if len(d)])
            _x_max_cl = np.percentile(_all_d_cl, 99) * 1.1
            _bins_cl  = np.linspace(0, _x_max_cl, 40)

            if len(tr_d):
                ax.bar(_bins_cl[:-1], _nh(tr_d, _bins_cl), width=np.diff(_bins_cl),
                       align='edge', color='gray', alpha=0.2, edgecolor='none')
                ax.step(np.append(_bins_cl[:-1], _bins_cl[-1]),
                        np.append(_nh(tr_d, _bins_cl), 0),
                        color='gray', lw=1.2, where='post', label=f'Train (n={len(tr_d)})')

            if len(nor_d):
                ax.bar(_bins_cl[:-1], _nh(nor_d, _bins_cl), width=np.diff(_bins_cl),
                       align='edge', color='mediumseagreen', alpha=0.45, edgecolor='none')
                ax.step(np.append(_bins_cl[:-1], _bins_cl[-1]),
                        np.append(_nh(nor_d, _bins_cl), 0),
                        color='mediumseagreen', lw=1.5, where='post', label=f'Normal (n={len(nor_d)})')

            # Per-anomaly-type breakdown within this cluster
            ANOM_COLORS = ['tomato','steelblue','darkorange','mediumpurple',
                           'saddlebrown','deeppink','teal','gold','crimson','olive']
            anom_types_k = np.unique(all_split_ev[test_anom_k])
            for t_idx, atype in enumerate(anom_types_k):
                mask_t = test_anom_k & (all_split_ev == atype)
                d_t = test_dists_per_cluster[mask_t, k]
                if len(d_t) == 0:
                    continue
                col = ANOM_COLORS[t_idx % len(ANOM_COLORS)]
                ax.bar(_bins_cl[:-1], _nh(d_t, _bins_cl), width=np.diff(_bins_cl),
                       align='edge', color=col, alpha=0.45, edgecolor='none')
                ax.step(np.append(_bins_cl[:-1], _bins_cl[-1]),
                        np.append(_nh(d_t, _bins_cl), 0),
                        color=col, lw=1.5, where='post', label=f'{atype} (n={len(d_t)})')

            # AUROC only if this cluster has both normal and anomaly test samples
            y_k = all_is_anomaly_ev[test_cluster_assign == k].astype(int)
            s_k = test_dists_per_cluster[test_cluster_assign == k, k]
            if y_k.sum() > 0 and (1 - y_k).sum() > 0:
                auroc_k = roc_auc_score(y_k, s_k)
                auprc_k = average_precision_score(y_k, s_k)
                ax.set_title(f'Cluster {k}  (train={train_mask_k.sum()})  '
                             f'AUROC={auroc_k:.3f}  AP={auprc_k:.3f}',
                             fontsize=9, fontweight='bold')
                print(f"  Cluster {k}:  train={train_mask_k.sum()}  "
                      f"normal={test_norm_k.sum()}  anomaly={test_anom_k.sum()}  "
                      f"AUROC={auroc_k:.4f}  AP={auprc_k:.4f}")
            else:
                ax.set_title(f'Cluster {k}  (train={train_mask_k.sum()}, '
                             f'normal={test_norm_k.sum()}, anomaly={test_anom_k.sum()})',
                             fontsize=9, fontweight='bold')
                print(f"  Cluster {k}:  train={train_mask_k.sum()}  "
                      f"normal={test_norm_k.sum()}  anomaly={test_anom_k.sum()}  "
                      f"AUROC=N/A (missing normal or anomaly samples)")

            ax.set_xlabel("Distance to center k", fontsize=8)
            ax.set_ylabel("Density", fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=7, loc='upper right')
            ax.grid(True, alpha=0.3)

        for j in range(num_classes, len(axes_cl_flat)):
            axes_cl_flat[j].set_visible(False)

        plt.tight_layout()
        _out_cl = f"{_model_stem}_{_cache_suffix}_PerClusterEval.png"
        plt.savefig(_out_cl, dpi=300, bbox_inches='tight')
        print(f"Saved: {_out_cl}")
        plt.show()

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*60)
print(f"Feature dimension:       {latent_array.shape[1]}")
print(f"Training samples:        {len(train_images)}")
print(f"Terrain classes (k):     {num_classes}")
print(f"PCA variance explained:  {sum(pca.explained_variance_ratio_):.2%}")
if num_classes > 1:
    print(f"Clustering accuracy:     {accuracy:.2%}")
    print(f"ARI:                     {ari:.4f}")
    print(f"NMI:                     {nmi:.4f}")
    print(f"Silhouette score:        {sil_global:.4f}")
else:
    print("Clustering metrics:      N/A (single category)")
if args.aug_viz and aug_latent_array is not None:
    print(f"Augmented samples:       {len(aug_latent_array)}")
    print(f"Aug strength:            {args.aug_strength}")
print("="*60)
