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
parser.add_argument('--eval_anomaly', action='store_true',
                    help='Compute normal vs anomaly distance histograms and ROC/PR metrics per category.')
parser.add_argument('--anomaly_dir',  type=str, default=None,
                    help='[single mode] Folder of anomaly images for --eval_anomaly.')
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
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(device).eval()
print("DINOv2 model loaded successfully!")

# ============================================================================
# TRANSFORMS FOR DINOV2
# ============================================================================
IMG_SIZE = 224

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

# ---- Strong augmentation (PIL-stage + tensor-stage) ------------------------
_spatial_aug_strong = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=180, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0), ratio=(0.75, 1.33),
                                  interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.6, hue=0.2),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=11, sigma=(0.5, 5.0))], p=0.5),
    transforms.RandomGrayscale(p=0.3),
    transforms.RandomSolarize(threshold=128, p=0.3),
    transforms.RandomPosterize(bits=2, p=0.3),
])
_tensor_aug_strong = transforms.RandomApply(
    [transforms.RandomErasing(p=1.0, scale=(0.1, 0.4), ratio=(0.3, 3.0), value=0)], p=0.5
)

def _apply_aug(path):
    """Open an image, apply augmentation, return DINOv2 input tensor (1, C, H, W)."""
    img = Image.open(path).convert('RGB')
    if args.aug_strength == 'mild':
        img = _spatial_aug_mild(img)
        x   = dino_transform(img)
    else:
        img = _spatial_aug_strong(img)
        x   = dino_transform(img)
        x   = _tensor_aug_strong(x)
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
            aug_img = aug_img.resize((IMG_SIZE, IMG_SIZE))
        else:
            aug_img = _spatial_aug_strong(aug_img)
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
    latent_array = cache['latent_array']
    colors_arr = cache['colors_arr']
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
num_classes = len(unique_colors)

# Map string labels to integer IDs
label_to_id = {c: i for i, c in enumerate(unique_colors)}
true_labels = np.array([label_to_id[c] for c in colors_arr])

# K-Means with k = number of unique terrain types
kmeans = KMeans(n_clusters=num_classes, random_state=42, n_init=10)
cluster_ids = kmeans.fit_predict(latent_array)
cluster_centers = kmeans.cluster_centers_   # shape (num_classes, D)

id_to_label      = {v: k for k, v in label_to_id.items()}
cluster_palette  = plt.cm.tab10(np.linspace(0, 1, max(num_classes, 2)))

if num_classes > 1:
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

    sil_sample_size = min(5000, len(latent_array))
    rng     = np.random.default_rng(42)
    sil_idx = rng.choice(len(latent_array), size=sil_sample_size, replace=False)
    sil_global  = silhouette_score(latent_array[sil_idx], cluster_ids[sil_idx])
    sil_samples = silhouette_samples(latent_array[sil_idx], cluster_ids[sil_idx])
    sil_per_cluster = {
        k: sil_samples[cluster_ids[sil_idx] == k].mean()
        for k in range(num_classes)
    }

    print(f"\nClustering Accuracy (Hungarian): {accuracy:.2%}")
    print(f"Adjusted Rand Index (ARI):       {ari:.4f}  (1.0 = perfect, 0 = random)")
    print(f"Normalized Mutual Info (NMI):    {nmi:.4f}  (1.0 = perfect, 0 = no info)")
    print(f"Silhouette Score (global):       {sil_global:.4f}  (1.0 = dense+separated, 0 = overlapping, -1 = wrong)")
    print("\nPer-cluster silhouette:")
    for k in range(num_classes):
        print(f"  Cluster {k} ({id_to_label[cluster_to_label[k]]:<10}): {sil_per_cluster[k]:.4f}")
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
        ytick_labels.append(f"C{k} ({id_to_label[cluster_to_label[k]]})")
        y_lower = y_upper + 5
    ax_sil.set_yticks(yticks); ax_sil.set_yticklabels(ytick_labels)
    ax_sil.legend()
    plt.tight_layout()
    _out_sil = f"{_model_stem}_{_cache_suffix}_Silhouette.png"
    plt.savefig(_out_sil, dpi=300, bbox_inches='tight')
    print(f"Saved silhouette plot to: {_out_sil}")
    plt.show()

else:
    # Single category — clustering metrics are undefined
    cluster_to_label = {0: 0}
    predicted_labels = cluster_ids.copy()
    accuracy = ari = nmi = sil_global = float('nan')
    print("\n[Single category] Clustering metrics skipped (requires ≥2 classes).")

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
# ANOMALY EVALUATION — Normal vs Anomaly distance histograms + ROC/PR metrics
# Activated with --eval_anomaly.
# Multi mode: uses MVTec test/good (normal) vs test/<defect> (anomaly) per category.
# Single mode: uses training images as normal + --anomaly_dir as anomaly.
# Distance metric: Euclidean distance to nearest K-Means cluster center.
# ============================================================================
if args.eval_anomaly:
    # --- Build per-category {normal: [...], anomaly: [...]} path dicts ---
    if MODE == 'multi':
        cat_test_data = {}
        for cat, train_folder_path in category_folders.items():
            cat_base     = os.path.dirname(os.path.dirname(train_folder_path))  # .../bottle
            test_base    = os.path.join(cat_base, 'test')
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
                    'normal':  train_images,
                    'anomaly': get_image_paths(args.anomaly_dir),
                }
            }

    if cat_test_data:
        def _extract_features_for_eval(paths):
            vecs = []
            with torch.no_grad():
                for p in paths:
                    img  = load_image(p).unsqueeze(0).to(device)
                    feat = extract_dino_features(img)
                    vecs.append(feat.cpu().numpy().flatten())
            return np.vstack(vecs) if vecs else np.empty((0, latent_array.shape[1]))

        def _dist_to_nearest_kmeans(X):
            diffs = X[:, None, :] - cluster_centers[None, :, :]
            return np.linalg.norm(diffs, axis=-1).min(axis=1)

        cats    = list(cat_test_data.keys())
        n_cats  = len(cats)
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

            norm_feats = _extract_features_for_eval(norm_paths)
            anom_feats = _extract_features_for_eval(anom_paths)

            if len(norm_feats) == 0 or len(anom_feats) == 0:
                print(f"  [eval_anomaly] Skipping {cat}: empty split.")
                axes_ae[i, 0].set_visible(False)
                axes_ae[i, 1].set_visible(False)
                continue

            norm_dists = _dist_to_nearest_kmeans(norm_feats)
            anom_dists = _dist_to_nearest_kmeans(anom_feats)

            scores = np.concatenate([norm_dists, anom_dists])
            labels = np.concatenate([
                np.zeros(len(norm_dists)),
                np.ones(len(anom_dists))
            ])

            roc_auc    = roc_auc_score(labels, scores)
            pr_auc     = average_precision_score(labels, scores)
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

            # ---- Distance histogram ----
            ax_h  = axes_ae[i, 0]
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
            ax_h.set_xlabel("Distance to nearest K-Means center")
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
        _out_ae = f"{_model_stem}_{_cache_suffix}_AnomalyEval.png"
        plt.savefig(_out_ae, dpi=300, bbox_inches='tight')
        print(f"\nSaved: {_out_ae}")
        plt.show()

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
