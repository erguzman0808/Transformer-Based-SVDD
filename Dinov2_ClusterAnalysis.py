"""
Dinov2_ClusterAnalysis.py
─────────────────────────
Run a single KMeans with K clusters on ALL MVTec training images.

At K=15  → roughly one cluster per category (global separation).
At K>15  → categories with internal variation (rotation, color, angle)
            start splitting into multiple clusters (local sub-groups).

Key question answered: "As I increase K, which categories gain local clusters?"

Usage examples
──────────────
# Sweep K from 15 to 60 and see cluster purity evolve
python Dinov2_ClusterAnalysis.py --K 30

# Try multiple K values in one run (produces one figure set per K)
python Dinov2_ClusterAnalysis.py --K 15 30 45 60

# Subset of categories
python Dinov2_ClusterAnalysis.py --K 30 --category bottle pill wood hazelnut

# Use PCA instead of UMAP for the 2-D plot (faster)
python Dinov2_ClusterAnalysis.py --K 30 --dim_reduce pca
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from torchvision import transforms
import umap.umap_ as umap

# ============================================================================
# ARGUMENTS
# ============================================================================
parser = argparse.ArgumentParser(
    description='Single-K cluster analysis of DINOv2 MVTec latent space.')
parser.add_argument('--K',          type=int, nargs='+', default=[15],
                    help='One or more K values to evaluate (e.g. --K 15 30 45). Default: 15.')
parser.add_argument('--category',   type=str, nargs='+', default=None,
                    help='Subset of MVTec categories (default: all).')
parser.add_argument('--dim_reduce', type=str, default='umap', choices=['pca', 'umap'],
                    help='2-D embedding method for scatter plot (default: umap).')
parser.add_argument('--no_cache',   action='store_true',
                    help='Force re-extraction of DINOv2 features (ignore cache).')
parser.add_argument('--save_dir',   type=str, default='cluster_analysis',
                    help='Output directory for figures (default: cluster_analysis/).')
args = parser.parse_args()

os.makedirs(args.save_dir, exist_ok=True)

# ============================================================================
# DEVICE & MODEL
# ============================================================================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.set_float32_matmul_precision("high")
print(f"Using device: {device}")

print("Loading DINOv2 model...")
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(device).eval()
print("DINOv2 model loaded.")

IMG_SIZE = 518
dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# ============================================================================
# DATA PATHS
# ============================================================================
_CLUSTER_BASE = '/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images'
_LOCAL_BASE   = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images'
_DATA_BASE    = _CLUSTER_BASE if os.path.isdir(_CLUSTER_BASE) else _LOCAL_BASE
_mvtec_base   = os.path.join(_DATA_BASE, 'mvtec_anomaly_detection')

_ALL_CATS = sorted([
    d for d in os.listdir(_mvtec_base)
    if os.path.isdir(os.path.join(_mvtec_base, d, 'train', 'good'))
]) if os.path.isdir(_mvtec_base) else []

selected_cats = args.category if args.category else _ALL_CATS
_unknown = [c for c in selected_cats if c not in _ALL_CATS]
if _unknown:
    raise ValueError(f"Unknown categories: {_unknown}. Available: {_ALL_CATS}")

print(f"\nCategories ({len(selected_cats)}): {selected_cats}")

_PALETTE = [
    'royalblue', 'tomato', 'forestgreen', 'darkorange', 'mediumpurple',
    'deepskyblue', 'crimson', 'limegreen', 'gold', 'saddlebrown',
    'hotpink', 'teal', 'navy', 'olive', 'darkviolet',
]
cat_color = {cat: _PALETTE[i % len(_PALETTE)] for i, cat in enumerate(selected_cats)}

# ============================================================================
# HELPERS
# ============================================================================
def get_image_paths(folder, extensions=(".png", ".jpg", ".jpeg")):
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(extensions):
                paths.append(os.path.join(root, f))
    return sorted(paths)

def extract_features(paths):
    vecs = []
    with torch.inference_mode():
        for i, p in enumerate(paths):
            if i % 20 == 0:
                print(f"  [{i+1}/{len(paths)}] {os.path.basename(p)}")
            img = Image.open(p).convert('RGB')
            t   = dino_transform(img).unsqueeze(0).to(device)
            out = dino_model.forward_features(t)
            vecs.append(out["x_norm_clstoken"].cpu().numpy().flatten())
    return np.vstack(vecs)

def reduce_2d(X, method='umap', seed=42):
    if method == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
        return reducer.fit_transform(X)
    pca = PCA(n_components=2, random_state=seed)
    return pca.fit_transform(X)

def cluster_purity(cluster_ids, cat_ids, K):
    """purity[k] = fraction from dominant category; dominant[k] = that category index."""
    n_cats   = len(selected_cats)
    purity   = np.zeros(K)
    dominant = np.zeros(K, dtype=int)
    for k in range(K):
        mask = cluster_ids == k
        if mask.sum() == 0:
            continue
        counts      = np.bincount(cat_ids[mask], minlength=n_cats)
        dominant[k] = counts.argmax()
        purity[k]   = counts.max() / mask.sum()
    return purity, dominant

# ============================================================================
# LOAD / EXTRACT FEATURES  (cached per category selection)
# ============================================================================
_suffix    = '_'.join(selected_cats) if args.category else 'all'
cache_file = f'DINOv2_cluster_analysis_{_suffix}.npz'

all_paths  = []
all_labels = []
for cat in selected_cats:
    folder = os.path.join(_mvtec_base, cat, 'train', 'good')
    paths  = get_image_paths(folder)
    all_paths.extend(paths)
    all_labels.extend([cat] * len(paths))
    print(f"  {cat}: {len(paths)} images")

all_labels    = np.array(all_labels)
cat_ids_all   = np.array([selected_cats.index(c) for c in all_labels])
print(f"\nTotal training images: {len(all_paths)}")

if not args.no_cache and os.path.exists(cache_file):
    print(f"\nLoading cached features: {cache_file}")
    feats = np.load(cache_file, allow_pickle=True)['feats']
    print(f"Loaded {len(feats)} vectors (dim={feats.shape[1]}).")
else:
    print("\nExtracting DINOv2 features...")
    feats = extract_features(all_paths)
    np.savez(cache_file, feats=feats)
    print(f"Saved cache: {cache_file}")

print(f"Feature matrix: {feats.shape}")

# ============================================================================
# 2-D EMBEDDING  (computed once, reused for all K values)
# ============================================================================
print(f"\nComputing {args.dim_reduce.upper()} 2-D embedding (this may take a minute)...")
embed2d = reduce_2d(feats, method=args.dim_reduce)
print("Embedding done.")

# ============================================================================
# CLUSTER ANALYSIS — loop over each requested K
# ============================================================================
sil_sample_n = min(5000, len(feats))
sil_rng      = np.random.default_rng(42)
sil_idx      = sil_rng.choice(len(feats), size=sil_sample_n, replace=False)

for K in args.K:
    print(f"\n{'='*65}")
    print(f"  K = {K}")
    print(f"{'='*65}")

    km         = KMeans(n_clusters=K, random_state=42, n_init=10)
    cluster_ids = km.fit_predict(feats)

    sil = silhouette_score(feats[sil_idx], cluster_ids[sil_idx])
    print(f"  Silhouette score: {sil:.4f}")

    # ── Per-cluster purity & dominant category ────────────────────────────
    purity, dominant = cluster_purity(cluster_ids, cat_ids_all, K)

    # ── Per-category: how many clusters does it occupy? ───────────────────
    #    A category "owns" a cluster if it is the dominant category there.
    #    We also count how many clusters each category appears in at all.
    cat_cluster_counts = np.zeros(len(selected_cats), dtype=int)   # clusters owned
    cat_cluster_spans  = np.zeros(len(selected_cats), dtype=int)   # clusters appeared in
    cat_cluster_map    = {cat: [] for cat in selected_cats}        # which cluster IDs

    for k in range(K):
        dom_cat = selected_cats[dominant[k]]
        cat_cluster_counts[dominant[k]] += 1
        cat_cluster_map[dom_cat].append(k)

    for i, cat in enumerate(selected_cats):
        mask = cat_ids_all == i
        cat_cluster_spans[i] = len(np.unique(cluster_ids[mask]))

    # ── Category cluster count matrix  (rows=category, cols=cluster) ─────
    comp_matrix = np.zeros((len(selected_cats), K), dtype=int)
    for k in range(K):
        mask = cluster_ids == k
        counts = np.bincount(cat_ids_all[mask], minlength=len(selected_cats))
        comp_matrix[:, k] = counts

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n  {'Category':<22} {'N':>5} {'Clusters owned':>15} {'Clusters spanned':>17} {'Cluster IDs owned'}")
    print(f"  {'-'*22} {'-'*5} {'-'*15} {'-'*17} {'-'*20}")
    for i, cat in enumerate(selected_cats):
        n      = (cat_ids_all == i).sum()
        owned  = cat_cluster_counts[i]
        spanned = cat_cluster_spans[i]
        ids    = str(sorted(cat_cluster_map[cat]))
        print(f"  {cat:<22} {n:>5} {owned:>15} {spanned:>17}   {ids}")

    print(f"\n  Pure clusters  (purity ≥ 0.9): {(purity >= 0.9).sum()} / {K}")
    print(f"  Mixed clusters (purity < 0.5): {(purity < 0.5).sum()} / {K}")

    # ══════════════════════════════════════════════════════════════════════
    # FIGURE 1: 2-D scatter  (left = category colors, right = cluster colors)
    # ══════════════════════════════════════════════════════════════════════
    cmap_k   = plt.cm.tab20 if K <= 20 else plt.cm.hsv
    k_colors = cmap_k(np.linspace(0, 1, K))

    fig1, axes1 = plt.subplots(1, 2, figsize=(20, 8))
    fig1.suptitle(f"DINOv2 Latent Space — K={K}  ({args.dim_reduce.upper()}, sil={sil:.3f})",
                  fontsize=14, fontweight='bold')

    # Left: category ground truth
    ax = axes1[0]
    ax.set_title("MVTec Categories (ground truth)", fontsize=11)
    for cat in selected_cats:
        mask = all_labels == cat
        ax.scatter(embed2d[mask, 0], embed2d[mask, 1],
                   c=cat_color[cat], alpha=0.5, s=15, label=cat)
    ax.set_xlabel(f"{args.dim_reduce.upper()} 1"); ax.set_ylabel(f"{args.dim_reduce.upper()} 2")
    ax.legend(title="Category", bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, markerscale=2)
    ax.grid(True, alpha=0.2)

    # Right: KMeans cluster assignment
    ax = axes1[1]
    ax.set_title(f"KMeans Clusters  (K={K})", fontsize=11)
    for k in range(K):
        mask = cluster_ids == k
        dom  = selected_cats[dominant[k]]
        pur  = purity[k]
        # label only clusters with at least 1% of data to keep legend readable
        lbl  = f"C{k} → {dom[:6]} ({pur:.0%})" if mask.sum() / len(feats) >= 0.01 else None
        ax.scatter(embed2d[mask, 0], embed2d[mask, 1],
                   color=k_colors[k], alpha=0.5, s=15, label=lbl)
    ax.set_xlabel(f"{args.dim_reduce.upper()} 1"); ax.set_ylabel(f"{args.dim_reduce.upper()} 2")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, title="Cluster → dominant cat",
              bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=6, markerscale=2)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out = os.path.join(args.save_dir, f"K{K:03d}_01_Scatter_{args.dim_reduce}.png")
    plt.savefig(out, dpi=200, bbox_inches='tight')
    print(f"\n  Saved: {out}")
    plt.show()

    # ══════════════════════════════════════════════════════════════════════
    # FIGURE 2: Heatmap — % of each category's images per cluster
    #           Rows = categories, Cols = clusters
    #           This directly shows "local cluster splitting" per category
    # ══════════════════════════════════════════════════════════════════════
    cat_totals = comp_matrix.sum(axis=1, keepdims=True).clip(min=1)
    pct_matrix = comp_matrix / cat_totals * 100   # % of each category in each cluster

    fig2_w = max(14, K * 0.45)
    fig2_h = max(5,  len(selected_cats) * 0.55)
    fig2, ax2 = plt.subplots(figsize=(fig2_w, fig2_h))
    ax2.set_title(
        f"Category Distribution Across Clusters  (K={K})\n"
        f"Each row sums to 100 % — columns that split a row reveal local sub-groups",
        fontsize=11, fontweight='bold')

    im = ax2.imshow(pct_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
    ax2.set_yticks(range(len(selected_cats)))
    ax2.set_yticklabels(selected_cats, fontsize=8)
    ax2.set_xticks(range(K))
    ax2.set_xticklabels([f"C{k}" for k in range(K)], fontsize=7, rotation=90)
    ax2.set_xlabel("Cluster ID"); ax2.set_ylabel("Category")
    plt.colorbar(im, ax=ax2, label="% of category images in cluster", shrink=0.8)

    # Annotate cells with values ≥ 5 %
    for i in range(len(selected_cats)):
        for k in range(K):
            v = pct_matrix[i, k]
            if v >= 5:
                ax2.text(k, i, f"{v:.0f}", ha='center', va='center', fontsize=6,
                         color='white' if v > 60 else 'black')

    plt.tight_layout()
    out2 = os.path.join(args.save_dir, f"K{K:03d}_02_CategoryHeatmap.png")
    plt.savefig(out2, dpi=200, bbox_inches='tight')
    print(f"  Saved: {out2}")
    plt.show()

    # ══════════════════════════════════════════════════════════════════════
    # FIGURE 3: Bar chart — clusters owned per category
    #           The higher the bar above K/n_cats, the more local structure
    # ══════════════════════════════════════════════════════════════════════
    n_cats     = len(selected_cats)
    baseline   = K / n_cats   # expected clusters per category if uniform

    fig3, ax3 = plt.subplots(figsize=(max(10, n_cats * 0.75), 5))
    ax3.set_title(
        f"Clusters Owned per Category  (K={K})\n"
        f"Dashed line = uniform baseline ({baseline:.1f} clusters/category)",
        fontsize=11, fontweight='bold')

    bars = ax3.bar(
        range(n_cats),
        cat_cluster_counts,
        color=[cat_color[c] for c in selected_cats],
        edgecolor='k', linewidth=0.5)
    ax3.axhline(baseline, color='black', linestyle='--', linewidth=1.2,
                label=f"Uniform baseline ({baseline:.1f})")

    ax3.set_xticks(range(n_cats))
    ax3.set_xticklabels(selected_cats, rotation=45, ha='right', fontsize=8)
    ax3.set_ylabel("Number of clusters owned (dominant category)")
    ax3.set_ylim(0, max(cat_cluster_counts.max() + 1, int(baseline) + 2))
    ax3.legend(fontsize=9)
    ax3.grid(True, axis='y', alpha=0.3)

    for bar, cnt in zip(bars, cat_cluster_counts):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                 str(cnt), ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout()
    out3 = os.path.join(args.save_dir, f"K{K:03d}_03_ClustersPerCategory.png")
    plt.savefig(out3, dpi=200, bbox_inches='tight')
    print(f"  Saved: {out3}")
    plt.show()

    # ══════════════════════════════════════════════════════════════════════
    # FIGURE 4: Per-category zoom — show only that category's points,
    #           colored by which global cluster they fell into
    #           This reveals rotation / color / angle sub-groups visually
    # ══════════════════════════════════════════════════════════════════════
    n_cols  = min(4, n_cats)
    n_rows  = (n_cats + n_cols - 1) // n_cols
    fig4, axes4 = plt.subplots(n_rows, n_cols,
                                figsize=(5 * n_cols, 4 * n_rows),
                                squeeze=False)
    fig4.suptitle(
        f"Per-Category Local Clusters  (K={K})\n"
        f"Points colored by their global cluster assignment",
        fontsize=13, fontweight='bold')

    for idx, cat in enumerate(selected_cats):
        ax  = axes4[idx // n_cols][idx % n_cols]
        mask = all_labels == cat
        emb  = embed2d[mask]
        cids = cluster_ids[mask]
        uniq = np.unique(cids)

        # Each unique cluster this category participates in gets a distinct color
        local_cmap = plt.cm.Set1(np.linspace(0, 1, max(len(uniq), 2)))
        for j, k in enumerate(uniq):
            smask = cids == k
            frac  = smask.sum() / mask.sum()
            ax.scatter(emb[smask, 0], emb[smask, 1],
                       color=local_cmap[j], alpha=0.7, s=18,
                       label=f"C{k} ({frac:.0%})")

        n_owned   = cat_cluster_counts[selected_cats.index(cat)]
        n_spanned = cat_cluster_spans[selected_cats.index(cat)]
        ax.set_title(f"{cat}  |  owned={n_owned}  spanned={n_spanned}",
                     fontsize=8, fontweight='bold')
        ax.set_xlabel(f"{args.dim_reduce.upper()} 1", fontsize=7)
        ax.set_ylabel(f"{args.dim_reduce.upper()} 2", fontsize=7)
        ax.legend(fontsize=6, markerscale=1.5, loc='best', title="Global cluster")
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=6)

    for idx in range(n_cats, n_rows * n_cols):
        axes4[idx // n_cols][idx % n_cols].set_visible(False)

    plt.tight_layout()
    out4 = os.path.join(args.save_dir, f"K{K:03d}_04_PerCategoryLocalClusters_{args.dim_reduce}.png")
    plt.savefig(out4, dpi=200, bbox_inches='tight')
    print(f"  Saved: {out4}")
    plt.show()

print(f"\nAll outputs saved to: {args.save_dir}/")
print("Done.")
