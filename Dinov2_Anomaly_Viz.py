import argparse
import torch
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
import umap.umap_ as umap
import os

parser = argparse.ArgumentParser()
parser.add_argument('--category', type=str, default=None,
                    choices=['bottle', 'screw', 'wood'],
                    help='Run on a single category only. Omit to run all three.')
args = parser.parse_args()
_CATEGORY_FILTER = args.category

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
# TRANSFORMS
# ============================================================================
dino_transform = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

def load_image(image_path):
    return dino_transform(Image.open(image_path).convert('RGB'))

def extract_dino_features(image_tensor):
    with torch.inference_mode():
        feats = dino_model.forward_features(image_tensor)
        return feats["x_norm_clstoken"]

def get_image_paths(folder_path, extensions=(".png", ".jpg", ".jpeg")):
    paths = []
    for root, _, files in os.walk(folder_path):
        for f in files:
            if f.lower().endswith(extensions):
                paths.append(os.path.join(root, f))
    return sorted(paths)

# ============================================================================
# DATASET CONFIG
#   One entry per category. Color = category identity.
#   Normal data uses a filled circle; anomalies each get a distinct marker.
#   Color shade: normal = darker, anomalies = same hue, slightly lighter.
# ============================================================================
_base = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/mvtec_anomaly_detection'

# Structure: { category: { 'color': ..., 'normal': path, 'anomalies': {name: path} } }
categories = {
    'bottle': {
        'color': 'royalblue',
        'normal': f'{_base}/bottle/train/good',
        'anomalies': {
            'broken_large':  f'{_base}/bottle/test/broken_large',
            'broken_small':  f'{_base}/bottle/test/broken_small',
            'contamination': f'{_base}/bottle/test/contamination',
        },
    },
    'screw': {
        'color': 'crimson',
        'normal': f'{_base}/screw/train/good',
        'anomalies': {
            'manipulated_front': f'{_base}/screw/test/manipulated_front',
            'scratch_head':      f'{_base}/screw/test/scratch_head',
            'scratch_neck':      f'{_base}/screw/test/scratch_neck',
            'thread_side':       f'{_base}/screw/test/thread_side',
            'thread_top':        f'{_base}/screw/test/thread_top',
        },
    },
    'wood': {
        'color': 'forestgreen',
        'normal': f'{_base}/wood/train/good',
        'anomalies': {
            'color':    f'{_base}/wood/test/color',
            'combined': f'{_base}/wood/test/combined',
            'hole':     f'{_base}/wood/test/hole',
            'liquid':   f'{_base}/wood/test/liquid',
            'scratch':  f'{_base}/wood/test/scratch',
        },
    },
}

# Markers for anomaly types (cycled if more types than markers)
ANOMALY_MARKERS = ['X', '^', 'D', 's', 'P', '*']

if _CATEGORY_FILTER is not None:
    categories = {_CATEGORY_FILTER: categories[_CATEGORY_FILTER]}
    print(f"Running single category: {_CATEGORY_FILTER}")

_cache_suffix = _CATEGORY_FILTER if _CATEGORY_FILTER else 'all'
cache_file = f'dinov2_anomaly_cache_{_cache_suffix}.npz'

# ============================================================================
# BUILD FLAT LIST: paths, per-point metadata
# ============================================================================
all_paths   = []
all_category = []   # 'bottle' / 'screw' / 'wood'
all_split    = []   # 'normal' / anomaly name
all_colors   = []
all_markers  = []
all_is_anomaly = []

for cat, cfg in categories.items():
    color = cfg['color']

    # Normal
    paths = get_image_paths(cfg['normal'])
    print(f"  {cat}/normal          : {len(paths)} images")
    all_paths.extend(paths)
    all_category.extend([cat] * len(paths))
    all_split.extend(['normal'] * len(paths))
    all_colors.extend([color] * len(paths))
    all_markers.extend(['o'] * len(paths))
    all_is_anomaly.extend([False] * len(paths))

    # Anomalies
    for idx, (anom_name, anom_folder) in enumerate(cfg['anomalies'].items()):
        paths = get_image_paths(anom_folder)
        marker = ANOMALY_MARKERS[idx % len(ANOMALY_MARKERS)]
        print(f"  {cat}/{anom_name:<20}: {len(paths)} images")
        all_paths.extend(paths)
        all_category.extend([cat] * len(paths))
        all_split.extend([anom_name] * len(paths))
        all_colors.extend([color] * len(paths))
        all_markers.extend([marker] * len(paths))
        all_is_anomaly.extend([True] * len(paths))

print(f"\nTotal: {len(all_paths)} images")

all_category   = np.array(all_category)
all_split      = np.array(all_split)
all_colors     = np.array(all_colors)
all_markers    = np.array(all_markers)
all_is_anomaly = np.array(all_is_anomaly)

# ============================================================================
# EXTRACT FEATURES (with caching)
# ============================================================================
if os.path.exists(cache_file):
    print(f"\nLoading cached features from: {cache_file}")
    latent_array = np.load(cache_file)['latent_array']
    print(f"Loaded {len(latent_array)} cached features.")
else:
    print("\nExtracting DINOv2 features...")
    latent_vectors = []
    with torch.no_grad():
        for i, path in enumerate(all_paths):
            if i % 20 == 0:
                print(f"  {i+1}/{len(all_paths)}")
            img = load_image(path).unsqueeze(0).to(device)
            latent_vectors.append(extract_dino_features(img).cpu().numpy().flatten())
    latent_array = np.vstack(latent_vectors)
    np.savez(cache_file, latent_array=latent_array)
    print(f"Saved cache to: {cache_file}")

print(f"Feature array shape: {latent_array.shape}\n")

# ============================================================================
# PCA + UMAP
# ============================================================================
print("PCA reduction...")
pca = PCA(n_components=2)
latent_pca = pca.fit_transform(latent_array)
print(f"PCA variance explained: {sum(pca.explained_variance_ratio_):.2%}")

print("UMAP reduction...")
umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
latent_umap = umap_reducer.fit_transform(latent_array)
print("Done.\n")

# ============================================================================
# PLOT — 2 rows (PCA / UMAP) × 2 cols (all-together / per-category subplots)
# ============================================================================
# Helper: draw one axes panel
def draw_panel(ax, latent_2d, title, xlabel, ylabel):
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)

    legend_handles = []

    for cat, cfg in categories.items():
        color = cfg['color']

        # --- normal points (small, semi-transparent circles) ---
        mask = (all_category == cat) & (~all_is_anomaly)
        h = ax.scatter(
            latent_2d[mask, 0], latent_2d[mask, 1],
            c=color, marker='o', alpha=0.4, s=25,
            edgecolors='none', zorder=2, label=f'{cat} — normal',
        )
        legend_handles.append(h)

        # --- anomaly points (larger, outlined, per-type marker) ---
        for idx, anom_name in enumerate(cfg['anomalies']):
            mask = (all_category == cat) & (all_split == anom_name)
            if mask.sum() == 0:
                continue
            marker = ANOMALY_MARKERS[idx % len(ANOMALY_MARKERS)]
            h = ax.scatter(
                latent_2d[mask, 0], latent_2d[mask, 1],
                c=color, marker=marker, alpha=0.85, s=60,
                edgecolors='black', linewidths=0.5, zorder=3,
                label=f'{cat} — {anom_name}',
            )
            legend_handles.append(h)

    ax.legend(handles=legend_handles, fontsize=7,
              bbox_to_anchor=(1.02, 1), loc='upper left',
              title='Category — Split', title_fontsize=8)


_title = (f"DINOv2 Latent Space — {_CATEGORY_FILTER.capitalize()}: Normal vs Anomaly"
          if _CATEGORY_FILTER else
          "DINOv2 Latent Space — Bottle / Screw / Wood: Normal vs Anomaly")

fig, axes = plt.subplots(1, 2, figsize=(22, 8))
fig.suptitle(_title, fontsize=14, fontweight='bold')

draw_panel(axes[0], latent_pca,  "PCA",  "PCA Component 1",  "PCA Component 2")
draw_panel(axes[1], latent_umap, "UMAP", "UMAP Component 1", "UMAP Component 2")

plt.tight_layout()
out_file = f'DINOv2_Anomaly_{_cache_suffix}.png'
plt.savefig(out_file, dpi=300, bbox_inches='tight')
print(f"Saved plot to: {out_file}")
plt.show()
