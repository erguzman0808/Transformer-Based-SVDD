# -*- coding: utf-8 -*-
"""
ClsSVDD Reconstruction Error vs Ground Truth
=============================================
For each test image:
  1. Runs PatchDecoder to reconstruct 256 14×14 patches.
  2. Computes per-patch MSE → 16×16 error map → upsampled to 224×224 heatmap.
  3. Loads the corresponding ground truth mask (*_mask.png).
  4. Plots: Original | Reconstruction | Error Heatmap | GT Mask

Usage (local):
    python3 Dinov2_ClsSVDD_ReconViz.py \
        --model_path clssvdd_patchrecon_vitb14_K3_nu0.1_eta0.25_lambda10.pth \
        --data_dir  .../bottle/test/broken_large \
        --gt_dir    .../bottle/ground_truth/broken_large \
        --n_images  8 \
        --out_dir   recon_viz
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import timm
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

# ==============================================================================
# ARGS
# ==============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--model_path', type=str, required=True)
parser.add_argument('--data_dir',   type=str,
                    default='/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/mvtec_anomaly_detection/bottle/test/broken_large')
parser.add_argument('--gt_dir',     type=str,
                    default='/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/mvtec_anomaly_detection/bottle/ground_truth/broken_large')
parser.add_argument('--n_images',   type=int,   default=8,
                    help='Number of images to visualize.')
parser.add_argument('--out_dir',    type=str,   default='recon_viz',
                    help='Directory to save plots.')
parser.add_argument('--top_pct',      type=float, default=10.0,
                    help='Flag the top X%% highest-error patches as anomalous (per-image). '
                         'E.g. 10 = top 10%% of the 256 patches.')
parser.add_argument('--min_blob_pct', type=float, default=1.0,
                    help='Remove connected components smaller than this %% of image pixels. '
                         'E.g. 1.0 = blobs covering less than 1%% of 224x224 are dropped as outliers.')
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

# ==============================================================================
# ARCHITECTURE  (must match training)
# ==============================================================================
PATCH_SIZE  = 14
IMG_SIZE    = 224
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 256
PATCH_DIM   = 3 * PATCH_SIZE * PATCH_SIZE     # 588


class CLSProjector(nn.Module):
    def __init__(self, in_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(), nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
        )
    def forward(self, x): return self.net(x)


class PatchProjector(nn.Module):
    def __init__(self, in_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(), nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
        )
    def forward(self, x): return self.net(x)


class PatchDecoder(nn.Module):
    def __init__(self, latent_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.GELU(),
            nn.Linear(latent_dim, latent_dim), nn.GELU(),
            nn.Linear(latent_dim, out_dim),    nn.Sigmoid(),
        )
    def forward(self, z): return self.net(z)


# ==============================================================================
# DEVICE & MODEL
# ==============================================================================
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Device: {device}")

print(f"Loading model: {args.model_path}")
ckpt       = torch.load(args.model_path, map_location=device, weights_only=False)
cfg        = ckpt['config']
LATENT_DIM = cfg['LATENT_DIM']
DINO_DIM   = cfg.get('DINO_DIM', 256)   # default: vits14
TIMM_MODEL = cfg.get('TIMM_MODEL', 'vit_small_patch14_dinov2.lvd142m')

cls_projector   = CLSProjector(DINO_DIM, LATENT_DIM).to(device)
patch_projector = PatchProjector(DINO_DIM, LATENT_DIM).to(device)
patch_decoder   = PatchDecoder(LATENT_DIM, PATCH_DIM).to(device)

cls_projector.load_state_dict(ckpt['cls_projector'])
patch_projector.load_state_dict(ckpt['patch_projector'])
patch_decoder.load_state_dict(ckpt['patch_decoder'])

for m in [cls_projector, patch_projector, patch_decoder]:
    m.eval()
print("Models loaded.")

print(f"Loading DINOv2: {TIMM_MODEL}")
dino_model = timm.create_model(
    TIMM_MODEL, pretrained=True,
    num_classes=0, global_pool='', img_size=IMG_SIZE
).to(device).eval()
for p in dino_model.parameters():
    p.requires_grad_(False)
print("DINOv2 loaded.")

# ==============================================================================
# TRANSFORMS
# ==============================================================================
dino_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

display_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
])

gt_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
])


def assemble_patches(decoded_patches):
    """[256, 588] → [224, 224, 3] numpy for display."""
    p = PATCH_SIZE
    n = IMG_SIZE // p   # 16
    patches = decoded_patches.reshape(n, n, 3, p, p)
    patches = patches.transpose(2, 0, 3, 1, 4)
    img = patches.reshape(3, IMG_SIZE, IMG_SIZE)
    return img.transpose(1, 2, 0)



def load_gt_mask(gt_dir, stem):
    """Load *_mask.png for a given image stem. Returns [224, 224] binary numpy array."""
    mask_path = os.path.join(gt_dir, f"{stem}_mask.png")
    if not os.path.exists(mask_path):
        return None
    mask = Image.open(mask_path).convert('L')
    mask_t = gt_transform(mask)          # [1, 224, 224] in [0, 1]
    return (mask_t.squeeze().numpy() > 0.5).astype(np.float32)


def make_pred_mask(error_16x16, top_pct, min_blob_pct):
    """
    1. Threshold the 16×16 patch error map at the top_pct percentile.
    2. Upsample to 224×224.
    3. Remove connected components smaller than min_blob_pct% of image pixels (outlier removal).
    Returns a [224, 224] binary float32 mask.
    """
    threshold = np.percentile(error_16x16, 100.0 - top_pct)
    binary_16x16 = (error_16x16 >= threshold).astype(np.float32)
    t = torch.tensor(binary_16x16).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(IMG_SIZE, IMG_SIZE), mode='nearest')
    mask = up.squeeze().numpy()

    # Connected component filtering — drop blobs below min_blob_pct% of total pixels
    min_pixels = (min_blob_pct / 100.0) * (IMG_SIZE * IMG_SIZE)
    labeled, n_components = cc_label(mask)
    for comp_id in range(1, n_components + 1):
        if (labeled == comp_id).sum() < min_pixels:
            mask[labeled == comp_id] = 0.0

    return mask


def iou(pred, gt):
    """Intersection-over-union between two binary [H, W] masks."""
    inter = (pred * gt).sum()
    union = np.clip(pred + gt, 0, 1).sum()
    return float(inter / union) if union > 0 else 0.0


# ==============================================================================
# COLLECT IMAGES
# ==============================================================================
exts = ('.png', '.jpg', '.jpeg')
all_paths = sorted([
    os.path.join(r, f)
    for r, _, files in os.walk(args.data_dir)
    for f in files if f.lower().endswith(exts)
])
if not all_paths:
    raise RuntimeError(f"No images found in: {args.data_dir}")

step = max(1, len(all_paths) // args.n_images)
selected_paths = all_paths[::step][:args.n_images]
print(f"Visualizing {len(selected_paths)} / {len(all_paths)} images.")

# ==============================================================================
# RUN INFERENCE + COLLECT RESULTS
# ==============================================================================
results = []   # list of dicts per image

with torch.no_grad():
    for path in selected_paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        img  = Image.open(path).convert('RGB')

        # Display image
        raw = display_transform(img).permute(1, 2, 0).numpy()   # [224, 224, 3]

        # DINOv2 features
        x     = dino_transform(img).unsqueeze(0).to(device)
        feats = dino_model.forward_features(x)                  # [1, 257, DINO_DIM]

        patch_feats = feats[:, 1:, :].reshape(NUM_PATCHES, -1)  # [256, DINO_DIM]

        # Patch reconstruction
        z_patch   = patch_projector(patch_feats)                # [256, LATENT_DIM]
        rec_patch = patch_decoder(z_patch)                      # [256, 588]

        # Target image (raw un-normalized)
        raw_t = display_transform(img)                          # [3, 224, 224]

        # Assemble reconstruction into full image tensor [3, 224, 224]
        recon_t = torch.tensor(
            assemble_patches(rec_patch.cpu().numpy()).transpose(2, 0, 1),
            dtype=torch.float32
        )

        # Image-level MSE: squared error per pixel, averaged across RGB channels → [224, 224]
        error_map = ((recon_t - raw_t) ** 2).mean(dim=0).numpy()   # [224, 224]

        # For make_pred_mask we still need a 16×16 summary — downsample the pixel error map
        n_grid = IMG_SIZE // PATCH_SIZE
        error_t = torch.tensor(error_map).unsqueeze(0).unsqueeze(0)  # [1,1,224,224]
        error_16x16 = F.interpolate(error_t, size=(n_grid, n_grid),
                                    mode='area').squeeze().numpy()   # [16, 16]

        # Assembled reconstruction image
        recon_img = np.clip(recon_t.permute(1, 2, 0).numpy(), 0, 1)

        # Ground truth mask
        gt_mask = load_gt_mask(args.gt_dir, stem)

        # Predicted mask — top X% highest-error patches
        pred_mask = make_pred_mask(error_16x16, args.top_pct, args.min_blob_pct)

        results.append({
            'stem':      stem,
            'original':  raw,
            'recon':     recon_img,
            'error_map': error_map,
            'pred_mask': pred_mask,
            'gt_mask':   gt_mask,
        })

# ==============================================================================
# PLOT — Per-image: Original | Reconstruction | Error Heatmap | GT Mask
# ==============================================================================
n     = len(results)
ncols = 5
fig, axes = plt.subplots(n, ncols, figsize=(ncols * 3.5, n * 3.5))
if n == 1:
    axes = axes[np.newaxis, :]   # ensure 2D indexing

col_titles = ['Original', 'Patch Reconstruction', 'Recon Error Heatmap',
              f'Pred Mask (top {args.top_pct}%)', 'Ground Truth Mask']
for j, title in enumerate(col_titles):
    axes[0, j].set_title(title, fontsize=10, fontweight='bold')

# Normalise all error maps together so the colour scale is consistent
all_errors = np.stack([r['error_map'] for r in results])
vmin, vmax = all_errors.min(), all_errors.max()

for i, r in enumerate(results):
    # Original
    axes[i, 0].imshow(r['original'])
    axes[i, 0].set_ylabel(r['stem'], fontsize=8)

    # Reconstruction
    axes[i, 1].imshow(r['recon'])

    # Error heatmap (normalised across all images)
    im = axes[i, 2].imshow(r['error_map'], cmap='hot', vmin=vmin, vmax=vmax)

    # Predicted mask
    score_str = ''
    if r['gt_mask'] is not None:
        score_str = f"  IoU={iou(r['pred_mask'], r['gt_mask']):.3f}"
    axes[i, 3].imshow(r['pred_mask'], cmap='gray', vmin=0, vmax=1)
    axes[i, 3].set_xlabel(score_str, fontsize=8, color='steelblue')

    # GT mask
    if r['gt_mask'] is not None:
        axes[i, 4].imshow(r['gt_mask'], cmap='gray', vmin=0, vmax=1)
    else:
        axes[i, 4].text(0.5, 0.5, 'No GT found', ha='center', va='center',
                        transform=axes[i, 4].transAxes, fontsize=9, color='red')

    for j in range(ncols):
        axes[i, j].axis('off')

# Shared colorbar for error maps
fig.colorbar(im, ax=axes[:, 2], fraction=0.03, pad=0.04, label='Per-patch MSE')

fig.suptitle('Patch Reconstruction Error vs Ground Truth Mask', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
out_path = os.path.join(args.out_dir, 'recon_error_vs_gt.png')
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print(f"\nSaved: {out_path}")
plt.show()

# ==============================================================================
# PLOT — Error heatmap overlaid on original image
# ==============================================================================
fig, axes = plt.subplots(n, 2, figsize=(7, n * 3.5))
if n == 1:
    axes = axes[np.newaxis, :]

axes[0, 0].set_title('Original + GT Mask (red contour)', fontsize=10, fontweight='bold')
axes[0, 1].set_title('Original + Error Overlay',          fontsize=10, fontweight='bold')

for i, r in enumerate(results):
    # Left: original with GT mask contour
    axes[i, 0].imshow(r['original'])
    if r['gt_mask'] is not None:
        axes[i, 0].contour(r['gt_mask'], levels=[0.5], colors='red', linewidths=1.5)
    axes[i, 0].set_ylabel(r['stem'], fontsize=8)
    axes[i, 0].axis('off')

    # Right: original blended with error heatmap
    norm_err = (r['error_map'] - vmin) / (vmax - vmin + 1e-8)
    heat_rgb = cm.hot(norm_err)[..., :3]          # [224, 224, 3]
    blend    = 0.55 * r['original'] + 0.45 * heat_rgb
    axes[i, 1].imshow(np.clip(blend, 0, 1))
    if r['gt_mask'] is not None:
        axes[i, 1].contour(r['gt_mask'], levels=[0.5], colors='cyan', linewidths=1.5)
    axes[i, 1].axis('off')

fig.suptitle('Error Overlay (hot) + GT Contour (cyan)', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
overlay_path = os.path.join(args.out_dir, 'error_overlay.png')
plt.savefig(overlay_path, dpi=200, bbox_inches='tight')
print(f"Saved: {overlay_path}")
plt.show()

# ==============================================================================
# SUMMARY — per-image stats
# ==============================================================================
print(f"\n{'='*70}")
print(f"{'Image':<12}  {'Mean Error':>12}  {'Max Error':>12}  {'IoU (top '+str(args.top_pct)+'%)':>16}")
print(f"{'-'*70}")
for r in results:
    iou_str = f"{iou(r['pred_mask'], r['gt_mask']):.3f}" if r['gt_mask'] is not None else 'no GT'
    print(f"  {r['stem']:<10}  {r['error_map'].mean():>12.6f}  {r['error_map'].max():>12.6f}  {iou_str:>16}")
print('='*70)

# ==============================================================================
# FULL EVALUATION — pixel-level & image-level ROC-AUC (all images)
# ==============================================================================
print(f"\nRunning full localization evaluation over all {len(all_paths)} images...")

pixel_scores = []   # per-pixel anomaly scores (error_map values) for images with GT
pixel_labels = []   # per-pixel GT labels (0/1) for images with GT
img_scores   = []   # per-image anomaly score = max(error_map)
img_labels   = []   # per-image label: 1 if GT mask contains any anomaly, 0 otherwise

with torch.no_grad():
    for path in all_paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        img  = Image.open(path).convert('RGB')

        x           = dino_transform(img).unsqueeze(0).to(device)
        feats       = dino_model.forward_features(x)
        patch_feats = feats[:, 1:, :].reshape(NUM_PATCHES, -1)

        z_patch   = patch_projector(patch_feats)
        rec_patch = patch_decoder(z_patch)

        raw_t   = display_transform(img)
        recon_t = torch.tensor(
            assemble_patches(rec_patch.cpu().numpy()).transpose(2, 0, 1),
            dtype=torch.float32,
        )
        error_map = ((recon_t - raw_t) ** 2).mean(dim=0).numpy()   # [224, 224]

        gt_mask = load_gt_mask(args.gt_dir, stem)

        # Image-level: label=1 if GT mask has any positive pixel
        if gt_mask is not None:
            img_labels.append(1 if gt_mask.max() > 0 else 0)
        else:
            img_labels.append(0)   # no mask → treat as normal
        img_scores.append(float(error_map.max()))

        # Pixel-level: only include images where a GT mask exists
        if gt_mask is not None:
            pixel_scores.append(error_map.ravel())
            pixel_labels.append(gt_mask.ravel())

# ── Pixel-level ROC-AUC ──────────────────────────────────────────────────────
if pixel_scores:
    all_px_scores = np.concatenate(pixel_scores)
    all_px_labels = np.concatenate(pixel_labels)

    px_fpr, px_tpr, _ = roc_curve(all_px_labels, all_px_scores)
    px_auc            = roc_auc_score(all_px_labels, all_px_scores)
    px_ap             = average_precision_score(all_px_labels, all_px_scores)
    print(f"\nPixel-level  ROC-AUC : {px_auc:.4f}")
    print(f"Pixel-level  Avg-Prec: {px_ap:.4f}")
else:
    print("\nNo GT masks found — skipping pixel-level evaluation.")
    px_fpr = px_tpr = px_auc = px_ap = None

# ── Image-level ROC-AUC ──────────────────────────────────────────────────────
img_labels_arr = np.array(img_labels)
img_scores_arr = np.array(img_scores)
n_pos = img_labels_arr.sum()
n_neg = len(img_labels_arr) - n_pos

if n_pos > 0 and n_neg > 0:
    im_fpr, im_tpr, _ = roc_curve(img_labels_arr, img_scores_arr)
    im_auc            = roc_auc_score(img_labels_arr, img_scores_arr)
    im_ap             = average_precision_score(img_labels_arr, img_scores_arr)
    print(f"Image-level  ROC-AUC : {im_auc:.4f}")
    print(f"Image-level  Avg-Prec: {im_ap:.4f}")
else:
    print(f"Image-level AUC skipped (need both normal & anomalous images; "
          f"found {n_pos} positive, {n_neg} negative).")
    im_fpr = im_tpr = im_auc = im_ap = None

# ── ROC curve plot ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, fpr, tpr, auc_val, title in [
    (axes[0], px_fpr, px_tpr, px_auc, 'Pixel-level ROC'),
    (axes[1], im_fpr, im_tpr, im_auc, 'Image-level ROC'),
]:
    if fpr is not None:
        ax.plot(fpr, tpr, lw=2, color='steelblue',
                label=f'AUC = {auc_val:.4f}')
        ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=1)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title, fontweight='bold')
        ax.legend(loc='lower right')
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    else:
        ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        ax.set_title(title, fontweight='bold')

plt.suptitle('Localization Evaluation — Reconstruction Error as Anomaly Score',
             fontsize=12, fontweight='bold')
plt.tight_layout()
roc_path = os.path.join(args.out_dir, 'roc_curves.png')
plt.savefig(roc_path, dpi=200, bbox_inches='tight')
print(f"\nSaved ROC curves: {roc_path}")
plt.show()

# ── Save metrics CSV ──────────────────────────────────────────────────────────
csv_path = os.path.join(args.out_dir, 'localization_metrics.csv')
with open(csv_path, 'w') as f:
    f.write('metric,value\n')
    if px_auc is not None:
        f.write(f'pixel_roc_auc,{px_auc:.6f}\n')
        f.write(f'pixel_avg_precision,{px_ap:.6f}\n')
    if im_auc is not None:
        f.write(f'image_roc_auc,{im_auc:.6f}\n')
        f.write(f'image_avg_precision,{im_ap:.6f}\n')
print(f"Saved metrics: {csv_path}")
