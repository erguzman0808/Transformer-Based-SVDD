"""
Complete Fixed Radii Scan Script WITH FULL VISUALIZATIONS - DINOv2 Version
- All panels included
- Fixed indentation
- TN/TP collection
- Enhanced summary
- Uses DINOv2 for feature extraction
"""

import os
import csv
import torch
import numpy as np
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from torchvision import transforms, datasets
from matplotlib.gridspec import GridSpec
from sklearn.metrics import auc
import shutil
from PIL import Image

# ============================================================================
# DINOv2 SETUP
# ============================================================================
print("Loading DINOv2 model...")
device = torch.device("mps" if torch.backends.mps.is_available() else 
                      "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load DINOv2 model
# Options: dinov2_vits14 (384-dim), dinov2_vitb14 (768-dim), 
#          dinov2_vitl14 (1024-dim), dinov2_vitg14 (1536-dim)
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(device).eval()
LATENT_DIM = 1024  # Corresponds to dinov2_vitl14

print(f"DINOv2 model loaded successfully! Feature dimension: {LATENT_DIM}")

def filter_by_name(phi: torch.Tensor, paths, substrings, mode: str = "exclude", case_insensitive: bool = True):
    """Filter samples by filename substrings."""
    if isinstance(substrings, str):
        substrings = [substrings]

    if case_insensitive:
        subs = [s.lower() for s in substrings]
    else:
        subs = substrings

    if not isinstance(paths, (list, tuple)) or len(paths) != phi.shape[0]:
        print("[WARN] Paths missing or length mismatch; skipping filtering.")
        return phi, paths

    def _matches(name: str) -> bool:
        base = os.path.basename(str(name))
        hay = base.lower() if case_insensitive else base
        return any(s in hay for s in subs)

    keep_idx = []
    for i, p in enumerate(paths):
        m = _matches(p)
        if (mode == "exclude" and not m) or (mode == "include" and m):
            keep_idx.append(i)

    if len(keep_idx) == 0:
        print(f"[WARN] Filter produced 0 samples. Returning empty.")
        return phi[:0], []

    idx = torch.tensor(keep_idx, dtype=torch.long, device=phi.device)
    phi_filtered = phi.index_select(0, idx)
    paths_filtered = [paths[i] for i in keep_idx]

    action = "Excluded" if mode == "exclude" else "Kept"
    print(f"{action} by {substrings}: {len(paths) - len(paths_filtered)} dropped, {len(paths_filtered)} remain")
    return phi_filtered, paths_filtered

# =========================
# Config
# =========================
BATCH_SIZE = 50
TOTAL_EPOCHS = 200
NU = 0.0
N_CLUSTERS = 3
FINAL_FRACTION = 0.10
CACHE_FEATURES = True
CACHE_CENTERS = True
CACHE_R0 = True

# =========================
# Utilities
# =========================
@torch.no_grad()
def evaluate_cluster_violations(centers, r, phi_X, device, step_name="final"):
    """Returns (#violations, %outside, %inside)."""
    if isinstance(phi_X, list):
        phi_X = torch.cat(phi_X, dim=0)
    phi_X = phi_X.to(device, non_blocking=True)
    centers = centers.to(device, non_blocking=True)
    r = r.to(device, non_blocking=True)

    dists = torch.cdist(phi_X, centers)
    cluster_ids = torch.argmin(dists, dim=1)
    d2 = (phi_X - centers[cluster_ids]).pow(2).sum(dim=1)
    r2 = r[cluster_ids].pow(2)

    violations = (d2 > r2).sum().item()
    total = max(1, phi_X.shape[0])
    percent_outside = 100.0 * violations / total
    percent_inside = 100.0 - percent_outside
    return violations, percent_outside, percent_inside

def compute_cluster_radii(features, cluster_ids, centers, nu):
    """Compute cluster radii based on quantile."""
    device = features.device
    centers = centers.to(device)
    cluster_ids = cluster_ids.to(device)
    K = centers.shape[0]
    r = torch.zeros(K, device=device)
    for k in range(K):
        pts = features[cluster_ids == k]
        if pts.numel() == 0:
            r[k] = 0.0
            continue
        dists = torch.norm(pts - centers[k], dim=1)
        r[k] = torch.quantile(dists, 1 - nu)
    return r

def linear_decay_factor(epoch, total_epochs, final_frac):
    """Linear decay from 1.0 to final_frac."""
    frac = 1.0 - (1.0 - final_frac) * (epoch / float(total_epochs))
    return max(frac, final_frac)

def extract_dino_features(image_tensor):
    """Extract features using DINOv2"""
    with torch.inference_mode():
        feats = dino_model.forward_features(image_tensor)
        # Get CLS token (shape: [batch_size, feature_dim])
        latent_vector = feats["x_norm_clstoken"]
    return latent_vector

def sweep_radius_from_epoch_curves(normal_in_pct, anom_out_pct, radii, n_normals, n_anoms):
    """Compute ROC, PR curves and optimal radii."""
    normal_in_pct = np.asarray(normal_in_pct, dtype=float)
    anom_out_pct = np.asarray(anom_out_pct, dtype=float)
    radii = np.asarray(radii, dtype=float)

    m = ~np.isnan(normal_in_pct) & ~np.isnan(anom_out_pct) & ~np.isnan(radii)
    normal_in_pct, anom_out_pct, radii = normal_in_pct[m], anom_out_pct[m], radii[m]

    TN = (normal_in_pct/100.0) * n_normals
    FP = n_normals - TN
    TP = (anom_out_pct/100.0) * n_anoms
    FN = n_anoms - TP

    TPR = TP / (TP + FN + 1e-12)
    FPR = FP / (FP + TN + 1e-12)
    Precision = TP / (TP + FP + 1e-12)
    Recall = TPR

    sorted_indices = np.argsort(FPR)
    FPR_sorted = FPR[sorted_indices]
    TPR_sorted = TPR[sorted_indices]
    roc_auc = auc(FPR_sorted, TPR_sorted)

    pr_sorted_indices = np.argsort(Recall)
    Recall_sorted = Recall[pr_sorted_indices]
    Precision_sorted = Precision[pr_sorted_indices]
    aupr = auc(Recall_sorted, Precision_sorted)
    baseline_aupr = n_anoms / (n_normals + n_anoms)

    print(f"\n📊 Performance Metrics:")
    print(f"   ROC AUC: {roc_auc:.4f}")
    print(f"   AUPR: {aupr:.4f}")
    print(f"   Baseline AUPR: {baseline_aupr:.4f}")
    print(f"   AUPR improvement: {(aupr/baseline_aupr):.2f}x")

    J = TPR - FPR
    F1 = 2 * (Precision * Recall) / (Precision + Recall + 1e-12)

    j_idx = np.argmax(J)
    f1_idx = np.argmax(F1)

    results = {
        "roc_auc": roc_auc,
        "aupr": aupr,
        "baseline_aupr": baseline_aupr,
        "best_J": {"radius": radii[j_idx], "epoch_idx": int(np.where(m)[0][j_idx]),
                   "TPR": TPR[j_idx], "FPR": FPR[j_idx],
                   "Precision": Precision[j_idx], "Recall": Recall[j_idx], "F1": F1[j_idx]},
        "best_F1": {"radius": radii[f1_idx], "epoch_idx": int(np.where(m)[0][f1_idx]),
                    "TPR": TPR[f1_idx], "FPR": FPR[f1_idx],
                    "Precision": Precision[f1_idx], "Recall": Recall[f1_idx], "F1": F1[f1_idx]},
    }

    fig, axes = plt.subplots(1, 3, figsize=(16,5))

    # ROC
    ax = axes[0]
    sc = ax.scatter(FPR, TPR, c=radii, s=50, cmap="viridis", alpha=0.85)
    ax.plot(FPR, TPR, alpha=0.3)
    ax.scatter(FPR[j_idx], TPR[j_idx], s=140, marker='*', c='orange', edgecolor='k', label=f'Best J')
    ax.scatter(FPR[f1_idx], TPR[f1_idx], s=140, marker='X', c='crimson', edgecolor='k', label=f'Best F1')
    ax.plot([0,1],[0,1],'k--', alpha=0.4)
    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.set_title('ROC Space')
    fig.colorbar(sc, ax=ax, label='Radius')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # PR
    ax = axes[1]
    sc2 = ax.scatter(Recall, Precision, c=radii, s=50, cmap="viridis", alpha=0.85)
    ax.plot(Recall, Precision, alpha=0.3)
    ax.scatter(Recall[f1_idx], Precision[f1_idx], s=140, marker='X', c='crimson', edgecolor='k', label='Best F1')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('PR Space')
    fig.colorbar(sc2, ax=ax, label='Radius')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Criteria
    ax = axes[2]
    ax.plot(radii, J, label='Youden J', lw=2)
    ax.plot(radii, F1, label='F1', lw=2)
    ax.axvline(radii[j_idx], color='orange', ls='--', label='Best J')
    ax.axvline(radii[f1_idx], color='crimson', ls='--', label='Best F1')
    ax.set_xlabel('Radius')
    ax.set_ylabel('Score')
    ax.set_title('Criteria vs Radius')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return results

# =========================
# Main
# =========================
if __name__ == "__main__":
    # DINOv2 Transform
    dino_transform = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # Data directories
    rgb_dir = "/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/Outdoor_Training/augmented_data_RGB"
    #rgb_dir_ano_free = "/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/anomaly_free/color"
    #rgb_dir_ano = "/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/artificial_anomalies"
    rgb_dir_ano_free = "/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/anomaly_free/color"
    rgb_dir_ano = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/anomaly/color'

    # Datasets
    dataset_train = datasets.ImageFolder(root=rgb_dir, transform=dino_transform)
    dataset_test = datasets.ImageFolder(root=rgb_dir_ano_free, transform=dino_transform)
    val_anomaly_dataset = datasets.ImageFolder(root=rgb_dir_ano, transform=dino_transform)

    # Dataloaders
    dataloader_train = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dataloader_test = DataLoader(dataset_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    val_anomaly_loader = DataLoader(val_anomaly_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Using DINOv2 vitl14 model with {LATENT_DIM}-dim features")

    # ---- cache files
    CACHE_DIR = 'dinov2_vitl14_features'
    os.makedirs(CACHE_DIR, exist_ok=True)
    TRAIN_FEATS_F = os.path.join(CACHE_DIR, "phi_X_train.pt")
    TEST_FEATS_F = os.path.join(CACHE_DIR, "phi_X_test.pt")
    ANOM_FEATS_F = os.path.join(CACHE_DIR, "phi_X_anom.pt")
    TEST_PATHS_F = os.path.join(CACHE_DIR, "paths_test.npy")
    ANOM_PATHS_F = os.path.join(CACHE_DIR, "paths_anom.npy")

    def _extract_feats(loader, wants_paths=False):
        feats_list = []
        paths = []
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(loader):
                if batch_idx % 10 == 0:
                    print(f"  Processing batch {batch_idx}/{len(loader)}...")
                images = images.to(device)
                f = extract_dino_features(images)
                feats_list.append(f.detach().cpu())
                if wants_paths:
                    start_idx = batch_idx * loader.batch_size
                    end_idx = min(start_idx + len(images), len(loader.dataset.samples))
                    for i in range(start_idx, end_idx):
                        path, _ = loader.dataset.samples[i]
                        paths.append(path)
        if wants_paths:
            return torch.cat(feats_list, dim=0), paths
        return torch.cat(feats_list, dim=0)

    # Load or extract features
    if CACHE_FEATURES and os.path.exists(TRAIN_FEATS_F):
        print("Loading cached train features...")
        phi_X_train = torch.load(TRAIN_FEATS_F, map_location="cpu")
    else:
        print("Extracting train features with DINOv2...")
        phi_X_train = _extract_feats(dataloader_train)
        if CACHE_FEATURES:
            torch.save(phi_X_train, TRAIN_FEATS_F)
            print(f"  Cached to {TRAIN_FEATS_F}")

    if CACHE_FEATURES and os.path.exists(TEST_FEATS_F) and os.path.exists(TEST_PATHS_F):
        print("Loading cached test features...")
        phi_X_test = torch.load(TEST_FEATS_F, map_location="cpu")
        test_paths = np.load(TEST_PATHS_F, allow_pickle=True).tolist()
    else:
        print("Extracting test features with DINOv2...")
        phi_X_test, test_paths = _extract_feats(dataloader_test, wants_paths=True)
        if CACHE_FEATURES:
            torch.save(phi_X_test, TEST_FEATS_F)
            np.save(TEST_PATHS_F, np.array(test_paths, dtype=object))
            print(f"  Cached to {TEST_FEATS_F}")

    if CACHE_FEATURES and os.path.exists(ANOM_FEATS_F) and os.path.exists(ANOM_PATHS_F):
        print("Loading cached anomaly features...")
        phi_X_anom = torch.load(ANOM_FEATS_F, map_location="cpu")
        anom_paths = np.load(ANOM_PATHS_F, allow_pickle=True).tolist()
    else:
        print("Extracting anomaly features with DINOv2...")
        phi_X_anom, anom_paths = _extract_feats(val_anomaly_loader, wants_paths=True)
        if CACHE_FEATURES:
            torch.save(phi_X_anom, ANOM_FEATS_F)
            np.save(ANOM_PATHS_F, np.array(anom_paths, dtype=object))
            print(f"  Cached to {ANOM_FEATS_F}")

    phi_X = phi_X_train

    # Clustering
    print("\nRunning KMeans clustering on DINOv2 features...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    cluster_ids_np = kmeans.fit_predict(phi_X.numpy())
    centers_np = kmeans.cluster_centers_
    cluster_ids = torch.from_numpy(cluster_ids_np).long()
    centers = torch.from_numpy(centers_np).float()
    
    print(f"Cluster sizes: {np.bincount(cluster_ids_np)}")
    
    # Compute radii
    r0 = compute_cluster_radii(phi_X, cluster_ids, centers.detach().cpu(), NU).clone()
    K = r0.numel()
    print(f"Initial radii: {r0.numpy()}")

    # Define subsets
    SUBSETS = [
        ("cement", ("exclude", ["brick", "grass"])),
        ("brick-only", ("include", ["brick"])),
        ("grass-only", ("include", ["grass"])),
    ]

    # Filter views
    filtered_views = {}
    for subset_name, (mode, substr) in SUBSETS:
        phi_t, paths_t = filter_by_name(phi_X_test, test_paths, substr, mode=mode)
        phi_a, paths_a = filter_by_name(phi_X_anom, anom_paths, substr, mode=mode)
        print(f"{subset_name}: {len(paths_t)} normal, {len(paths_a)} anomaly")
        if phi_t.shape[0] == 0 and phi_a.shape[0] == 0:
            continue
        filtered_views[subset_name] = dict(
            phi_X_test=phi_t, test_paths=paths_t,
            phi_X_anom=phi_a, anom_paths=paths_a
        )

    if not filtered_views:
        print("[WARN] All subsets empty.")
        exit(0)

    # ===========================
    # MAIN VISUALIZATION LOOP
    # ===========================
    all_results = {}

    for subset_name, view in filtered_views.items():
        phi_t = view["phi_X_test"]
        phi_a = view["phi_X_anom"]

        for k in range(K):
            print(f"\n=== Subset '{subset_name}' | Cluster {k} ===")

            epochs_hist, normal_in_hist, anom_out_hist = [], [], []
            radii_hist = []

            # Collect data
            for epoch in range(TOTAL_EPOCHS):
                if epoch % 10 == 0:
                    print(f'  Epoch: {epoch}/{TOTAL_EPOCHS}')

                r = r0.clone()
                if epoch > 0:
                    factor = linear_decay_factor(epoch, TOTAL_EPOCHS, FINAL_FRACTION)
                    r[k] = (r0[k] * factor).clamp_min(0.0)

                mask = torch.ones_like(r, dtype=torch.bool)
                mask[k] = False
                r[mask] = 0.0

                radii_hist.append(r[k].item())

                pct_in_n, pct_out_a = float("nan"), float("nan")
                if phi_t.shape[0] > 0:
                    _, _, pct_in_n = evaluate_cluster_violations(
                        centers, r, phi_t, device, step_name=f"{subset_name}_c{k}"
                    )
                if phi_a.shape[0] > 0:
                    _, pct_out_a, _ = evaluate_cluster_violations(
                        centers, r, phi_a, device, step_name=f"{subset_name}_c{k}"
                    )

                epochs_hist.append(epoch)
                normal_in_hist.append(pct_in_n)
                anom_out_hist.append(pct_out_a)

            all_results[(subset_name, k)] = (epochs_hist, normal_in_hist, anom_out_hist)

            # ===========================
            # CREATE COMPREHENSIVE VISUALIZATION
            # ===========================
            print(f"  Creating visualization...")
            fig = plt.figure(figsize=(18, 14))
            gs = GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.3)

            # Panel 1: Percentage Trends
            ax1 = fig.add_subplot(gs[0, :])
            ax1.plot(epochs_hist, normal_in_hist, 'b-o', linewidth=2, markersize=4, label="Normal % Inside", alpha=0.8)
            ax1.plot(epochs_hist, anom_out_hist, 'r-s', linewidth=2, markersize=4, label="Anomaly % Outside", alpha=0.8)
            ax1.axhspan(95, 100, color='blue', alpha=0.1)
            ax1.set_xlabel("Epoch", fontsize=12)
            ax1.set_ylabel("Percentage (%)", fontsize=12)
            ax1.set_title(f"DINOv2 | Subset: {subset_name} | Cluster {k} Radius Decay", fontsize=14, fontweight='bold')
            ax1.legend(fontsize=11)
            ax1.grid(True, alpha=0.9)
            ax1.set_ylim([0, 105])

            if len(normal_in_hist) > 0 and not np.isnan(normal_in_hist[-1]):
                ax1.text(len(epochs_hist)-1, normal_in_hist[-1]+2, f'{normal_in_hist[-1]:.1f}%',
                        color='b', fontweight='bold', ha='right')
                if not np.isnan(anom_out_hist[-1]):
                    ax1.text(len(epochs_hist)-1, anom_out_hist[-1]-2, f'{anom_out_hist[-1]:.1f}%',
                            color='r', fontweight='bold', ha='right')

            # Panel 2: Radius Decay
            ax2 = fig.add_subplot(gs[1, 0])
            radius_values = []
            for epoch in range(TOTAL_EPOCHS):
                if epoch == 0:
                    radius_values.append(r0[k].item())
                else:
                    factor = linear_decay_factor(epoch, TOTAL_EPOCHS, FINAL_FRACTION)
                    radius_values.append((r0[k] * factor).clamp_min(0.0).item())

            ax2.plot(range(TOTAL_EPOCHS), radius_values, 'g-', linewidth=3)
            ax2.fill_between(range(TOTAL_EPOCHS), 0, radius_values, alpha=0.3, color='green')
            ax2.set_xlabel("Epoch", fontsize=12)
            ax2.set_ylabel("Radius", fontsize=12)
            ax2.set_title(f"Radius: {r0[k]:.2f} → {radius_values[-1]:.2f}", fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.axhline(y=r0[k].item(), color='darkgreen', linestyle='--', alpha=0.5, label='Initial')
            ax2.axhline(y=radius_values[-1], color='orange', linestyle='--', alpha=0.5, label='Final')
            ax2.legend(fontsize=10)

            # Panel 3: Distance Distributions (ONLY CLUSTER K)
            ax3 = fig.add_subplot(gs[1, 1])
            if phi_t.shape[0] > 0 or phi_a.shape[0] > 0:
                with torch.no_grad():
                    dists_t = torch.cdist(phi_t.to(device), centers.to(device)) if phi_t.shape[0] > 0 else None
                    cluster_ids_t = torch.argmin(dists_t, dim=1).cpu().numpy() if dists_t is not None else np.array([])

                    dists_a = torch.cdist(phi_a.to(device), centers.to(device)) if phi_a.shape[0] > 0 else None
                    cluster_ids_a = torch.argmin(dists_a, dim=1).cpu().numpy() if dists_a is not None else np.array([])

                    normal_in_k = phi_t[cluster_ids_t == k] if len(cluster_ids_t) > 0 else torch.tensor([])
                    anom_in_k = phi_a[cluster_ids_a == k] if len(cluster_ids_a) > 0 else torch.tensor([])

                    if normal_in_k.shape[0] > 0 or anom_in_k.shape[0] > 0:
                        dist_normal = torch.norm(normal_in_k.to(device) - centers[k].to(device), dim=1).cpu().numpy() if normal_in_k.shape[0] > 0 else np.array([])
                        dist_anom = torch.norm(anom_in_k.to(device) - centers[k].to(device), dim=1).cpu().numpy() if anom_in_k.shape[0] > 0 else np.array([])

                        if len(dist_normal) > 0 or len(dist_anom) > 0:
                            all_dists = np.concatenate([d for d in [dist_normal, dist_anom] if len(d) > 0])
                            bins = np.linspace(0, all_dists.max(), 50)

                            if len(dist_normal) > 0:
                                ax3.hist(dist_normal, bins=bins, alpha=0.6, color='blue',
                                        label=f'Normal (n={len(dist_normal)})', density=True)
                            if len(dist_anom) > 0:
                                ax3.hist(dist_anom, bins=bins, alpha=0.6, color='red',
                                        label=f'Anomaly (n={len(dist_anom)})', density=True)

                            ax3.axvline(x=r0[k].item(), color='darkgreen', linestyle='--', linewidth=2, label=f'R_init={r0[k]:.2f}')
                            ax3.axvline(x=radius_values[-1], color='orange', linestyle='--', linewidth=2, label=f'R_final={radius_values[-1]:.2f}')
                            ax3.set_xlabel("Distance", fontsize=12)
                            ax3.set_ylabel("Density", fontsize=12)
                            ax3.set_title(f"Distance Distributions (Cluster {k} Only)", fontsize=12, fontweight='bold')
                            ax3.legend(fontsize=9)
                            ax3.grid(True, alpha=0.3)
                        else:
                            ax3.text(0.5, 0.5, f'No samples in C{k}', ha='center', va='center', transform=ax3.transAxes)
                    else:
                        ax3.text(0.5, 0.5, f'No samples in C{k}', ha='center', va='center', transform=ax3.transAxes)

            # Panels 4 & 5: PCA/UMAP
            try:
                from umap import UMAP
                USE_UMAP = True
                dim_red_name = "UMAP"
            except ImportError:
                USE_UMAP = False
                dim_red_name = "PCA"

            if phi_t.shape[0] > 0 and phi_a.shape[0] > 0:
                train_in_cluster = phi_X[cluster_ids == k].numpy()

                with torch.no_grad():
                    dists_t = torch.cdist(phi_t.to(device), centers.to(device))
                    cluster_ids_t = torch.argmin(dists_t, dim=1).cpu().numpy()

                    dists_a = torch.cdist(phi_a.to(device), centers.to(device))
                    cluster_ids_a = torch.argmin(dists_a, dim=1).cpu().numpy()

                normal_in_cluster = phi_t[cluster_ids_t == k].numpy()
                anom_in_cluster = phi_a[cluster_ids_a == k].numpy()

                if train_in_cluster.shape[0] > 1:
                    # Fit dimensionality reduction
                    if USE_UMAP:
                        reducer = UMAP(n_components=2, n_neighbors=min(15, train_in_cluster.shape[0] - 1),
                                          min_dist=0.1, random_state=42)
                        reducer.fit(train_in_cluster)
                        var_explained_text = "n/a (UMAP)"
                    else:
                        reducer = PCA(n_components=2)
                        reducer.fit(train_in_cluster)
                        var_explained_text = f"{reducer.explained_variance_ratio_[:2].sum()*100:.1f}%"

                    train_2d = reducer.transform(train_in_cluster)
                    normal_2d = reducer.transform(normal_in_cluster) if normal_in_cluster.shape[0] > 0 else np.array([]).reshape(0, 2)
                    anom_2d = reducer.transform(anom_in_cluster) if anom_in_cluster.shape[0] > 0 else np.array([]).reshape(0, 2)

                    center_k = centers[k].cpu().numpy().reshape(1, -1)
                    center_2d = reducer.transform(center_k)[0]

                    if normal_in_cluster.shape[0] > 0:
                        normal_dists = np.linalg.norm(normal_in_cluster - center_k, axis=1)
                    if anom_in_cluster.shape[0] > 0:
                        anom_dists = np.linalg.norm(anom_in_cluster - center_k, axis=1)

                    train_dists_orig = np.linalg.norm(train_in_cluster - center_k, axis=1)
                    train_dists_2d = np.linalg.norm(train_2d - center_2d, axis=1)

                    if train_dists_orig.max() > 0 and train_dists_2d.max() > 0:
                        scale_factor = np.median(train_dists_2d / np.maximum(train_dists_orig, 1e-8))
                    else:
                        scale_factor = 0.1

                    # Initial and Final state comparison
                    for idx, (ax_pos, r_val, title) in enumerate([(gs[2, 0], r0[k].item(), "Initial"),
                                                                    (gs[2, 1], radius_values[-1], "Final")]):
                        ax = fig.add_subplot(ax_pos)

                        ax.scatter(train_2d[:, 0], train_2d[:, 1], c='lightgray', alpha=0.3, s=20,
                                  label=f'Train (n={len(train_2d)})', edgecolors='gray', linewidth=0.3, zorder=1)

                        if normal_in_cluster.shape[0] > 0:
                            normal_inside = normal_dists <= r_val
                            if normal_inside.sum() > 0:
                                ax.scatter(normal_2d[normal_inside, 0], normal_2d[normal_inside, 1],
                                          c='blue', alpha=0.7, s=50, label=f'Normal-in ({normal_inside.sum()})',
                                          edgecolors='darkblue', linewidth=0.8, zorder=3)
                            if (~normal_inside).sum() > 0:
                                ax.scatter(normal_2d[~normal_inside, 0], normal_2d[~normal_inside, 1],
                                          c='cyan', alpha=0.7, s=50, label=f'Normal-out ({(~normal_inside).sum()})',
                                          marker='x', linewidth=2, zorder=3)

                        if anom_in_cluster.shape[0] > 0:
                            anom_outside = anom_dists > r_val
                            if anom_outside.sum() > 0:
                                ax.scatter(anom_2d[anom_outside, 0], anom_2d[anom_outside, 1],
                                          c='red', alpha=0.7, s=50, label=f'Anom-out ({anom_outside.sum()})',
                                          edgecolors='darkred', linewidth=0.8, zorder=3)
                            if (~anom_outside).sum() > 0:
                                ax.scatter(anom_2d[~anom_outside, 0], anom_2d[~anom_outside, 1],
                                          c='orange', alpha=0.7, s=50, label=f'Anom-in ({(~anom_outside).sum()})',
                                          marker='x', linewidth=2, zorder=3)

                        ax.scatter(center_2d[0], center_2d[1], c='gold', s=500, marker='*',
                                  edgecolors='black', linewidths=3, label=f'Center', zorder=10)

                        approx_radius_2d = r_val * scale_factor
                        circle = plt.Circle((center_2d[0], center_2d[1]), approx_radius_2d,
                                           fill=False, color='green', linewidth=3, linestyle='--',
                                           label=f'R={r_val:.1f}', zorder=5)
                        ax.add_patch(circle)

                        var_text = f"{dim_red_name}: Train C{k}\nVar: {var_explained_text}"
                        ax.text(0.02, 0.98, var_text, transform=ax.transAxes, fontsize=9,
                               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

                        if USE_UMAP:
                            ax.set_xlabel("UMAP 1", fontsize=11, fontweight='bold')
                            ax.set_ylabel("UMAP 2", fontsize=11, fontweight='bold')
                        else:
                            ax.set_xlabel(f"PC1 ({reducer.explained_variance_ratio_[0]*100:.1f}%)", fontsize=11, fontweight='bold')
                            ax.set_ylabel(f"PC2 ({reducer.explained_variance_ratio_[1]*100:.1f}%)", fontsize=11, fontweight='bold')
                        ax.set_title(f"{title} State (R={r_val:.2f})", fontsize=12, fontweight='bold')
                        ax.legend(fontsize=8, loc='best', framealpha=0.95, ncol=2)
                        ax.grid(True, alpha=0.3)
                        ax.set_aspect('equal', adjustable='datalim')

            # Panel 6: Rate of Change
            ax6 = fig.add_subplot(gs[3, 0])
            if len(normal_in_hist) > 1:
                normal_rate = np.diff(normal_in_hist)
                anom_rate = np.diff(anom_out_hist)
                ax6.plot(epochs_hist[1:], normal_rate, 'b-o', linewidth=2, markersize=3, label='Normal Δ%', alpha=0.8)
                ax6.plot(epochs_hist[1:], anom_rate, 'r-s', linewidth=2, markersize=3, label='Anomaly Δ%', alpha=0.8)
                ax6.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
                ax6.set_xlabel("Epoch", fontsize=12)
                ax6.set_ylabel("Change per Epoch", fontsize=12)
                ax6.set_title("Rate of Change", fontsize=12, fontweight='bold')
                ax6.legend(fontsize=10)
                ax6.grid(True, alpha=0.3)

            # Panel 7: Trade-off Curve
            ax7 = fig.add_subplot(gs[3, 1])
            valid_pairs = [(n, a, e) for n, a, e in zip(normal_in_hist, anom_out_hist, epochs_hist)
                          if not (np.isnan(n) or np.isnan(a))]
            if len(valid_pairs) > 0:
                valid_normal, valid_anom, valid_epochs = zip(*valid_pairs)
                scatter = ax7.scatter(valid_normal, valid_anom, c=valid_epochs, cmap='viridis', s=80, alpha=0.7)
                ax7.scatter(valid_normal[0], valid_anom[0], c='green', s=200, marker='*',
                           edgecolors='black', linewidth=2, label='Start', zorder=5)
                ax7.scatter(valid_normal[-1], valid_anom[-1], c='red', s=200, marker='X',
                           edgecolors='black', linewidth=2, label='End', zorder=5)
                cbar = plt.colorbar(scatter, ax=ax7)
                cbar.set_label('Epoch', fontsize=10)
                ax7.set_xlabel("Normal % Inside", fontsize=12)
                ax7.set_ylabel("Anomaly % Outside", fontsize=12)
                ax7.set_title("Trade-off Curve", fontsize=12, fontweight='bold')
                ax7.legend(fontsize=10)
                ax7.grid(True, alpha=0.3)
                ax7.set_xlim([0, 105])
                ax7.set_ylim([0, 105])

            fig.tight_layout()
            out_png = f"dinov2_enhanced_violations_{subset_name}_cluster{k}.png"
            fig.savefig(out_png, dpi=160, bbox_inches='tight')
            plt.close(fig)
            print(f"  Saved: {out_png}")

            # Count samples and call sweep
            with torch.no_grad():
                dists_t = torch.cdist(phi_t.to(device), centers.to(device)) if phi_t.shape[0] > 0 else None
                dists_a = torch.cdist(phi_a.to(device), centers.to(device)) if phi_a.shape[0] > 0 else None

                ids_t = torch.argmin(dists_t, dim=1).cpu().numpy() if dists_t is not None else np.array([])
                ids_a = torch.argmin(dists_a, dim=1).cpu().numpy() if dists_a is not None else np.array([])

                n_normals_in_cluster = int((ids_t == k).sum())
                n_anoms_in_cluster = int((ids_a == k).sum())

            print(f"  Samples in C{k}: {n_normals_in_cluster} normal, {n_anoms_in_cluster} anomaly")

            if n_normals_in_cluster == 0 and n_anoms_in_cluster == 0:
                print(f"  Skipping sweep - no samples")
                continue

            results = sweep_radius_from_epoch_curves(
                normal_in_pct=normal_in_hist,
                anom_out_pct=anom_out_hist,
                radii=radii_hist,
                n_normals=n_normals_in_cluster,
                n_anoms=n_anoms_in_cluster
            )
            print(results)

    # ===========================
    # OVERLAPPING IMAGES (Best F1)
    # ===========================
    print("\n=== Identifying overlapping images using BEST F1 RADIUS ===")

    overlap_dir = os.path.join(CACHE_DIR, "overlapping_images_bestF1")
    os.makedirs(overlap_dir, exist_ok=True)
    overlap_results = {}

    for subset_name, view in filtered_views.items():
        phi_t = view["phi_X_test"]
        phi_a = view["phi_X_anom"]
        paths_t = view["test_paths"]
        paths_a = view["anom_paths"]

        for k in range(K):
            print(f"\n=== Processing {subset_name} - Cluster {k} ===")

            # Re-run sweep
            epochs_hist, normal_in_hist, anom_out_hist = [], [], []
            radii_hist = []

            for epoch in range(TOTAL_EPOCHS):
                r = r0.clone()
                if epoch > 0:
                    factor = linear_decay_factor(epoch, TOTAL_EPOCHS, FINAL_FRACTION)
                    r[k] = (r0[k] * factor).clamp_min(0.0)

                mask = torch.ones_like(r, dtype=torch.bool)
                mask[k] = False
                r[mask] = 0.0

                radii_hist.append(r[k].item())

                pct_in_n, pct_out_a = float("nan"), float("nan")
                if phi_t.shape[0] > 0:
                    _, _, pct_in_n = evaluate_cluster_violations(centers, r, phi_t, device)
                if phi_a.shape[0] > 0:
                    _, pct_out_a, _ = evaluate_cluster_violations(centers, r, phi_a, device)

                epochs_hist.append(epoch)
                normal_in_hist.append(pct_in_n)
                anom_out_hist.append(pct_out_a)

            # Get sample counts
            with torch.no_grad():
                dists_t = torch.cdist(phi_t.to(device), centers.to(device)) if phi_t.shape[0] > 0 else None
                dists_a = torch.cdist(phi_a.to(device), centers.to(device)) if phi_a.shape[0] > 0 else None

                ids_t = torch.argmin(dists_t, dim=1).cpu().numpy() if dists_t is not None else np.array([])
                ids_a = torch.argmin(dists_a, dim=1).cpu().numpy() if dists_a is not None else np.array([])

                n_normals_in_cluster = int((ids_t == k).sum())
                n_anoms_in_cluster = int((ids_a == k).sum())

            if n_normals_in_cluster == 0 and n_anoms_in_cluster == 0:
                continue

            # Calculate best F1
            normal_in_pct = np.asarray(normal_in_hist, dtype=float)
            anom_out_pct = np.asarray(anom_out_hist, dtype=float)
            radii = np.asarray(radii_hist, dtype=float)

            m = ~np.isnan(normal_in_pct) & ~np.isnan(anom_out_pct) & ~np.isnan(radii)
            normal_in_pct, anom_out_pct, radii = normal_in_pct[m], anom_out_pct[m], radii[m]

            if len(radii) == 0:
                continue

            TN = (normal_in_pct/100.0) * n_normals_in_cluster
            FP = n_normals_in_cluster - TN
            TP = (anom_out_pct/100.0) * n_anoms_in_cluster
            FN = n_anoms_in_cluster - TP

            Precision = TP / (TP + FP + 1e-12)
            Recall = TP / (TP + FN + 1e-12)
            F1 = 2 * (Precision * Recall) / (Precision + Recall + 1e-12)

            f1_idx = np.argmax(F1)
            best_radius = float(radii[f1_idx])
            best_f1 = float(F1[f1_idx])

            print(f"  Best F1 Radius: {best_radius:.4f}, F1: {best_f1:.4f}")

            # Create directories
            subset_overlap_dir = os.path.join(overlap_dir, f"{subset_name}_cluster{k}")
            os.makedirs(subset_overlap_dir, exist_ok=True)

            fp_images_dir = os.path.join(subset_overlap_dir, "false_positive_images")
            fn_images_dir = os.path.join(subset_overlap_dir, "false_negative_images")
            tn_images_dir = os.path.join(subset_overlap_dir, "true_negative_images")
            tp_images_dir = os.path.join(subset_overlap_dir, "true_positive_images")
            os.makedirs(fp_images_dir, exist_ok=True)
            os.makedirs(fn_images_dir, exist_ok=True)
            os.makedirs(tn_images_dir, exist_ok=True)
            os.makedirs(tp_images_dir, exist_ok=True)

            # CRITICAL: Create r_best
            r_best = r0.clone()
            r_best[k] = best_radius
            mask = torch.ones_like(r_best, dtype=torch.bool)
            mask[k] = False
            r_best[mask] = 0.0

            # Process normal samples
            fp_data, tn_data = [], []
            if phi_t.shape[0] > 0:
                with torch.no_grad():
                    dists_t = torch.cdist(phi_t.to(device), centers.to(device))
                    ids_t = torch.argmin(dists_t, dim=1)

                    cluster_mask_t = (ids_t == k).cpu()
                    phi_t_k = phi_t[cluster_mask_t]
                    paths_t_k = [paths_t[i] for i, m in enumerate(cluster_mask_t) if m]

                    if len(paths_t_k) > 0:
                        d2_t = (phi_t_k.to(device) - centers[k].to(device)).pow(2).sum(dim=1)
                        r2 = r_best[k].to(device).pow(2)

                        outside_mask = (d2_t > r2).cpu().numpy()
                        inside_mask = (d2_t <= r2).cpu().numpy()

                        fp_paths = [paths_t_k[i] for i, is_out in enumerate(outside_mask) if is_out]
                        fp_dists = torch.sqrt(d2_t[outside_mask]).cpu().numpy()

                        tn_paths = [paths_t_k[i] for i, is_in in enumerate(inside_mask) if is_in]
                        tn_dists = torch.sqrt(d2_t[inside_mask]).cpu().numpy()

                        print(f"  Normal: {len(paths_t_k)} total, FP={len(fp_paths)}, TN={len(tn_paths)}")

                        # Save FP
                        for path, dist in zip(fp_paths, fp_dists):
                            fp_data.append({'filename': os.path.basename(path), 'full_path': path,
                                          'distance': f"{dist:.4f}", 'radius': f"{best_radius:.4f}",
                                          'excess_distance': f"{dist - best_radius:.4f}"})
                            try:
                                shutil.copy2(path, os.path.join(fp_images_dir, os.path.basename(path)))
                            except: pass

                        if len(fp_data) > 0:
                            with open(os.path.join(subset_overlap_dir, "false_positives.csv"), 'w', newline='') as f:
                                writer = csv.DictWriter(f, fieldnames=['filename', 'full_path', 'distance', 'radius', 'excess_distance'])
                                writer.writeheader()
                                writer.writerows(fp_data)

                        # Save TN
                        for path, dist in zip(tn_paths, tn_dists):
                            tn_data.append({'filename': os.path.basename(path), 'full_path': path,
                                          'distance': f"{dist:.4f}", 'radius': f"{best_radius:.4f}",
                                          'margin': f"{best_radius - dist:.4f}"})
                            try:
                                shutil.copy2(path, os.path.join(tn_images_dir, os.path.basename(path)))
                            except: pass

                        if len(tn_data) > 0:
                            with open(os.path.join(subset_overlap_dir, "true_negatives.csv"), 'w', newline='') as f:
                                writer = csv.DictWriter(f, fieldnames=['filename', 'full_path', 'distance', 'radius', 'margin'])
                                writer.writeheader()
                                writer.writerows(tn_data)

            # Process anomaly samples
            fn_data, tp_data = [], []
            if phi_a.shape[0] > 0:
                with torch.no_grad():
                    dists_a = torch.cdist(phi_a.to(device), centers.to(device))
                    ids_a = torch.argmin(dists_a, dim=1)

                    cluster_mask_a = (ids_a == k).cpu()
                    phi_a_k = phi_a[cluster_mask_a]
                    paths_a_k = [paths_a[i] for i, m in enumerate(cluster_mask_a) if m]

                    if len(paths_a_k) > 0:
                        d2_a = (phi_a_k.to(device) - centers[k].to(device)).pow(2).sum(dim=1)
                        r2 = r_best[k].to(device).pow(2)

                        inside_mask = (d2_a <= r2).cpu().numpy()
                        outside_mask = (d2_a > r2).cpu().numpy()

                        fn_paths = [paths_a_k[i] for i, is_in in enumerate(inside_mask) if is_in]
                        fn_dists = torch.sqrt(d2_a[inside_mask]).cpu().numpy()

                        tp_paths = [paths_a_k[i] for i, is_out in enumerate(outside_mask) if is_out]
                        tp_dists = torch.sqrt(d2_a[outside_mask]).cpu().numpy()

                        print(f"  Anomaly: {len(paths_a_k)} total, FN={len(fn_paths)}, TP={len(tp_paths)}")

                        # Save FN
                        for path, dist in zip(fn_paths, fn_dists):
                            fn_data.append({'filename': os.path.basename(path), 'full_path': path,
                                          'distance': f"{dist:.4f}", 'radius': f"{best_radius:.4f}",
                                          'margin': f"{best_radius - dist:.4f}"})
                            try:
                                shutil.copy2(path, os.path.join(fn_images_dir, os.path.basename(path)))
                            except: pass

                        if len(fn_data) > 0:
                            with open(os.path.join(subset_overlap_dir, "false_negatives.csv"), 'w', newline='') as f:
                                writer = csv.DictWriter(f, fieldnames=['filename', 'full_path', 'distance', 'radius', 'margin'])
                                writer.writeheader()
                                writer.writerows(fn_data)

                        # Save TP
                        for path, dist in zip(tp_paths, tp_dists):
                            tp_data.append({'filename': os.path.basename(path), 'full_path': path,
                                          'distance': f"{dist:.4f}", 'radius': f"{best_radius:.4f}",
                                          'excess_distance': f"{dist - best_radius:.4f}"})
                            try:
                                shutil.copy2(path, os.path.join(tp_images_dir, os.path.basename(path)))
                            except: pass

                        if len(tp_data) > 0:
                            with open(os.path.join(subset_overlap_dir, "true_positives.csv"), 'w', newline='') as f:
                                writer = csv.DictWriter(f, fieldnames=['filename', 'full_path', 'distance', 'radius', 'excess_distance'])
                                writer.writeheader()
                                writer.writerows(tp_data)

            # Store results
            overlap_results[(subset_name, k)] = {
                'best_radius': best_radius,
                'best_f1': best_f1,
                'n_fp': len(fp_data),
                'n_fn': len(fn_data),
                'n_tn': len(tn_data),
                'n_tp': len(tp_data),
                'n_normals': n_normals_in_cluster,
                'n_anoms': n_anoms_in_cluster
            }

    print(f"\n✓ All saved to: {overlap_dir}")

    # Summary report
    summary_report_path = os.path.join(overlap_dir, "overlap_summary.txt")
    with open(summary_report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("OVERLAPPING IMAGES SUMMARY (BEST F1 RADIUS) - DINOv2\n")
        f.write("=" * 80 + "\n\n")

        total_fp = sum(res['n_fp'] for res in overlap_results.values())
        total_fn = sum(res['n_fn'] for res in overlap_results.values())
        total_tn = sum(res['n_tn'] for res in overlap_results.values())
        total_tp = sum(res['n_tp'] for res in overlap_results.values())
        total_normals = sum(res['n_normals'] for res in overlap_results.values())
        total_anoms = sum(res['n_anoms'] for res in overlap_results.values())

        f.write(f"Total Normal: {total_normals} (TN={total_tn}, FP={total_fp})\n")
        f.write(f"Total Anomaly: {total_anoms} (TP={total_tp}, FN={total_fn})\n\n")

        overall_precision = total_tp / (total_tp + total_fp + 1e-12)
        overall_recall = total_tp / (total_tp + total_fn + 1e-12)
        overall_f1 = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall + 1e-12)
        overall_accuracy = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn + 1e-12)

        f.write(f"Precision: {overall_precision:.4f}\n")
        f.write(f"Recall: {overall_recall:.4f}\n")
        f.write(f"F1: {overall_f1:.4f}\n")
        f.write(f"Accuracy: {overall_accuracy:.4f}\n\n")

        for (subset_name, k), res in sorted(overlap_results.items()):
            f.write(f"\n{'='*80}\n")
            f.write(f"{subset_name} | Cluster {k}\n")
            f.write(f"{'='*80}\n")
            f.write(f"Best F1 Radius: {res['best_radius']:.4f}, F1: {res['best_f1']:.4f}\n")
            f.write(f"Normal: TN={res['n_tn']}, FP={res['n_fp']}\n")
            f.write(f"Anomaly: TP={res['n_tp']}, FN={res['n_fn']}\n")

    print(f"✓ Saved: {summary_report_path}")
    print(f"\nOverall: TP={total_tp}, TN={total_tn}, FP={total_fp}, FN={total_fn}")
    print(f"F1={overall_f1:.4f}, Acc={overall_accuracy:.4f}")
    print("\n=== COMPLETE ===")