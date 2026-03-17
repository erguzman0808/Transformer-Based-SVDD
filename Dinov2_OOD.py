import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from PIL import Image
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D
import os
#from umap import UMAP
import umap.umap_ as umap
from collections import Counter
from scipy.spatial.distance import euclidean
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import time

# Device configuration
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.set_float32_matmul_precision("high")
print(f"Using device: {device}")

# ============================================================================
# LOAD DINOV2 MODEL
# ============================================================================
print("Loading DINOv2 model...")
# You can choose different sizes: dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14
# vits14 → 384-dim, vitb14 → 768-dim, vitl14 → 1024-dim, vitg14 → 1536-dim
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(device).eval()
print("DINOv2 model loaded successfully!")

# ============================================================================
# TRANSFORMS FOR DINOV2
# ============================================================================
# DINOv2 requires specific preprocessing
dino_transform = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

def load_image(image_path):
    """Load and preprocess image for DINOv2"""
    image = Image.open(image_path).convert('RGB')
    return dino_transform(image)

def extract_dino_features(image_tensor):
    """Extract features using DINOv2"""
    with torch.inference_mode():
        feats = dino_model.forward_features(image_tensor)
        # Get CLS token (shape: [batch_size, feature_dim])
        latent_vector = feats["x_norm_clstoken"]
    return latent_vector

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def compute_cluster_radii_pca(features, cluster_ids, centers, nu):
    K = centers.shape[0]
    r = torch.zeros(K, device=features.device)
    
    cluster_sizes = torch.tensor([
        torch.sum(cluster_ids == k).item() for k in range(K)
    ], device=features.device)
    
    for k in range(K):
        cluster_points = features[cluster_ids == k]
        dists = torch.norm(cluster_points - centers[k], dim=1)
        r[k] = torch.quantile(dists, 1 - nu)
    return r

def find_dense_center_highdim(latents, labels, cluster_id, k=50):
    """
    Find the densest point in a high-D cluster using k-nearest neighbors.
    """
    cluster_points = latents[labels == cluster_id]
    nbrs = NearestNeighbors(n_neighbors=min(k+1, len(cluster_points))).fit(cluster_points)
    distances, _ = nbrs.kneighbors(cluster_points)
    avg_distances = distances[:, 1:].mean(axis=1)
    densest_idx = np.argmin(avg_distances)
    densest_point = cluster_points[densest_idx]
    return densest_point

def get_image_paths(folder_path, extensions=(".png", ".jpg", ".jpeg")):
    image_paths = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(root, file))
    return sorted(image_paths)

# ============================================================================
# FOLDER PATHS - UPDATE THESE TO YOUR PATHS
# ============================================================================
train_folder = '/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/Outdoor_Training/augmented_data_RGB'
test_folder = "/Users/edgarguzman/Documents/PHD/Anomaly/Code/Data_Collection/Models/Data/output_images/anomaly/color/class1"

train_images = get_image_paths(train_folder)
test_images = get_image_paths(test_folder)
print(f"Found {len(train_images)} training images.")
print(f"Found {len(test_images)} test images.")

# ============================================================================
# EXTRACT DINOV2 FEATURES FOR TRAINING DATA
# ============================================================================
print("\nExtracting DINOv2 features for training images...")
cement_latent_vectors = []
colors = []
filtered_paths = []

with torch.no_grad():
    for i, image_path in enumerate(train_images):
        if i % 10 == 0:
            print(f"Processing training image {i+1}/{len(train_images)}...")
        
        filtered_paths.append(image_path)
        img = load_image(image_path).unsqueeze(0).to(device)
        
        # Extract DINOv2 features
        latent = extract_dino_features(img)
        cement_latent_vectors.append(latent.cpu().numpy().flatten())
        
        # Assign colors based on image path
        if 'brick3_' in image_path or 'brick2_' in image_path or 'brick_' in image_path:
            colors.append('red')
        elif 'dark_' in image_path:
            colors.append('black')
        elif 'colorb_' in image_path:
            colors.append('orange')
        elif 'color_' in image_path or 'color2_' in image_path or 'color3_' in image_path:
            colors.append('blue')
        elif 'grass' in image_path:
            colors.append('green')
        else:
            colors.append('gray')

# Stack latent vectors
latent_array = np.vstack(cement_latent_vectors)
colors_arr = np.array(colors)
print(f"Training latent array shape: {latent_array.shape}")

# ============================================================================
# DIMENSIONALITY REDUCTION - PCA
# ============================================================================
print("\nPerforming PCA reduction...")
pca = PCA(n_components=2)
latent_2d = pca.fit_transform(latent_array)
print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")

# ============================================================================
# DIMENSIONALITY REDUCTION - UMAP (OPTIONAL)
# ============================================================================
print("\nPerforming UMAP reduction...")
umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
latent_2d_umap = umap_reducer.fit_transform(latent_array)

# ============================================================================
# CLUSTERING ON HIGH-DIMENSIONAL SPACE
# ============================================================================
print("\nPerforming K-means clustering...")
num_clusters = 3  # Adjust as needed
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
cluster_ids = kmeans.fit_predict(latent_array)
centers = kmeans.cluster_centers_

print(f"Cluster distribution: {Counter(cluster_ids)}")

# Compute cluster radii
cluster_ids_tensor = torch.tensor(cluster_ids, device=device)
centers_tensor = torch.tensor(centers, device=device, dtype=torch.float32)
latent_tensor = torch.tensor(latent_array, device=device, dtype=torch.float32)
nu = 0.1  # Adjust as needed
radii = compute_cluster_radii_pca(latent_tensor, cluster_ids_tensor, centers_tensor, nu)
radii_np = radii.cpu().numpy()

# Project centers to 2D for visualization
center_pca_np = pca.transform(centers)

# ============================================================================
# EXTRACT DINOV2 FEATURES FOR TEST DATA
# ============================================================================
print("\nExtracting DINOv2 features for test images...")
brick_latent_vectors = []
labels_list = []  # 0 = in-dist, 2 = anomaly
image_data = []

with torch.no_grad():
    for i, image_path in enumerate(test_images):
        if i % 10 == 0:
            print(f"Processing test image {i+1}/{len(test_images)}...")
        
        img = load_image(image_path).unsqueeze(0).to(device)
        
        # Extract DINOv2 features
        latent = extract_dino_features(img)
        brick_latent_vectors.append(latent.cpu().numpy().flatten())
        
        # Load image for visualization
        img_rgb = Image.open(image_path).convert('RGB')
        img_rgb = img_rgb.resize((240, 320))
        image_data.append(np.array(img_rgb))
        
        # Assign labels (modify as needed)
        if 'anomaly' in image_path or 'brick' in image_path:
            labels_list.append(2)  # Anomaly
        else:
            labels_list.append(0)  # In-distribution

# Combine training and test latents
cement_np = np.vstack(cement_latent_vectors)
brick_np = np.vstack(brick_latent_vectors)
all_latents = np.vstack([cement_np, brick_np])

# Project all latents to 2D using fitted PCA
all_latents_2d = pca.transform(all_latents)
train_pca = all_latents_2d[:len(cement_np)]
test_pca = all_latents_2d[len(cement_np):]

# Project to UMAP space
all_latents_2d_umap = umap_reducer.transform(all_latents)
train_umap = all_latents_2d_umap[:len(cement_np)]
test_umap = all_latents_2d_umap[len(cement_np):]

labels_array = np.array(labels_list)

# ============================================================================
# VISUALIZATION - STATIC PCA PLOT
# ============================================================================
print("\nCreating visualizations...")
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# PCA Plot
ax = axes[0]
ax.set_title("2D PCA Projection of DINOv2 Features", fontsize=14, fontweight='bold')
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")

# Plot training data with colors
for color in np.unique(colors_arr):
    mask = colors_arr == color
    ax.scatter(train_pca[mask, 0], train_pca[mask, 1], 
              c=color, alpha=0.5, label=f"Train ({color})", s=30)

# Plot test anomalies
ax.scatter(test_pca[labels_array == 2, 0], test_pca[labels_array == 2, 1],
          c='red', label="Anomaly", alpha=0.8, s=50, marker='x')

# Plot cluster centers
ax.scatter(center_pca_np[:, 0], center_pca_np[:, 1],
          c='black', marker='X', s=200, label='Cluster Centers', edgecolors='white', linewidth=2)

# Draw cluster radius circles
for i, (x0, y0) in enumerate(center_pca_np):
    radius = radii_np[i]
    if radius > 0:
        circle = plt.Circle((x0, y0), radius, color='gray', fill=False, linestyle='--', linewidth=2, alpha=0.6)
        ax.add_patch(circle)
    ax.text(x0, y0-1, f'C{i}', fontsize=12, color='white', ha='center', 
           va='center', fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)

# UMAP Plot
ax = axes[1]
ax.set_title("2D UMAP Projection of DINOv2 Features", fontsize=14, fontweight='bold')
ax.set_xlabel("UMAP Component 1")
ax.set_ylabel("UMAP Component 2")

# Plot training data with colors
for color in np.unique(colors_arr):
    mask = colors_arr == color
    ax.scatter(train_umap[mask, 0], train_umap[mask, 1], 
              c=color, alpha=0.5, label=f"Train ({color})", s=30)

# Plot test anomalies
ax.scatter(test_umap[labels_array == 2, 0], test_umap[labels_array == 2, 1],
          c='red', label="Anomaly", alpha=0.8, s=50, marker='x')

ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("DINOv2_PCA_UMAP_visualization.png", dpi=300, bbox_inches='tight')
print("Saved visualization to: DINOv2_PCA_UMAP_visualization.png")
plt.show()

# ============================================================================
# ANIMATED PLOT WITH IMAGE DISPLAY
# ============================================================================
print("\nCreating animated visualization...")
all_pca = np.vstack([train_pca, test_pca])

fig = plt.figure(figsize=(16, 7))
ax = fig.add_subplot(121)
ax.set_title("2D PCA Projection Animation - DINOv2 Features", fontsize=12, fontweight='bold')
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")

# Calculate reasonable axis limits
x_margin = (all_pca[:, 0].max() - all_pca[:, 0].min()) * 0.1
y_margin = (all_pca[:, 1].max() - all_pca[:, 1].min()) * 0.1
ax.set_xlim(all_pca[:, 0].min() - x_margin, all_pca[:, 0].max() + x_margin)
ax.set_ylim(all_pca[:, 1].min() - y_margin, all_pca[:, 1].max() + y_margin)
ax.grid(True, alpha=0.3)

# Image display
img_ax = fig.add_subplot(122)
img_ax.axis("off")
img_display = img_ax.imshow(np.zeros((320, 240, 3), dtype=np.uint8))

# Plot training points (static)
ax.scatter(train_pca[:, 0], train_pca[:, 1], c='gray', alpha=0.3, s=20, label='Training')

# Plot cluster centers
ax.scatter(center_pca_np[:, 0], center_pca_np[:, 1],
          c='black', marker='X', s=150, label='Centers', zorder=5)

for i, (x0, y0) in enumerate(center_pca_np):
    radius = radii_np[i]
    if radius > 0:
        circle = plt.Circle((x0, y0), radius, color='gray', fill=False, 
                          linestyle='--', alpha=0.5, linewidth=1.5)
        ax.add_patch(circle)
    ax.text(x0, y0, f'C{i}', fontsize=10, color='black', ha='center', va='center',
           fontweight='bold')

# Dynamic scatter for test points
colors_dict = {0: 'green', 1: 'blue', 2: 'red'}
scatter = ax.scatter([], [], c=[], s=60, alpha=0.8, edgecolors='black', linewidth=0.5)

def update(frame):
    if frame >= len(test_pca):
        return
    
    x = test_pca[:frame+1, 0]
    y = test_pca[:frame+1, 1]
    c = [colors_dict[label] for label in labels_list[:frame+1]]
    
    scatter.set_offsets(np.column_stack((x, y)))
    scatter.set_color(c)
    
    img_display.set_data(image_data[frame])
    img_ax.set_title(f"Test Image {frame + 1}/{len(test_pca)}\nLabel: {'Anomaly' if labels_list[frame] == 2 else 'Normal'}", 
                    fontsize=11)

ax.legend(loc='upper right')
ani = FuncAnimation(fig, update, frames=len(test_pca), interval=100, repeat=False)
plt.tight_layout()
plt.show()

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"DINOv2 Model: dinov2_vits14")
print(f"Feature dimension: {latent_array.shape[1]}")
print(f"Training samples: {len(train_images)}")
print(f"Test samples: {len(test_images)}")
print(f"Number of clusters: {num_clusters}")
print(f"PCA explained variance: {sum(pca.explained_variance_ratio_):.2%}")
print("="*80)