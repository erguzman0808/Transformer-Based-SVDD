# Transformer-Based SVDD — Anomaly Detection with DINOv2

Anomaly detection on the **MVTec AD dataset** (15 categories) using a frozen DINOv2 backbone
with a trained projector and multi-center SVDD hyperspheres. Two model families:

- **ClsSVDD** — uses the CLS token for image-level anomaly scoring (main line of work)
- **PatchSVDD** — uses all 1369 patch tokens for spatially-aware anomaly scoring

---

## Architecture (ClsSVDD)

```
DINOv2 (frozen)
    ├── CLS token  →  CLSProjector  →  K global SVDD hyperspheres  (image-level score)
    └── 256 patches → PatchProjector → PatchDecoder → reconstruct 14×14 RGB patches
```

**4-phase training:**
1. **Pretrain** — CLSProjector learns near-identity init (MSE vs backbone CLS); PatchDecoder learns to reconstruct patches
2. **K-Means init** — fit K centers on z_cls projections; compute R0 and R_final radii
3. **SVDD training** — joint hinge loss (CLS + patch) with linearly annealing radii
4. **Fine-tune** — same loss at fixed R_final

**Key constant:** `IMG_SIZE = 518` (native DINOv2 ViT-L/14 resolution — all scripts must use this)

**CLS token extraction** (must match training):
```python
feats   = dino_model.forward_features(x)
cls_tok = feats[:, 0, :]   # raw position-0 tensor — NOT x_norm_clstoken
z_cls   = cls_projector(cls_tok)
```

---

## File Reference

### Training Scripts

| File | What it does |
|------|-------------|
| `Dinov2_ClsSVDD.py` | **Main ClsSVDD training script.** 4-phase training (pretrain → K-Means → SVDD → fine-tune). Outputs a `.pth` checkpoint containing model weights, SVDD centers, radii, and config. Run locally or via `ClsSVDD_Batch.sh`. |
| `Dinov2_PatchSVDD.py` | **Main PatchSVDD training script.** Same 4-phase approach, focused on patch-level anomaly scoring (Algorithm 1 from the paper). Run locally or via `PatchSVDD_MVTec.sh`. |

### SLURM Batch Scripts (Harvard Cannon cluster)

| File | What it does |
|------|-------------|
| `ClsSVDD_Batch.sh` | Hyperparameter sweep for ClsSVDD. Sweeps: backbone × nu × eta × lambda_r (K fixed at 3). Trained on 3 categories (bottle, pill, wood). 72 total jobs. |
| `PatchSVDD_MVTec.sh` | Hyperparameter sweep for PatchSVDD. Sweeps: backbone × K × nu × eta × aug_strength. Trained on all 15 MVTec categories. 48 total jobs. |

### ClsSVDD Analysis Pipeline (run after training, in this order)

| File | What it does | Output |
|------|-------------|--------|
| `Dinov2_ClsSVDD_DimReduction.py` | **Step 1 — Build training cache.** Extracts z_cls for all training images, runs PCA + UMAP + K-Means, produces cluster evaluation plots (silhouette, confusion matrix, ROC). **Must run before DeployViz.** | `*_multi_cache.npz` (latent_arr + colors_arr) |
| `Dinov2_ClsSVDD_DeployViz.py` | **Step 2 — Test set evaluation.** Loads training cache, extracts test latents, overlays normal + anomaly test points on the UMAP, computes SVDD anomaly scores, AU-ROC / AP per category, distance histograms. Main evaluation tool. | `*_deploy_*.npz`, plots |
| `Dinov2_ClsSVDD_ClusterAnalysis.py` | **Step 3 — Deep cluster analysis.** Assigns training images to trained SVDD centers (not fresh K-Means). Plots cluster purity, silhouette, per-cluster distance histograms with R0/R_final overlaid, per-cluster image sample grids. Can overlay test images with `--include_test`. Accepts the `*_multi_cache.npz` directly via `--cache`. | Cluster analysis plots |
| `Dinov2_ClsSVDD_ReconViz.py` | **Optional — Patch reconstruction quality.** For each test image shows: Original \| Reconstruction \| Per-patch MSE heatmap \| Ground-truth mask. Useful for debugging the patch decoder. | `recon_viz/` images |

### PatchSVDD Analysis Pipeline

| File | What it does |
|------|-------------|
| `Dinov2_PatchSVDD_DimReduction.py` | PCA/UMAP on patch projector latents. Each image is represented by the **mean of its 256 patch vectors** (unlike ClsSVDD which uses the single z_cls). |
| `Dinov2_PatchSVDD_Eval.py` | Anomaly detection evaluation: loads model, runs on normal + anomaly dirs, plots distance histograms, ROC/PR curves. |

### Baseline / Exploratory (raw DINOv2 — no trained projector)

These were early-stage scripts that work directly on frozen DINOv2 features without any
trained projector. Useful as baselines but superseded by the ClsSVDD pipeline.

| File | What it does |
|------|-------------|
| `Dinov2_DimReduction.py` | PCA/UMAP/K-Means on raw DINOv2 CLS tokens across MVTec categories. |
| `Dinov2_ClusterAnalysis.py` | K-Means cluster analysis on raw DINOv2 features. Sweeps K to find how categories split. |
| `Dinov2_OOD.py` | OOD detection with raw DINOv2 + K-Means. Plots anomaly score distributions, ROC curves. Uses `torch.hub` to load DINOv2 (older API). |
| `Dinov2_Anomaly_Viz.py` | Anomaly visualization using raw DINOv2 features. Early prototype. |
| `radii_scan.py` | Scans SVDD radii hyperparameter using raw DINOv2 features. Early experiment. |

---

## Recommended Workflow

### ClsSVDD (primary pipeline)

```bash
# 1. Train (locally — example with best hyperparameters found so far)
python3 Dinov2_ClsSVDD.py \
    --backbone vitl14 --K 100 --nu 0.2 --eta 0.1 \
    --pretrain_epochs 100 --svdd_epochs 100 --finetune_epochs 50 \
    --data_dirs /path/mvtec/*/train/good \
    --save_dir ./Models_all_classes

# 1b. Train on SLURM cluster (hyperparameter sweep)
sbatch PatchSVDD_MVTec.sh   # or ClsSVDD_Batch.sh

# 2. Build training latent cache (run once per model)
python3 Dinov2_ClsSVDD_DimReduction.py \
    --model_path clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1.pth \
    --mode multi
# → produces *_multi_cache.npz

# 3. Evaluate on test set
python3 Dinov2_ClsSVDD_DeployViz.py \
    --model_path clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1.pth \
    --cache      clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1_multi_cache.npz \
    --category toothbrush   # omit for all 15 categories

# 4. Deep cluster analysis (can reuse the multi_cache directly)
python3 Dinov2_ClsSVDD_ClusterAnalysis.py \
    --model_path clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1.pth \
    --cache      clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1_multi_cache.npz \
    --mode multi --category toothbrush \
    --include_test --no_center_embed

# 5. (Optional) Patch reconstruction visualization
python3 Dinov2_ClsSVDD_ReconViz.py \
    --model_path clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1.pth \
    --data_dir /path/mvtec/toothbrush/test/defective \
    --gt_dir   /path/mvtec/toothbrush/ground_truth/defective
```

### PatchSVDD

```bash
# 1. Train
sbatch PatchSVDD_MVTec.sh

# 2. Dim reduction
python3 Dinov2_PatchSVDD_DimReduction.py \
    --model_path patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth --mode multi

# 3. Evaluate
python3 Dinov2_PatchSVDD_Eval.py \
    --model_path patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth \
    --normal_dir /path/mvtec/toothbrush/train/good \
    --anomaly_dir /path/mvtec/toothbrush/test/defective
```

---

## Current Model Checkpoints

| File | Backbone | K | nu | eta | Training data | Notes |
|------|----------|---|----|----|---------------|-------|
| `clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1.pth` | ViT-L/14 | 100 | 0.2 | 0.1 | All 15 MVTec | **Best so far — primary model** |
| `clssvdd_patchrecon_data_dirs15_vitl14_K15_nu0.05_eta0.1.pth` | ViT-L/14 | 15 | 0.05 | 0.1 | All 15 MVTec | Lower K variant |
| `clssvdd_patchrecon_data_dirs15_vitl14_K15_nu0.2_eta0.1_lambda100.0.pth` | ViT-L/14 | 15 | 0.2 | 0.1 | All 15 MVTec | High lambda_r |
| `clssvdd_patchrecon_data_dirs15_vitb14_K15_nu0.1_eta0.1_lambda100.0.pth` | ViT-B/14 | 15 | 0.1 | 0.1 | All 15 MVTec | Smaller backbone |
| `patch_svdd_K3_nu0.05_eta0.25_lr1.0_ld128.pth` | ViT-S/14 | 3 | 0.05 | 0.25 | 3 categories | Old PatchSVDD baseline |

### Cache Files

| File | Contents | Created by |
|------|----------|------------|
| `*_multi_cache.npz` | Training latents for all 15 categories (`latent_arr` + `colors_arr`) | `Dinov2_ClsSVDD_DimReduction.py` |
| `*_deploy_all.npz` | Test latents for all 15 categories | `Dinov2_ClsSVDD_DeployViz.py` |
| `*_deploy_toothbrush.npz` | Test latents for toothbrush only | `Dinov2_ClsSVDD_DeployViz.py` |

**Important:** If you retrain a model, delete all associated cache files before re-running
analysis scripts — cached latents will be stale and produce wrong UMAP embeddings.

---

## Known Bugs Fixed (2026-03)

1. **`IMG_SIZE` mismatch** — `Dinov2_ClsSVDD_DeployViz.py` had `IMG_SIZE = 224` while
   training used `518`. Fixed to `518` in DeployViz. All scripts now agree on 518.

2. **Wrong CLS token in ClusterAnalysis** — `extract_zcls` used `x_norm_clstoken` (post-LayerNorm)
   when model returned a dict, but training always used `feats[:, 0, :]`. Fixed to always
   use `feats[:, 0, :]`.

3. **Color mismatch for multi_cache filtering** — `ClusterAnalysis` assigned colors based only
   on the selected subset of categories, while `multi_cache.npz` stores colors based on the
   global sorted MVTec category list (with fixed colors for bottle/pill/wood). Fixed by adding
   the same global color assignment logic to ClusterAnalysis.

4. **PatchSVDD_MVTec.sh array range** — `--array=0-0` was hardcoded; fixed to `0-47`
   (1×4×3×2×1×2 = 48 combinations).

---

## Where I Left Off (2026-03-25)

- **Primary model**: `clssvdd_patchrecon_data_dirs15_vitl14_K100_nu0.2_eta0.1.pth`
  trained on all 15 MVTec categories.
- **Current focus**: Getting `Dinov2_ClsSVDD_ClusterAnalysis.py` and
  `Dinov2_ClsSVDD_DeployViz.py` to produce **matching UMAP embeddings** for
  the same category. The three bugs above were the root cause — now fixed.
- **Next step**: Re-run both scripts after deleting stale deploy caches to confirm
  the UMAPs now match, then do a full 15-category anomaly evaluation with the best model.
- **Open question**: PatchSVDD sweep (`PatchSVDD_MVTec.sh`) has been set up for all 15
  categories but not yet fully evaluated. Compare ClsSVDD vs PatchSVDD AU-ROC across
  categories.

---

## Cluster / Remote Setup

- **Cluster**: Harvard Cannon (`seas_gpu` partition)
- **Remote path**: `/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/`
- **Data path**: `/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images/mvtec_anomaly_detection/`
- **Conda env**: `cuda` (loaded via `module load Anaconda2/2019.10-fasrc01 && conda activate cuda`)
- **Logs**: `logs/` (ClsSVDD) and `logs_all_classes/` (PatchSVDD)
