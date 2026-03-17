#!/bin/bash
# ==============================================================================
# Hyperparameter sweep — CLS-SVDD + Patch Reconstruction only
#   CLS token  : SVDD tightening
#   Patch tokens: reconstruction only (no SVDD)
# Model names: clssvdd_patchrecon_{backbone}_K{K}_nu{nu}_eta{eta}_lambda{lr}
# Submit with: sbatch ClsSVDD_Batch.sh
#
# Sweeps: backbone x nu x eta x lambda_r x aug_copies x aug_strength  (K is fixed)
# Total jobs = len(BACKBONE_VALS) * len(NU_VALS) * len(ETA_VALS) * len(LR_VALS) * len(AUG_COPIES_VALS) * len(AUG_STRENGTH_VALS)
#            = 4 * 3 * 2 * 3 * 1 * 1 = 72
# ==============================================================================
#SBATCH --job-name=ClsSVDD
#SBATCH --output=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs/ClsSVDD_%A_%a.out
#SBATCH --error=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs/ClsSVDD_%A_%a.err
# Note: #SBATCH directives are parsed before shell variables exist, so model-named
# logs are created below via exec after parameter decoding.
#SBATCH --partition=seas_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --array=0-71          # 4 * 3 * 2 * 3 * 1 * 1 = 72 combinations (0-indexed)
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=eguzman@g.harvard.edu

# ==============================================================================
# Parameter grids — edit these to change the sweep
# ==============================================================================
BACKBONE_VALS=(vits14 vitb14 vitl14 vitg14)
NU_VALS=(0.0 0.1 0.2)
ETA_VALS=(0.1 0.25)
LR_VALS=(0 10 100)
AUG_COPIES_VALS=(0.2)
AUG_STRENGTH_VALS=(strong)

K=3

N_BB=${#BACKBONE_VALS[@]}              # 4
N_NU=${#NU_VALS[@]}                    # 3
N_ETA=${#ETA_VALS[@]}                  # 2
N_LR=${#LR_VALS[@]}                    # 3
N_AUG_COPIES=${#AUG_COPIES_VALS[@]}    # 1
N_AUG_STRENGTH=${#AUG_STRENGTH_VALS[@]} # 1
# Total = N_BB * N_NU * N_ETA * N_LR * N_AUG_COPIES * N_AUG_STRENGTH = 72

# ==============================================================================
# Decode task ID → parameter combination
# Ordering: BACKBONE (slowest) -> NU -> ETA -> LAMBDA_R (fastest)
# ==============================================================================
TASK=${SLURM_ARRAY_TASK_ID}

AUG_STRENGTH_IDX=$(( TASK % N_AUG_STRENGTH )); TASK=$(( TASK / N_AUG_STRENGTH ))
AUG_COPIES_IDX=$(( TASK % N_AUG_COPIES ));     TASK=$(( TASK / N_AUG_COPIES ))
LR_IDX=$(( TASK % N_LR ));                     TASK=$(( TASK / N_LR ))
ETA_IDX=$(( TASK % N_ETA ));                   TASK=$(( TASK / N_ETA ))
NU_IDX=$(( TASK % N_NU ));                     TASK=$(( TASK / N_NU ))
BB_IDX=$(( TASK % N_BB ))

BACKBONE=${BACKBONE_VALS[$BB_IDX]}
NU=${NU_VALS[$NU_IDX]}
ETA=${ETA_VALS[$ETA_IDX]}
LAMBDA_R=${LR_VALS[$LR_IDX]}
AUG_COPIES=${AUG_COPIES_VALS[$AUG_COPIES_IDX]}
AUG_STRENGTH=${AUG_STRENGTH_VALS[$AUG_STRENGTH_IDX]}

# ==============================================================================
# Redirect stdout/stderr to model-named log files
# ==============================================================================
LOG_BASE=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs
mkdir -p "${LOG_BASE}"
MODEL_NAME="clssvdd_patchrecon_${BACKBONE}_K${K}_nu${NU}_eta${ETA}_lambda${LAMBDA_R}"
exec 1>"${LOG_BASE}/${MODEL_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" \
     2>"${LOG_BASE}/${MODEL_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"

# ==============================================================================
# Environment
# ==============================================================================
echo "================================================"
echo "Job array:  ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Node:       ${SLURMD_NODENAME}"
echo "Start:      $(date)"
echo "Params:     backbone=${BACKBONE}  K=${K}  nu=${NU}  eta=${ETA}  lambda_r=${LAMBDA_R}  aug_copies=${AUG_COPIES}  aug_strength=${AUG_STRENGTH}"
echo "================================================"

module purge
module load Anaconda2/2019.10-fasrc01
conda activate cuda

mkdir -p /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models

# ==============================================================================
# Run
# ==============================================================================

# --- OPTION A: MVTec dataset (bottle + pill + wood normals combined) ---------
DATA_BASE=/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images/mvtec_anomaly_detection
DATA_DIRS="\
    ${DATA_BASE}/bottle/train/good \
    ${DATA_BASE}/pill/train/good   \
    ${DATA_BASE}/wood/train/good"

# --- OPTION B: Outdoor training dataset (single folder) ---------------------
# DATA_DIRS=/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images/Outdoor_Training/Multi_Cluster_Clean_CP/class1

python3 /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Dinov2_ClsSVDD.py \
    --backbone       ${BACKBONE}     \
    --K              ${K}            \
    --nu             ${NU}           \
    --eta            ${ETA}          \
    --lambda_r       ${LAMBDA_R}     \
    --ssim_weight    0.5             \
    --save_dir       /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models \
    --pretrain_epochs  10            \
    --svdd_epochs      20            \
    --finetune_epochs  20            \
    --aug_copies     ${AUG_COPIES}   \
    --aug_strength   ${AUG_STRENGTH} \
    --data_dirs ${DATA_DIRS}

echo "Done: $(date)"
