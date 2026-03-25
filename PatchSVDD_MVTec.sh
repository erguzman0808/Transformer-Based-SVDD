#!/bin/bash
# ==============================================================================
# Hyperparameter sweep for Patch-Based Multi-DSVDD — all 15 MVTec categories
# Submit with: sbatch PatchSVDD_MVTec.sh
#
# Each SLURM array task runs one combination of (backbone, K, nu, eta, aug_copies, aug_strength).
# Total jobs = len(BACKBONE_VALS) * len(K_VALS) * len(NU_VALS) * len(ETA_VALS) * len(AUG_COPIES_VALS) * len(AUG_STRENGTH_VALS)
# ==============================================================================
#SBATCH --job-name=PatchSVDD_MVTec
#SBATCH --output=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs_all_classes/PatchSVDD_MVTec_%A_%a.out
#SBATCH --error=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs_all_classes/PatchSVDD_MVTec_%A_%a.err
#SBATCH --partition=seas_gpu
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=16:00:00
#SBATCH --array=0-47          # 1 * 4 * 3 * 2 * 1 * 2 = 48 combinations (0-indexed)
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=eguzman@g.harvard.edu

# ==============================================================================
# Parameter grids — edit these to change the sweep
# ==============================================================================
BACKBONE_VALS=(vitl14) #(vits14 vitb14 vitl14 vitg14)
K_VALS=(15 30 60 120)
NU_VALS=(0.05 0.1 0.2)
ETA_VALS=(0.1 0.25)
AUG_COPIES_VALS=(0.2)
AUG_STRENGTH_VALS=(defect strong)

# If you add values, update --array and N_* accordingly
N_BB=${#BACKBONE_VALS[@]}                # 1
N_K=${#K_VALS[@]}                        # 4
N_NU=${#NU_VALS[@]}                      # 3
N_ETA=${#ETA_VALS[@]}                    # 2
N_AUG_COPIES=${#AUG_COPIES_VALS[@]}
N_AUG_STRENGTH=${#AUG_STRENGTH_VALS[@]}

# ==============================================================================
# Decode task ID → parameter combination
# Ordering: BACKBONE (slowest) → K → NU → ETA → AUG_COPIES → AUG_STRENGTH (fastest)
# ==============================================================================
TASK=${SLURM_ARRAY_TASK_ID}

AUG_STRENGTH_IDX=$(( TASK % N_AUG_STRENGTH )); TASK=$(( TASK / N_AUG_STRENGTH ))
AUG_COPIES_IDX=$(( TASK % N_AUG_COPIES ));     TASK=$(( TASK / N_AUG_COPIES ))
ETA_IDX=$(( TASK % N_ETA ));                   TASK=$(( TASK / N_ETA ))
NU_IDX=$(( TASK % N_NU ));                     TASK=$(( TASK / N_NU ))
K_IDX=$(( TASK % N_K ));                       TASK=$(( TASK / N_K ))
BB_IDX=$(( TASK % N_BB ))

BACKBONE=${BACKBONE_VALS[$BB_IDX]}
K=${K_VALS[$K_IDX]}
NU=${NU_VALS[$NU_IDX]}
ETA=${ETA_VALS[$ETA_IDX]}
AUG_COPIES=${AUG_COPIES_VALS[$AUG_COPIES_IDX]}
AUG_STRENGTH=${AUG_STRENGTH_VALS[$AUG_STRENGTH_IDX]}

# ==============================================================================
# Redirect stdout/stderr to model-named log files
# ==============================================================================
LOG_BASE=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs_all_classes
mkdir -p "${LOG_BASE}"
MODEL_NAME="patchsvdd_mvtec_all_${BACKBONE}_K${K}_nu${NU}_eta${ETA}_aug${AUG_COPIES}_${AUG_STRENGTH}"
exec 1>"${LOG_BASE}/${MODEL_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" \
     2>"${LOG_BASE}/${MODEL_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"

# ==============================================================================
# Environment
# ==============================================================================
echo "================================================"
echo "Job array:  ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Node:       ${SLURMD_NODENAME}"
echo "Start:      $(date)"
echo "Params:     backbone=${BACKBONE}  K=${K}  nu=${NU}  eta=${ETA}  aug_copies=${AUG_COPIES}  aug_strength=${AUG_STRENGTH}"
echo "================================================"

module purge
module load Anaconda2/2019.10-fasrc01
conda activate cuda

mkdir -p /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models_all_classes

# ==============================================================================
# All 15 MVTec category training directories
# ==============================================================================
DATA_BASE=/n/netscratch/howe_lab_seas/Lab/eguzman/Data/output_images/mvtec_anomaly_detection
DATA_DIRS="\
    ${DATA_BASE}/bottle/train/good \
    ${DATA_BASE}/cable/train/good \
    ${DATA_BASE}/capsule/train/good \
    ${DATA_BASE}/carpet/train/good \
    ${DATA_BASE}/grid/train/good \
    ${DATA_BASE}/hazelnut/train/good \
    ${DATA_BASE}/leather/train/good \
    ${DATA_BASE}/metal_nut/train/good \
    ${DATA_BASE}/pill/train/good \
    ${DATA_BASE}/screw/train/good \
    ${DATA_BASE}/tile/train/good \
    ${DATA_BASE}/toothbrush/train/good \
    ${DATA_BASE}/transistor/train/good \
    ${DATA_BASE}/wood/train/good \
    ${DATA_BASE}/zipper/train/good"

# ==============================================================================
# Run
# ==============================================================================
python3 /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Dinov2_PatchSVDD.py \
    --backbone       ${BACKBONE}     \
    --K              ${K}            \
    --nu             ${NU}           \
    --eta            ${ETA}          \
    --ssim_weight    0.5             \
    --save_dir       /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models_all_classes \
    --pretrain_epochs  100            \
    --svdd_epochs      100            \
    --finetune_epochs  50            \
    --aug_copies     ${AUG_COPIES}   \
    --aug_strength   ${AUG_STRENGTH} \
    --data_dirs      ${DATA_DIRS}    \
    --eval_mvtec_root ${DATA_BASE}

echo "Done: $(date)"
