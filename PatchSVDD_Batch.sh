#!/bin/bash
# ==============================================================================
# Hyperparameter sweep for Patch-Based Multi-DSVDD
# Submit with: sbatch PatchSVDD_Batch.sh
#
# Each SLURM array task runs one combination of (K, nu, eta, lambda_r).
# Total jobs = len(K_VALS) * len(NU_VALS) * len(ETA_VALS) * len(LAMBDA_R_VALS)
# ==============================================================================
#SBATCH --job-name=PatchSVDD
#SBATCH --output=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs/PatchSVDD_%A_%a.out
#SBATCH --error=/n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs/PatchSVDD_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0-8           # 1 * 3 * 3 * 1 = 9 combinations (0-indexed)
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=eguzman@g.harvard.edu

# ==============================================================================
# Parameter grids — edit these to change the sweep
# ==============================================================================
K_VALS=(3)
NU_VALS=(0.05 0.1 0.2)
ETA_VALS=(0.1 0.25 0.5)
LAMBDA_R_VALS=(1.0)         # fixed — add more values to sweep this too

# If you add values, update --array and N_* accordingly
N_K=${#K_VALS[@]}           # 3
N_NU=${#NU_VALS[@]}         # 3
N_ETA=${#ETA_VALS[@]}       # 3
N_LR=${#LAMBDA_R_VALS[@]}   # 1
# Total = N_K * N_NU * N_ETA * N_LR = 27

# ==============================================================================
# Decode task ID → parameter combination
# Ordering: K (slowest) → NU → ETA → LAMBDA_R (fastest)
# ==============================================================================
TASK=${SLURM_ARRAY_TASK_ID}

LR_IDX=$(( TASK % N_LR ));         TASK=$(( TASK / N_LR ))
ETA_IDX=$(( TASK % N_ETA ));       TASK=$(( TASK / N_ETA ))
NU_IDX=$(( TASK % N_NU ));         TASK=$(( TASK / N_NU ))
K_IDX=$(( TASK % N_K ))

K=${K_VALS[$K_IDX]}
NU=${NU_VALS[$NU_IDX]}
ETA=${ETA_VALS[$ETA_IDX]}
LAMBDA_R=${LAMBDA_R_VALS[$LR_IDX]}

# ==============================================================================
# Environment
# ==============================================================================
echo "================================================"
echo "Job array:  ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Node:       ${SLURMD_NODENAME}"
echo "Start:      $(date)"
echo "Params:     K=${K}  nu=${NU}  eta=${ETA}  lambda_r=${LAMBDA_R}"
echo "================================================"

module purge
module load Anaconda2/2019.10-fasrc01
conda activate cuda

mkdir -p /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/logs
mkdir -p /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models

# ==============================================================================
# Run
# ==============================================================================
python3 /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Dinov2_PatchSVDD.py \
    --K          ${K}        \
    --nu         ${NU}       \
    --eta        ${ETA}      \
    --lambda_r   ${LAMBDA_R} \
    --save_dir   /n/netscratch/howe_lab_seas/Lab/eguzman/dinov2/Models \
    --latent_dim 128         \
    --pretrain_epochs 10     \
    --svdd_epochs 20

echo "Done: $(date)"
