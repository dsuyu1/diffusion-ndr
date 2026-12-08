#!/bin/bash
# Rotating fold evaluation on CTU-13. Replace every REPLACE value.
# CPU only (tree models). LightGBM in the venv makes this much faster.
#SBATCH --job-name=ndr-cv
#SBATCH --partition=REPLACE_CPU_PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail

cd /REPLACE/ABSOLUTE/PATH/diffusion_ndr
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

python -m tests.test_checks
python -u -m src.run_cv --root . --config configs/ctu13.yaml --run_id "cv-${SLURM_JOB_ID}"
