#!/bin/bash
# Pilot job template. Replace every REPLACE value with your site's settings.
# The pilot is CPU only, so no GPU is requested here.
#SBATCH --job-name=ndr-pilot
#SBATCH --partition=REPLACE_CPU_PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail

cd /REPLACE/ABSOLUTE/PATH/diffusion_ndr
# module load python/3.11   # uncomment if your site requires a module first
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

python -m tests.test_checks
python -u -m src.run_pilot --root . --config configs/pilot.yaml --run_id "pilot-${SLURM_JOB_ID}"
