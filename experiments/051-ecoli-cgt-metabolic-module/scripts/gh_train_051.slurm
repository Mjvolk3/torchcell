#!/bin/bash
# experiments/051-ecoli-cgt-metabolic-module/scripts/gh_train_051.slurm
# [[experiments.051-ecoli-cgt-metabolic-module.scripts.gh_train_051]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/051-ecoli-cgt-metabolic-module/scripts/gh_train_051.slurm
#
# One task, one pinned split and one seed per job. Submit from the repo root:
#
#   sbatch --export=ALL,TASK=ecoli-growth-rate-campos2018,FLUX=1 \
#     experiments/051-ecoli-cgt-metabolic-module/scripts/gh_train_051.slurm
#
# TASK is required. SPLIT (random_s0), SEED (0), TAG (r00), FLUX (0 or 1) and
# EXTRA (further trainer arguments) are optional. FLUX=1 is valid for the two
# single-target tasks only.
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH --mem=64g
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=051-r00-train
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/projects/torchcell-scratch/experiments/051-ecoli-cgt-metabolic-module/slurm/output/%x_%j.out
#SBATCH --error=/scratch/projects/torchcell-scratch/experiments/051-ecoli-cgt-metabolic-module/slurm/output/%x_%j.out
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torchcell
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export PYTHONPATH="$PWD"
export EXPERIMENT_ROOT="$PWD/experiments"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONHASHSEED=0
FLUX_ARG=""
if [ "${FLUX:-0}" = "1" ]; then FLUX_ARG="--flux"; fi
echo "host $(hostname)  commit $(git rev-parse --short HEAD)  task ${TASK:?set TASK}  $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
cd experiments/051-ecoli-cgt-metabolic-module/scripts
# shellcheck disable=SC2086
python train_ecoli_cgt.py --task "${TASK}" --split "${SPLIT:-random_s0}" \
  --seed "${SEED:-0}" --tag "${TAG:-r00}" --wandb ${FLUX_ARG} ${EXTRA:-}
echo "done $(date)"
