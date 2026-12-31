#!/bin/bash
# experiments/052-ecoli-multitask-cgt/scripts/gh_train_052.slurm
# [[experiments.052-ecoli-multitask-cgt.scripts.gh_train_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/gh_train_052.slurm
#
# One arm, one fold and one seed per job. Submit from the repo root, naming the job:
#
#   sbatch --job-name=052-r01-A6-f0 \
#     --export=ALL,ARM=A6,FOLD=0,SEED=0,TAG=r01 \
#     experiments/052-ecoli-multitask-cgt/scripts/gh_train_052.slurm
#
# ARM (A2..A6) and FOLD are required. SEED (0), TAG (r01) and EXTRA (further trainer
# arguments, e.g. EXTRA="--max-steps 4000 --graph-reg-lambda 0.1") are optional. The
# metabolic module is implied by the arm: A3 and above put it on the forward path, so
# there is no FLUX variable to get wrong.
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH --mem=64g
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/projects/torchcell-scratch/experiments/052-ecoli-multitask-cgt/slurm/output/%x_%j.out
#SBATCH --error=/scratch/projects/torchcell-scratch/experiments/052-ecoli-multitask-cgt/slurm/output/%x_%j.out
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torchcell
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export PYTHONPATH="$PWD"
export EXPERIMENT_ROOT="$PWD/experiments"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONHASHSEED=0
echo "host $(hostname)  commit $(git rev-parse --short HEAD)  arm ${ARM:?set ARM}  fold ${FOLD:?set FOLD}  $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
cd experiments/052-ecoli-multitask-cgt/scripts
# shellcheck disable=SC2086
python train_multitask_052.py --arm "${ARM}" --fold "${FOLD}" \
  --seed "${SEED:-0}" --tag "${TAG:-r01}" --wandb ${EXTRA:-}
echo "done $(date)"
