#!/bin/bash
# experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm
# [[experiments.048-pputida-isoprenol-cgt.scripts.gh_task_split_048]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm
#
# One pinned split of the benchmark task per job, on ONE GilaHyper card. The 031
# program holds the other three, so these jobs are chained with --dependency and
# never run two at a time. Submit from the repository root:
#
#   sbatch --export=ALL,TASK_SPLIT=design_random_s0 \
#       experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm
#   sbatch --dependency=afterany:<jobid> --export=ALL,TASK_SPLIT=dbtl_r1_temporal \
#       experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm
#
# TASK_SPLIT is any column of
# torchcell/tasks/data/pputida-isoprenol-titer-carruthers2025.splits.csv.gz.
# SEED, EPOCHS, PATIENCE, GRAPH_REG, REFIT and EXTRA override the defaults.
#
# The PROTEOME CO-HEAD arm is EXTRA=--proteome-cohead, with PROTEOME_WEIGHT giving
# the weight on the second loss term. The weight is its own variable rather than
# another word inside EXTRA because EXTRA travels inside a comma-separated
# --export list, so a flag with its own argument is better passed as a variable
# than as a value with a space in it.
#
# The configuration is the one the low-data trial ended on
# ([[experiments.048-pputida-isoprenol-cgt.low-data-feasibility-goal]]): the
# POOLED readout, graph-regularization lambda 1e-05 on block 1, dropout 0.1,
# weight decay 1e-4, one-hot gene features. No --flux: the flux readout ranked
# comparably and had negative R-squared on every configuration measured, so the
# metabolic module is an arm of its own rather than the default. One-hot is not a
# choice either, it is the ceiling of the encoder ladder on this genome: 165 of
# the 5,729 KT2440 loci are non-coding and carry no CDS, so every CDS-based
# encoder raises on the first of them.
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH --mem=64g
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=048-task
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/projects/torchcell-scratch/experiments/048-pputida-isoprenol-cgt/slurm/output/%x_%j.out
#SBATCH --error=/scratch/projects/torchcell-scratch/experiments/048-pputida-isoprenol-cgt/slurm/output/%x_%j.out
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torchcell
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export PYTHONPATH="$PWD"
export EXPERIMENT_ROOT="$PWD/experiments"
export NEO4J_URI="${NEO4J_URI:-bolt://localhost:7687}"
export NEO4J_USER="${NEO4J_USER:-neo4j}"
export NEO4J_PASSWORD="${NEO4J_PASSWORD:-torchcell}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONHASHSEED=0

SPLIT="${TASK_SPLIT:?name a pinned split, for example TASK_SPLIT=dbtl_r4_temporal}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-250}"
PATIENCE="${PATIENCE:-30}"
GRAPH_REG="${GRAPH_REG:-1e-05}"
REFIT="${REFIT:---refit}"
PROTEOME_WEIGHT="${PROTEOME_WEIGHT:-1.0}"

echo "host $(hostname)  commit $(git rev-parse --short HEAD)  split ${SPLIT}  seed ${SEED}  $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true

python experiments/048-pputida-isoprenol-cgt/scripts/train_isoprenol_cgt.py \
    --task-split "${SPLIT}" \
    ${REFIT} \
    --seed "${SEED}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --graph-reg-lambda "${GRAPH_REG}" \
    --graph-reg-layer 1 \
    --dropout 0.1 \
    --weight-decay 1e-4 \
    --hidden 96 \
    --layers 2 \
    --heads 6 \
    --batch-size 16 \
    --lr 1e-3 \
    --embeddings one_hot \
    --select-on val_mse \
    --proteome-weight "${PROTEOME_WEIGHT}" \
    --wandb \
    --project torchcell_048-pputida-isoprenol-task \
    --group "${SPLIT}" \
    --tag "${TAG:-pooled}" \
    --results-subdir task_splits \
    ${EXTRA:-}

echo "done $(date)"
