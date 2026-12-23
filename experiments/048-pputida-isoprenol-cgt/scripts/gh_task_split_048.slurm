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
# The hyperparameter axes, each its own variable so a sweep can set it through
# --export without putting a space inside the comma-separated list.
HIDDEN="${HIDDEN:-96}"
LAYERS="${LAYERS:-2}"
HEADS="${HEADS:-6}"
DROPOUT="${DROPOUT:-0.1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EMBEDDINGS="${EMBEDDINGS:-one_hot}"
RESULTS_SUBDIR="${RESULTS_SUBDIR:-task_splits}"
# The training objective. `crps` makes the titer head distributional, with
# QUANTILE_ATOMS values per record, and the checkpoint is then selected on the
# validation CRPS rather than the validation MSE: selecting a distributional
# model on a point score would choose the epoch whose median fits best and
# ignore the spread, which is the whole reason the objective was changed.
# SELECT_ON can still be set explicitly to override that pairing.
LOSS="${LOSS:-mse}"
QUANTILE_ATOMS="${QUANTILE_ATOMS:-32}"
# The proteome co-head's own objective. Empty leaves it at the titer's LOSS, so a
# CRPS run trains BOTH labels under a proper scoring rule. Its own variable, like
# PROTEOME_WEIGHT, because it takes a value and EXTRA travels inside a
# comma-separated --export list.
PROTEOME_LOSS="${PROTEOME_LOSS:-}"
# The metabolic module. WITHOUT this flag the reaction and metabolite stores are
# carried in the cell graph and read by NO part of the forward pass, so a run
# that leaves it off is a plain cell graph transformer and must not be described
# as carrying a metabolic module. Measured previously on this branch: deleting
# every reaction and metabolite store moved the head output by 5.2e-08, which is
# the same-input nondeterminism floor. Set FLUX=--flux to build the flux layer.
FLUX="${FLUX:-}"
# The metabolic module's own capacity axis. The flux layer's hidden width is NOT
# free: it reads the transformer's gene representations, so it is HIDDEN by
# construction. Scaling the metabolic side with the transformer means moving HIDDEN,
# which scales both, and this beside it.
FLUX_REACTION_EMBED="${FLUX_REACTION_EMBED:-16}"
# A free learned row per gene beside the encoder's features. 0 is the encoder alone.
LEARNABLE_EMBEDDING="${LEARNABLE_EMBEDDING:-0}"
if [ "${LOSS}" = "crps" ]; then
    SELECT_ON="${SELECT_ON:-val_crps}"
else
    SELECT_ON="${SELECT_ON:-val_mse}"
fi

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
    --dropout "${DROPOUT}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --hidden "${HIDDEN}" \
    --layers "${LAYERS}" \
    --heads "${HEADS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --embeddings "${EMBEDDINGS}" \
    --loss "${LOSS}" \
    --quantile-atoms "${QUANTILE_ATOMS}" \
    --select-on "${SELECT_ON}" \
    ${FLUX} \
    --flux-reaction-embed "${FLUX_REACTION_EMBED}" \
    --learnable-embedding "${LEARNABLE_EMBEDDING}" \
    ${PROTEOME_LOSS:+--proteome-loss ${PROTEOME_LOSS}} \
    --proteome-weight "${PROTEOME_WEIGHT}" \
    --wandb \
    --project torchcell_048-pputida-isoprenol-task \
    --group "${SPLIT}" \
    --tag "${TAG:-pooled}" \
    --results-subdir "${RESULTS_SUBDIR}" \
    ${EXTRA:-}

echo "done $(date)"
