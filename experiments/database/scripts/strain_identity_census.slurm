#!/bin/bash
#SBATCH --job-name=strain-identity-census
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --error=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --no-requeue

# experiments/database/scripts/strain_identity_census.slurm
# [[experiments.database.scripts.strain_identity_census]]
#
# The scan half of strain_identity_census.py, CPU only. Every record of every selected
# dev store is streamed through one read-only LMDB cursor (readonly, lock=False); nothing
# under $DEV_DATA_ROOT is written. Each store writes its own shard JSON, so several jobs
# over disjoint size bands never write one file, and a rerun skips the stores whose
# shard exists.
#
#   sbatch --export=ALL,TORCHCELL_SRC=<wt>,SHARD_DIR=<dir>,MIN_GB=0,MAX_GB=10,WORKERS=8 \
#       experiments/database/scripts/strain_identity_census.slurm
#   sbatch --cpus-per-task=2 --export=ALL,TORCHCELL_SRC=<wt>,SHARD_DIR=<dir>,MIN_GB=40,WORKERS=2 \
#       experiments/database/scripts/strain_identity_census.slurm
#
# Variables: TORCHCELL_SRC (the checkout to run, PYTHONPATH), SHARD_DIR (per-store
# results), MIN_GB / MAX_GB (the data.mdb size band), WORKERS (one process per store),
# DEV_DATA_ROOT (/scratch/projects/torchcell-scratch). Memory is per worker: a worker
# holds one store's interned table and its distinct name values, not its records. The
# MaxRSS slurm reports also counts the LMDB pages the kernel has mapped for the cursor
# (file-backed, reclaimable): 30 GB for eight workers on the small band (job 8914).
# `/usr/bin/time -v` prints the max RSS of the parent.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate torchcell
set -euo pipefail

TORCHCELL_SRC="${TORCHCELL_SRC:?set TORCHCELL_SRC=<checkout to run>}"
SHARD_DIR="${SHARD_DIR:?set SHARD_DIR=<directory for the per-store shards>}"
DEV_DATA_ROOT="${DEV_DATA_ROOT:-/scratch/projects/torchcell-scratch}"
MIN_GB="${MIN_GB:-0}"
MAX_GB="${MAX_GB:-1000000}"
WORKERS="${WORKERS:-8}"

cd "$TORCHCELL_SRC"
export PYTHONPATH="$TORCHCELL_SRC"

echo "Running on $(hostname) at $(date); job ${SLURM_JOB_ID:-nojob}"
echo "stores of $MIN_GB to $MAX_GB GB under $DEV_DATA_ROOT; shards in $SHARD_DIR"

/usr/bin/time -v python experiments/database/scripts/strain_identity_census.py scan \
    --data-root "$DEV_DATA_ROOT" --shard-dir "$SHARD_DIR" \
    --workers "$WORKERS" --min-gb "$MIN_GB" --max-gb "$MAX_GB"

echo "scan finished at $(date)"
