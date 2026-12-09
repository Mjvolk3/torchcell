#!/bin/bash
#SBATCH --job-name=derived-annotation
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --error=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --no-requeue

# experiments/database/scripts/derived_annotation_liftover.slurm
# [[experiments.database.scripts.derived_annotation_liftover]]
#
# Liftoff runs for the derived-annotation study. CPU only; no GPU is requested.
#
#   MODE=validate  lift the SGD R64-4-1 annotation onto the annotated tier genomes and
#                  S288C itself, default and -polish, and write
#                  experiments/database/results/derived_annotation_validation.{json,csv}
#   MODE=hosts     lift it onto every fetched FASTA-only host
#                  (scripts/provision_yeast_derived_annotation.py lift); needs
#                  REFETCH_DIR, the directory the fetch stage filled
#
#   sbatch --export=ALL,TORCHCELL_SRC=<wt>,MODE=validate \
#       experiments/database/scripts/derived_annotation_liftover.slurm
#   sbatch --export=ALL,TORCHCELL_SRC=<wt>,MODE=hosts,REFETCH_DIR=<dir> \
#       experiments/database/scripts/derived_annotation_liftover.slurm
#
# Liftoff and minimap2 come from their own conda environment (torchcell-liftoff, pinned
# in derived_annotation_liftoff_env.txt) and are called by absolute path; the python
# that reads their output is the torchcell environment's. Every lift gets a new
# directory under WORK_DIR/<job id>/. The interpreter runs with -I because the target
# FASTA files are downloaded data.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate torchcell
set -euo pipefail

TORCHCELL_SRC="${TORCHCELL_SRC:?set TORCHCELL_SRC=<checkout to run>}"
MODE="${MODE:?set MODE=validate or MODE=hosts}"
DEV_DATA_ROOT="${DEV_DATA_ROOT:-/scratch/projects/torchcell-scratch}"
LIFTOFF_ENV="${LIFTOFF_ENV:-$HOME/miniconda3/envs/torchcell-liftoff}"
WORK_DIR="${WORK_DIR:-$DEV_DATA_ROOT/tmp/derived_annotation}/${SLURM_JOB_ID:-nojob}"
THREADS="${SLURM_CPUS_PER_TASK:-1}"

cd "$TORCHCELL_SRC"
echo "Running on $(hostname) at $(date); job ${SLURM_JOB_ID:-nojob}; mode $MODE"
"$LIFTOFF_ENV/bin/liftoff" --version
"$LIFTOFF_ENV/bin/minimap2" --version

run() {
    /usr/bin/time -v python -I -c \
        "import sys; sys.path.insert(0, sys.argv[1]); from $1 import main; raise SystemExit(main(sys.argv[2:]))" \
        "$TORCHCELL_SRC" "${@:2}"
}

case "$MODE" in
validate)
    run experiments.database.scripts.derived_annotation_liftover validate \
        --work-dir "$WORK_DIR" --data-root "$DEV_DATA_ROOT" --threads "$THREADS" \
        --liftoff "$LIFTOFF_ENV/bin/liftoff" --minimap2 "$LIFTOFF_ENV/bin/minimap2"
    ;;
hosts)
    run scripts.provision_yeast_derived_annotation lift \
        --refetch-dir "${REFETCH_DIR:?set REFETCH_DIR=<the fetch directory>}" \
        --work-dir "$WORK_DIR" --data-root "$DEV_DATA_ROOT" --threads "$THREADS" \
        --liftoff "$LIFTOFF_ENV/bin/liftoff" --minimap2 "$LIFTOFF_ENV/bin/minimap2"
    ;;
*)
    echo "unknown MODE $MODE" >&2
    exit 2
    ;;
esac
echo "finished at $(date)"
