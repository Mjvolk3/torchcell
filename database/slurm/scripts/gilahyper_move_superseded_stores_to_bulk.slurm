#!/bin/bash
#SBATCH --job-name=move_superseded_stores
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --error=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --no-requeue
# Move the `*.superseded.<timestamp>` copies a store sweep leaves in the dev tree onto
# /bulk while the sweep runs, so /scratch does not fill (2026-10-13: 2,083 copies, 1.9 T,
# filled /scratch mid-sweep). A move, never a delete: every copy stays readable under
# $DEST/<dataset slug>/<name>, and moving it back is the rollback.
#
#   sbatch --export=ALL,WATCH_JOBS=<array job id>[:<job id>...] \
#       database/slurm/scripts/gilahyper_move_superseded_stores_to_bulk.slurm
#
# Only copies whose directory has not changed for MIN_AGE_MIN minutes are moved, so a
# retirement in progress is never touched. The job ends after one last pass once none of
# WATCH_JOBS is in the queue.
set -euo pipefail
: "${WATCH_JOBS:?set WATCH_JOBS=<job id>[:<job id>...], the sweep jobs to outlive}"
DEV_TREE="${DEV_TREE:-/scratch/projects/torchcell-scratch/data/torchcell}"
DEST="${DEST:-/bulk/torchcell-superseded/$(date +%Y-%m-%d)}"
MIN_AGE_MIN="${MIN_AGE_MIN:-10}"
SLEEP_S="${SLEEP_S:-300}"
mkdir -p "$DEST"
echo "Running on $(hostname) at $(date); dev tree $DEV_TREE -> $DEST; watching $WATCH_JOBS"

move_pass() {
    local moved=0
    while IFS= read -r -d '' src; do
        slug=$(basename "$(dirname "$src")")
        mkdir -p "$DEST/$slug"
        mv "$src" "$DEST/$slug/"
        moved=$((moved + 1))
    done < <(find "$DEV_TREE" -mindepth 2 -maxdepth 2 -name '*.superseded.*' -mmin "+$MIN_AGE_MIN" -print0)
    echo "$(date +%H:%M:%S) moved $moved; /scratch free $(df --output=avail -BG /scratch | tail -1 | tr -d ' ')"
}

sweep_running() {
    local id
    for id in ${WATCH_JOBS//:/ }; do
        if squeue -h -j "$id" 2>/dev/null | grep -q .; then return 0; fi
    done
    return 1
}

while sweep_running; do
    move_pass
    sleep "$SLEEP_S"
done
MIN_AGE_MIN=0 move_pass
echo "DONE at $(date); $(du -sh "$DEST" | cut -f1) under $DEST"
