#!/bin/bash
#SBATCH --job-name=live_rebuild_kg_record
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --error=/scratch/projects/torchcell/database/slurm/output/%j_%x.out
#SBATCH --no-requeue
# The RECORD + ARCHIVE stage of gilahyper_live_rebuild-slurm_docker.slurm, run on its
# own after the swap, with the artifact-reference walk in parallel
# (database/scripts/kg_artifact_refs_parallel.py). The live rebuild's stage 5 walks every
# record of every dataset in one process, about a day for a 90 M experiment store; the
# store is already serving while it runs, but the snapshot, the backup and the ship wait
# on it. This job takes the stage over AFTER the live rebuild job has written the
# manifest (`bootstrapped N datasets`) and has been cancelled inside the serial walk.
#
#   sbatch --export=ALL,TORCHCELL_SRC=<build worktree at the tag>,BUILD_JOB=<live rebuild job>,OUT_TS=<biocypher-out name>,SWAP_TS=<swap stamp>,BUILT_AT=<the bootstrap's --built-at>,SERVED=<node count>,WALKER=<path to kg_artifact_refs_parallel.py> \
#       database/slurm/scripts/gilahyper_record_after_swap.slurm
#
# BUILT_AT is the `admitted_at` every entry of the bootstrapped manifest carries; SERVED
# is the `SERVING <n> nodes` line of the build job; SWAP_TS names
# kg_manifest.json.superseded.<stamp>. Every statement below is the live rebuild's own,
# in its order, with the one walk replaced.
set -euo pipefail
: "${TORCHCELL_SRC:?}" "${BUILD_JOB:?}" "${OUT_TS:?}" "${SWAP_TS:?}" "${BUILT_AT:?}" "${SERVED:?}" "${WALKER:?}"
BUILD_ROOT="${BUILD_ROOT:-/scratch/projects/torchcell}"
DEV_DATA_ROOT="${DEV_DATA_ROOT:-/scratch/projects/torchcell-scratch}"
SERVE_ROOT="${SERVE_ROOT:-/db/database}"
ARCHIVE_ROOT="${ARCHIVE_ROOT:-/bulk/biocypher-out}"
IMAGE="${IMAGE:-michaelvolk/tc-neo4j:5.26.28-browser.1}"
NEO4J_CONTAINER="${NEO4J_CONTAINER:-tc-neo4j-readonly}"
NEO4J_DATABASE=torchcell
CS='cypher-shell -u neo4j -p torchcell'
OUTDIR=/scratch/projects/torchcell/database/slurm/output
KG_MANIFEST="${KG_MANIFEST:-$BUILD_ROOT/database/kg_manifest.json}"
HASHES="$OUTDIR/${BUILD_JOB}_content_hashes.json"
echo "Running on $(hostname) at $(date); job $SLURM_JOB_ID; source $TORCHCELL_SRC ($(git -C "$TORCHCELL_SRC" describe --tags --exact-match))"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torchcell
cd "$TORCHCELL_SRC"
export PYTHONPATH="$TORCHCELL_SRC"
[ -f "$KG_MANIFEST" ] && [ -f "$HASHES" ] || { echo "no $KG_MANIFEST or no $HASHES"; exit 1; }
LIVE=$(docker exec "$NEO4J_CONTAINER" $CS -d "$NEO4J_DATABASE" --format plain "MATCH (n) RETURN count(n);" | tail -1)
[ "$LIVE" = "$SERVED" ] || { echo "the served store holds $LIVE nodes, not $SERVED"; exit 1; }
PREV_VERSION=""
if [ -f "$KG_MANIFEST.superseded.$SWAP_TS" ]; then
    PREV_VERSION=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("version") or "")' "$KG_MANIFEST.superseded.$SWAP_TS")
fi
echo "previous version '${PREV_VERSION}'; built at $BUILT_AT; $SERVED nodes"

echo "---------------- artifact refs, in parallel $(date)"
# Each finished chunk is kept under CHECKPOINT_DIR, so a resubmission of this job after
# an out-of-memory kill walks only what is missing (job 10708 lost 400 chunks without it).
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$BUILD_ROOT/database/artifact_refs_checkpoint/$OUT_TS}"
python "$WALKER" --manifest "$KG_MANIFEST" --data-root "$DEV_DATA_ROOT" \
    --workers "${WALK_WORKERS:-$((SLURM_CPUS_PER_TASK - 4))}" --checkpoint-dir "$CHECKPOINT_DIR"

echo "---------------- stamp, release node, snapshot $(date)"
python -m torchcell.knowledge_graphs.releases stamp --manifest "$KG_MANIFEST" --kind full \
    --built-at "$BUILT_AT" --hashes "$HASHES" ${PREV_VERSION:+--previous-version "$PREV_VERSION"}
docker exec "$NEO4J_CONTAINER" $CS -d system "CALL dbms.setConfigValue('server.databases.writable', '$NEO4J_DATABASE');"
python -m torchcell.knowledge_graphs.releases write-node --manifest "$KG_MANIFEST" --database "$NEO4J_DATABASE" \
    --built-at "$BUILT_AT" --n-nodes "$SERVED"
python -m torchcell.knowledge_graphs.releases snapshot --manifest "$KG_MANIFEST" \
    --built-at "$BUILT_AT" --n-nodes "$SERVED" --repo-root "$TORCHCELL_SRC"
docker exec "$NEO4J_CONTAINER" $CS -d system "CALL dbms.setConfigValue('server.databases.writable', '');"
docker exec "$NEO4J_CONTAINER" $CS -d system \
    "CREATE ALIAS latest IF NOT EXISTS FOR DATABASE $NEO4J_DATABASE; CREATE ALIAS pinned IF NOT EXISTS FOR DATABASE $NEO4J_DATABASE;"
python -m torchcell.knowledge_graphs.releases --repo "$TORCHCELL_SRC" status --label gilahyper

echo "---------------- archive the CSVs $(date)"
docker run --rm --entrypoint bash --user 7474:7474 -v "$SERVE_ROOT/biocypher-out":/src:ro -v "$ARCHIVE_ROOT":/dst "$IMAGE" \
    -c "cp -a /src/$OUT_TS /dst/ && ls -ld /dst/$OUT_TS"
df -h /db /scratch /bulk
echo "DONE at $(date): $SERVED nodes recorded; CSVs archived to $ARCHIVE_ROOT/$OUT_TS"
