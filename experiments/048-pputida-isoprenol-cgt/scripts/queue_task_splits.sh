#!/bin/bash
# experiments/048-pputida-isoprenol-cgt/scripts/queue_task_splits.sh
# [[experiments.048-pputida-isoprenol-cgt.scripts.queue_task_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/queue_task_splits.sh
#
# Deal a list of task splits across LANES independent slurm chains, so exactly
# LANES of them run at a time and no more. Each lane is a serial --dependency
# chain; the lanes do not depend on each other, so slurm runs one job per lane.
#
#   bash experiments/048-pputida-isoprenol-cgt/scripts/queue_task_splits.sh [LANES]
#
# Why a script and not nine sbatch lines by hand: the first chain of this
# campaign was submitted 8 h 48 min after its smoke passed the gate, because
# nothing queued it. A committed launcher is the whole fix -- it submits the
# entire backlog in one call, and it prints the clock so a note can quote the
# submit time instead of inferring it.
#
# WORK is the backlog in priority order, most informative first. Each entry is
# "<split>|<seed>|<extra flags>|<tag>|<extra env>"; the lanes are dealt round
# robin, so the top of the list starts first. An entry whose report already exists
# is skipped, which makes the script safe to re-run after a lane dies.
#
# The fifth field is comma-separated NAME=VALUE pairs appended to the job's
# --export list, for an arm whose flag takes an argument: EXTRA rides inside that
# same comma-separated list, so a flag and its value would have to share one field
# with a space in it. PROTEOME_WEIGHT is the first such arm.
#
# THE SKIP TEST READS THE REPORT, NOT THE QUEUE, so running this twice before the
# first deal finishes submits the same work twice. Measured 2026-12-19: a second
# call 3 seconds after the first duplicated one job (10883 against 10874) before
# the submit limit stopped it, and the duplicate was cancelled by hand. Check
# `squeue -u $USER` for a 048-task backlog before re-running.
set -euo pipefail

LANES="${1:-3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
LAUNCHER=experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm
REPORTS=experiments/048-pputida-isoprenol-cgt/results/task_splits

WORK=(
    # SEEDS AND FLUX, 2026-12-22, the current backlog, four lanes. Seeds 43 and 44
    # of BOTH arms on the twelve paired splits, so a co-head gap is read over three
    # paired seeds instead of one, then the flux readout on the nine splits it has
    # not run on. Seed 43 pairs first, flux second, seed 44 pairs last. Campaign note:
    # [[experiments.048-pputida-isoprenol-cgt.campaigns.2026-12-22-seeds-and-flux]]
    "dbtl_r6_temporal|43|--proteome-cohead|cohead"
    "dbtl_r6_temporal|43||pooled"
    "design_random_s0|43|--proteome-cohead|cohead"
    "design_random_s0|43||pooled"
    "dbtl_r5_temporal|43|--proteome-cohead|cohead"
    "dbtl_r5_temporal|43||pooled"
    "dbtl_r4_temporal|43|--proteome-cohead|cohead"
    "dbtl_r4_temporal|43||pooled"
    "dbtl_r3_temporal|43|--proteome-cohead|cohead"
    "dbtl_r3_temporal|43||pooled"
    "dbtl_r2_temporal|43|--proteome-cohead|cohead"
    "dbtl_r2_temporal|43||pooled"
    "dbtl_r1_temporal|43|--proteome-cohead|cohead"
    "dbtl_r1_temporal|43||pooled"
    "design_random_s1|43|--proteome-cohead|cohead"
    "design_random_s1|43||pooled"
    "design_random_s2|43|--proteome-cohead|cohead"
    "design_random_s2|43||pooled"
    "design_random_s3|43|--proteome-cohead|cohead"
    "design_random_s3|43||pooled"
    "design_random_s4|43|--proteome-cohead|cohead"
    "design_random_s4|43||pooled"
    "screen_gene_similarity_s0|43|--proteome-cohead|cohead"
    "screen_gene_similarity_s0|43||pooled"
    "dbtl_r5_temporal|42|--flux|flux"
    "dbtl_r4_temporal|42|--flux|flux"
    "dbtl_r3_temporal|42|--flux|flux"
    "dbtl_r2_temporal|42|--flux|flux"
    "dbtl_r1_temporal|42|--flux|flux"
    "design_random_s1|42|--flux|flux"
    "design_random_s2|42|--flux|flux"
    "design_random_s3|42|--flux|flux"
    "design_random_s4|42|--flux|flux"
    "dbtl_r6_temporal|44|--proteome-cohead|cohead"
    "dbtl_r6_temporal|44||pooled"
    "design_random_s0|44|--proteome-cohead|cohead"
    "design_random_s0|44||pooled"
    "dbtl_r5_temporal|44|--proteome-cohead|cohead"
    "dbtl_r5_temporal|44||pooled"
    "dbtl_r4_temporal|44|--proteome-cohead|cohead"
    "dbtl_r4_temporal|44||pooled"
    "dbtl_r3_temporal|44|--proteome-cohead|cohead"
    "dbtl_r3_temporal|44||pooled"
    "dbtl_r2_temporal|44|--proteome-cohead|cohead"
    "dbtl_r2_temporal|44||pooled"
    "dbtl_r1_temporal|44|--proteome-cohead|cohead"
    "dbtl_r1_temporal|44||pooled"
    "design_random_s1|44|--proteome-cohead|cohead"
    "design_random_s1|44||pooled"
    "design_random_s2|44|--proteome-cohead|cohead"
    "design_random_s2|44||pooled"
    "design_random_s3|44|--proteome-cohead|cohead"
    "design_random_s3|44||pooled"
    "design_random_s4|44|--proteome-cohead|cohead"
    "design_random_s4|44||pooled"
    "screen_gene_similarity_s0|44|--proteome-cohead|cohead"
    "screen_gene_similarity_s0|44||pooled"
    # THE PROTEOME CO-HEAD ARM, 2026-12-21, the current backlog. Every split here
    # already has a seed-42 `pooled` report, so each run gives the review a paired
    # row: same split, same seed, co-head on against co-head off. The two
    # weight-0.1 entries sit mid-list so at least one of them lands overnight.
    # Campaign note:
    # [[experiments.048-pputida-isoprenol-cgt.campaigns.2026-12-21-proteome-cohead]]
    "design_random_s0|42|--proteome-cohead|cohead"
    "dbtl_r6_temporal|42|--proteome-cohead|cohead"
    "dbtl_r4_temporal|42|--proteome-cohead|cohead"
    "dbtl_r2_temporal|42|--proteome-cohead|cohead"
    "design_random_s1|42|--proteome-cohead|cohead"
    "dbtl_r5_temporal|42|--proteome-cohead|cohead"
    "design_random_s0|42|--proteome-cohead|cohead_w01|PROTEOME_WEIGHT=0.1"
    "dbtl_r6_temporal|42|--proteome-cohead|cohead_w01|PROTEOME_WEIGHT=0.1"
    "dbtl_r3_temporal|42|--proteome-cohead|cohead"
    "dbtl_r1_temporal|42|--proteome-cohead|cohead"
    "design_random_s2|42|--proteome-cohead|cohead"
    "design_random_s3|42|--proteome-cohead|cohead"
    "design_random_s4|42|--proteome-cohead|cohead"
    "screen_gene_similarity_s0|42|--proteome-cohead|cohead"
    # the six forward rounds, the question the campaign itself asked
    "dbtl_r1_temporal|42||pooled"
    "dbtl_r2_temporal|42||pooled"
    "dbtl_r3_temporal|42||pooled"
    "dbtl_r4_temporal|42||pooled"
    "dbtl_r5_temporal|42||pooled"
    "dbtl_r6_temporal|42||pooled"
    # where the indicator baseline cannot score at all, and the widest fold
    "screen_gene_similarity_s0|42||pooled"
    "combo_lgo_PP_0815|42||pooled"
    # does the metabolic module enter a prediction usefully
    "design_random_s0|42|--flux|flux"
    "dbtl_r6_temporal|42|--flux|flux"
    # the second validation variant of the rounds that matter most
    "dbtl_r6_grouped|42||pooled"
    "dbtl_r4_grouped|42||pooled"
    "dbtl_r2_grouped|42||pooled"
    # the INITIALIZATION scatter on this store, which the verdict column borrows
    # from the KG 4.0 trial until these land: one split, three seeds
    "design_random_s0|43||pooled"
    "design_random_s0|44||pooled"
    "dbtl_r6_temporal|43||pooled"
    "dbtl_r6_temporal|44||pooled"
    # the ceiling's split-to-split spread, a different partition each time
    "design_random_s1|42||pooled"
    "design_random_s2|42||pooled"
    "design_random_s3|42||pooled"
    "design_random_s4|42||pooled"
    # the rest of the grouped variants
    "dbtl_r1_grouped|42||pooled"
    "dbtl_r3_grouped|42||pooled"
    "dbtl_r5_grouped|42||pooled"
    # the remaining leave-gene-out folds, widest test set first
    "combo_lgo_PP_0751|42||pooled"
    "combo_lgo_PP_0814|42||pooled"
    "combo_lgo_PP_0813|42||pooled"
    "combo_lgo_PP_0368|42||pooled"
    "combo_lgo_PP_0812|42||pooled"
    "combo_lgo_PP_4189|42||pooled"
    "combo_lgo_PP_1769|42||pooled"
    "combo_lgo_PP_0528|42||pooled"
    "combo_lgo_PP_4191|42||pooled"
    "combo_lgo_PP_1317|42||pooled"
    "combo_lgo_PP_1506|42||pooled"
    "combo_lgo_PP_2136|42||pooled"
    "combo_lgo_PP_4120|42||pooled"
    "combo_lgo_PP_0437|42||pooled"
    "combo_lgo_PP_4192|42||pooled"
)

declare -a LANE_TAIL
for ((lane = 0; lane < LANES; lane++)); do
    LANE_TAIL[lane]=""
done

echo "queueing $((${#WORK[@]})) jobs across ${LANES} lanes at $(date '+%F %T %Z')"
index=0
for entry in "${WORK[@]}"; do
    IFS='|' read -r split seed extra tag env <<<"$entry"
    if [ -f "${REPORTS}/train_${split}_${tag}_seed${seed}.json" ]; then
        echo "  skip ${split} ${tag} seed ${seed}, its report exists"
        continue
    fi
    lane=$((index % LANES))
    args="ALL,TASK_SPLIT=${split},SEED=${seed},TAG=${tag}"
    if [ -n "${extra}" ]; then
        args="${args},EXTRA=${extra}"
    fi
    if [ -n "${env:-}" ]; then
        args="${args},${env}"
    fi
    if [ -z "${LANE_TAIL[lane]}" ]; then
        job=$(sbatch --parsable --export="${args}" "${LAUNCHER}")
    else
        job=$(sbatch --parsable --dependency="afterany:${LANE_TAIL[lane]}" \
            --export="${args}" "${LAUNCHER}")
    fi
    LANE_TAIL[lane]=$job
    printf '  %s  lane %d  %-28s %s %s %s\n' \
        "$job" "$lane" "$split" "$tag" "$extra" "${env:-}"
    index=$((index + 1))
done
echo "lane tails: ${LANE_TAIL[*]}"
