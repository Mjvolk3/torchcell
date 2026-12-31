#!/bin/bash
# experiments/052-ecoli-multitask-cgt/scripts/gh_query_census_052.slurm
# [[experiments.052-ecoli-multitask-cgt.scripts.gh_query_census_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/gh_query_census_052.slurm
#
# Run the experiment 052 query against the served graph on GilaHyper and write the
# census, READ-ONLY throughout: no write, no container start or stop. Submit from the
# repository root of the 052 worktree:
#
#   sbatch experiments/052-ecoli-multitask-cgt/scripts/gh_query_census_052.slurm
#
# Sizing, from a measured probe (200 Fuhrer rows in 0.7 s, 153 MB): the nine blocks
# return 60,624 admissible records carrying about 10 GB of serialized_data, of which
# 8.4 GB is the Fuhrer block (269 KB of ion values per record against a 456 KB
# reference). Database work never runs as a login-shell process, which is why a
# read-only census is submitted rather than typed. The stream holds one record at a
# time plus one validated reference per dataset arm, so 64 GB and two hours are
# generous.
#SBATCH -p main
#SBATCH --mem=64g
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=052-query-census
#SBATCH --time=02:00:00
#SBATCH --mail-user=mjvolk3@illinois.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/scratch/projects/torchcell-scratch/experiments/052-ecoli-multitask-cgt/slurm/output/%x_%j.out
#SBATCH --error=/scratch/projects/torchcell-scratch/experiments/052-ecoli-multitask-cgt/slurm/output/%x_%j.out
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torchcell
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export PYTHONPATH="$PWD"
echo "host $(hostname)  commit $(git rev-parse --short HEAD)  $(date)"
python experiments/052-ecoli-multitask-cgt/scripts/generate_052_cql.py
python experiments/052-ecoli-multitask-cgt/scripts/query_census_052.py
echo "done $(date)"
