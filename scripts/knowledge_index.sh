#!/usr/bin/env bash
# scripts/knowledge_index.sh -- build or search the dataset knowledge index.
#
# Runs `python -m torchcell.knowledge_index` from THIS checkout with an interpreter
# that has txtai. txtai is NOT a torchcell dependency: like scripts/zot_search.sh,
# the thesis conda env (txtai + sentence-transformers + faiss) is used and the
# checkout is put on PYTHONPATH, so nothing is installed into the torchcell env.
# The index lives under $DATA_ROOT/torchcell-knowledge-index (read from .env).
#
# Usage:
#   bash scripts/knowledge_index.sh build                 # collect + embed (CPU, ~minutes)
#   bash scripts/knowledge_index.sh search "<query>" [--kind loader] [--source geo] [-k 5]
#   bash scripts/knowledge_index.sh info                  # manifest of the current build
#
# Defaults: CPU only (CUDA_VISIBLE_DEVICES empty; the cards belong to training) and
# HF_HUB_OFFLINE=1, so the embedding model must already be in the Hugging Face cache
# and nothing is fetched. Overrides: KNOWLEDGE_INDEX_PYTHON, CUDA_VISIBLE_DEVICES,
# HF_HUB_OFFLINE, OMP_NUM_THREADS.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${KNOWLEDGE_INDEX_PYTHON:-$HOME/miniconda3/envs/thesis/bin/python}"
if [[ ! -x "$PY" ]]; then
    echo "knowledge_index: interpreter not found: $PY (set KNOWLEDGE_INDEX_PYTHON)" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-error}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
# -P: do not put the current directory first on sys.path, so a torchcell package in
# whatever checkout the caller stands in cannot shadow this one.
exec "$PY" -P -m torchcell.knowledge_index "$@"
