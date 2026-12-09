# torchcell/knowledge_index/__init__.py
# [[torchcell.knowledge_index]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/knowledge_index/__init__.py
"""A local search index over torchcell's dataset know-how.

The corpus is what an agent adding a dataset needs to find how a similar one was
handled: the loaders, their dendron notes, the candidate verdicts, the raw-mirror
manifests (how each file was actually retrieved), the retrieval scripts and the
database policy. ``corpus`` turns those files into chunked, metadata-tagged
documents with no third-party dependency; ``search_index`` embeds them into a
hybrid (dense + BM25) txtai index under ``$DATA_ROOT`` and searches it.

txtai is not a torchcell dependency. ``scripts/knowledge_index.sh`` runs this
package with an interpreter that has it (the thesis env), the same isolation
``scripts/zot_search.sh`` uses for the Zotero index.
"""

from pathlib import Path

AGENT_BRIEF = Path(__file__).with_name("agent_brief.md")
"""The usage brief a pipeline pastes into a stage prompt (about 20 lines)."""
