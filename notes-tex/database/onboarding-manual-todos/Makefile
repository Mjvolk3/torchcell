# notes-tex/database/onboarding-manual-todos/Makefile
# [[experiments.database.scripts.onboarding_manual_todos]]
# https://github.com/Mjvolk3/torchcell/tree/main/notes-tex/database/onboarding-manual-todos/Makefile
#
# `make` builds onboarding-manual-todos.pdf; `make check` gates it; `make tables`
# regenerates tables/ from the curated file and the pipeline state; `make publish`
# uploads the build to Zotero under torchcell/notes-tex/database/onboarding-manual-todos
# (our own PDF, the one sanctioned write; owner only).
#
# No ZOTERO_COLLECTION: every paper, supplement and genome is carried as a resolvable
# link in tables/*.tex rather than a \cite, so there is no collection to export and
# `make bib` is not meant to run here. references.bib is an empty placeholder because
# the shared build rules list it as a prerequisite. Same arrangement as
# notes-tex/database/spell-publications.
#
# Never hand-edit anything under tables/. The curated source is
# experiments/database/results/onboarding_manual_todos.json; the script reads
# DATA_ROOT from the repo .env and fails, writing nothing, while the curated file
# disagrees with the pipeline state (see its docstring for the edit-and-rerun loop).

include ../../common/Makefile.common

.PHONY: tables publish publish-dry

tables:
	cd $(REPO) && PYTHONPATH=. $(PYTHON) experiments/database/scripts/onboarding_manual_todos.py

publish: $(DOC).pdf
	cd $(REPO) && $(PYTHON) notes-tex/common/zotero_publish.py notes-tex/database/$(DOC)

publish-dry: $(DOC).pdf
	cd $(REPO) && $(PYTHON) notes-tex/common/zotero_publish.py notes-tex/database/$(DOC) --dry-run
