# notes-tex/multimodal/052-ecoli-multitask-cgt/Makefile
# [[experiments.052-ecoli-multitask-cgt]]
# https://github.com/Mjvolk3/torchcell/tree/main/notes-tex/multimodal/052-ecoli-multitask-cgt/Makefile
#
# `make` builds 052-ecoli-multitask-cgt.pdf; `make check` gates it; `make plots` converts
# the panels from $ASSET_IMAGES_DIR/052-ecoli-multitask-cgt/ into figures/; `make tables`
# reruns the table scripts; `make publish` uploads the build to Zotero under
# torchcell/notes-tex/multimodal/052-ecoli-multitask-cgt (our own PDF, the one sanctioned
# write).
#
# No Zotero collection: the document cites nothing through natbib. Papers are named by
# first author, year and DOI in prose.

include ../../common/Makefile.common

.PHONY: tables publish publish-dry

EXP := experiments/052-ecoli-multitask-cgt/scripts

tables:
	cd $(REPO) && $(PYTHON) $(EXP)/report_tables_query_052.py
	cd $(REPO) && $(PYTHON) $(EXP)/report_tables_structure_052.py
	cd $(REPO) && $(PYTHON) $(EXP)/target_reliability_052.py
	cd $(REPO) && $(PYTHON) $(EXP)/media_exchange_052.py
	cd $(REPO) && $(PYTHON) $(EXP)/kim2013_candidate_052.py
	cd $(REPO) && $(PYTHON) $(EXP)/analyze_r01_052.py
	cd $(REPO) && $(PYTHON) $(EXP)/analyze_r02_052.py
	cd $(REPO) && $(PYTHON) $(EXP)/report_tables_tasks_052.py

publish: $(DOC).pdf
	cd $(REPO) && $(PYTHON) notes-tex/common/zotero_publish.py notes-tex/multimodal/$(DOC)

publish-dry: $(DOC).pdf
	cd $(REPO) && $(PYTHON) notes-tex/common/zotero_publish.py notes-tex/multimodal/$(DOC) --dry-run
