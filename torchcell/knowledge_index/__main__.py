# torchcell/knowledge_index/__main__.py
# [[torchcell.knowledge_index.__main__]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/knowledge_index/__main__.py
"""``python -m torchcell.knowledge_index``: build, search and describe the index.

Run it through ``scripts/knowledge_index.sh``, which supplies an interpreter with
txtai; ``build --dry-run`` and ``info`` need only the torchcell env::

    bash scripts/knowledge_index.sh build
    bash scripts/knowledge_index.sh search "GEO series supplementary tar" --kind loader --source geo -k 5
    bash scripts/knowledge_index.sh info
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from torchcell.knowledge_index.corpus import KINDS, SOURCE_TYPES, collect_corpus
from torchcell.knowledge_index.search_index import (
    DEFAULT_MODEL,
    INDEX_DIRNAME,
    SearchFilters,
    build_index,
    corpus_counts,
    format_hits,
    git_state,
    read_manifest,
    search,
)

REPO = Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    """The ``build`` / ``search`` / ``info`` command line."""
    p = argparse.ArgumentParser(prog="python -m torchcell.knowledge_index")
    p.add_argument(
        "--root", type=Path, help=f"index root (default $DATA_ROOT/{INDEX_DIRNAME})"
    )
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="collect the corpus and embed it")
    b.add_argument("--repo", type=Path, default=REPO, help="tree to index")
    b.add_argument(
        "--raw-root", type=Path, help="raw mirror (default $DATA_ROOT/torchcell-raw)"
    )
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.add_argument(
        "--dry-run", action="store_true", help="print corpus counts, embed nothing"
    )
    s = sub.add_parser("search", help="query the current build")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--kind", choices=KINDS)
    s.add_argument("--source", choices=SOURCE_TYPES)
    s.add_argument("--organism")
    s.add_argument("--key", help="citation key")
    s.add_argument("--phenotype", help="phenotype class name")
    s.add_argument(
        "--all-chunks", action="store_true", help="do not collapse hits per file"
    )
    sub.add_parser("info", help="print the current build's manifest")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run one command; returns the exit status."""
    args = parser().parse_args(argv)
    load_dotenv()
    data_root = Path(os.environ["DATA_ROOT"])
    root: Path = args.root or data_root / INDEX_DIRNAME
    if args.command == "build":
        repo = args.repo.resolve()
        raw_root = args.raw_root or data_root / "torchcell-raw"
        commit, _ = git_state(repo)
        docs = collect_corpus(repo, raw_root, commit)
        files, chunks = corpus_counts(docs)
        for kind in KINDS:
            print(f"{kind}: {files[kind]} files, {chunks[kind]} chunks")
        if not args.dry_run:
            build_dir = build_index(
                docs, root, model=args.model, repo=repo, raw_root=raw_root
            )
            print(f"built {len(docs)} chunks -> {build_dir}")
    elif args.command == "search":
        filters = SearchFilters(
            kind=args.kind,
            sources=args.source,
            organism=args.organism,
            citation_keys=args.key,
            phenotypes=args.phenotype,
        )
        hits = search(
            root, args.query, k=args.k, filters=filters, all_chunks=args.all_chunks
        )
        print(format_hits(hits, args.query))
    else:
        print(read_manifest(root).model_dump_json(indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
