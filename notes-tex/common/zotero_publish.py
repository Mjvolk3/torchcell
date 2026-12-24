#!/usr/bin/env python
# notes-tex/common/zotero_publish.py
# [[notes-tex.common.zotero_publish]]
# https://github.com/Mjvolk3/torchcell/tree/main/notes-tex/common/zotero_publish.py
"""Publish a built LaTeX PDF into the personal Zotero library for review.

Why Zotero and not a shared folder: the point is *annotation*. Zotero's reader
keeps highlights and comments attached to a specific PDF attachment, so a comment
always refers to the exact rendering it was made on. That is the property we want
from a review copy -- a note saying "this number is wrong" is meaningless unless
you can tell which build it was made against.

Layout, which is DERIVED from the repo path rather than invented::

    repo    <dir>/<pdf>.pdf
    zotero  torchcell / <every directory on the way down>   <- an index at each level
            torchcell / <dir leaf>                          <- that document and its versions

    notes-tex/wet-lab/024-perturb-seq-costing/024-perturb-seq-costing.pdf
      -> torchcell / notes-tex / wet-lab / 024-perturb-seq-costing
    paper/nature-biotech/editing-nature-biotech.pdf
      -> torchcell / paper / nature-biotech

so there is never a question of which Zotero collection a document belongs in.

notes-tex documents live one group below ``notes-tex/``: ``notes-tex/<group>/<slug>/``,
where the group names the research program (``trigenic``, ``multimodal``,
``metabolism``, ``wet-lab``, ``database``, ``systems``). The flat layout outgrew
itself at thirty-odd documents, and a group is one more derived collection, not a
configured one: move the directory and the Zotero path follows. A document given
as a bare ``<slug>`` is found on disk under ``notes-tex/*/<slug>``; a flat
``notes-tex/<slug>`` is refused, because publishing from the old layout would file
the build beside its own history rather than into it.
The topic collections (``torchcell / torchcell-topics / *``) hold OTHER people's
papers; these trees hold ours. Keeping the two apart is what stops a draft from
being mistaken for literature when the bibliography is rebuilt.

That separation has already been load-bearing once. Two Zotero collections were
named ``microbe-perturb-seq``: this script's publication collection, and the
topic collection that feeds ``make bib``. Renaming the wrong one would have
broken the bibliography. Derive the path from the repo, never from a name that
happens to match.

The document is filed in EVERY collection on its path, deliberately: the leaf, its
group, and the flat ``notes-tex`` index above that. Zotero does not show a
sub-collection's items in its parent unless the reader has turned on View ->
Show Items from Subcollections, so filing only into the leaf makes the parent
look empty -- which is exactly what happened the first time this ran. An item may
belong to any number of collections and its file is stored once, so the cost is
nil; the group becomes the index of one program's documents and ``notes-tex``
stays the index of every document.

The group layer was added after thirty-odd documents had been published flat.
``zotero_regroup.py`` moved each existing collection under its group and rewrote
the Doc Key marker to the grouped path, so no version history was orphaned. A
collection still sitting flat under ``notes-tex`` (a document published from a
branch that has not rebased onto the grouped layout) is detected here and
refused with a pointer to that script, rather than silently given a second,
empty collection under the group.

Versioning. Each publish creates one child attachment named::

    <doc>_<YYYY-MM-DD-HH-MM-SS>_<sha256[:8]>.pdf

Both halves earn their place. The timestamp is what a human sorts by; the hash is
what actually identifies the bytes, and it is the same identifier the repo's
provenance rule uses everywhere else -- the stored artifact plus its sha256 is
canonical. Given both, a comment on "the 2026-08-21 build" can be traced to an
exact file, and re-running with unchanged content is detected as a duplicate
rather than piling up near-identical PDFs.

Dedupe by hash only works because the build is reproducible, and it was not until
this script needed it: hyperref writes a wall-clock ``/CreationDate`` into a
compressed object stream, so two builds of identical sources used to differ. The
fix is ``SOURCE_DATE_EPOCH`` in ``Makefile.common``, pinned to the newest source
mtime. Measured, not assumed: two forced rebuilds now produce the same sha256.

So a re-run of ``make`` with nothing edited is recognised as the same version and
skipped, while any real edit produces a new hash. Do not "simplify" that Makefile
line away -- versioning here rests on it.

Provenance is written into the parent item's ``extra`` field: the git commit and
branch the build came from. A reviewer who finds a problem can go from the Zotero
item to the exact source state without asking anyone.

Authorship. A notes-tex document is drafted with AI assistance, and its Zotero
item says so: the creator is the single name ``volk-ai``, whatever ``\\author``
the PDF prints. That keeps these items apart from the owner's own writing when
the library is filtered or sorted by author. The label is not permanent. Once a
document is final (every section green, no review markup left) and the owner
says so, ``--final-author`` records the PDF's own authors instead and writes
``Authorship: final`` into ``extra``, so later publishes keep them. Never pass
``--final-author`` on your own judgment: ask the owner at finalization.
``--relabel-ai-author`` applies the label to every notes-tex item already in
the library that is not marked final. The manuscript (``paper/``) and the
thesis repo's documents keep the authors their PDFs print.

Credentials via repo-root ``.env`` (``ZOTERO_USER_ID``, ``ZOTERO_API_KEY``). The
key needs user-library write and file access; ``--dry-run`` needs neither beyond
read.

Usage::

    # a notes-tex document: a bare name is found under notes-tex/<group>/<name>
    python notes-tex/common/zotero_publish.py 024-perturb-seq-costing --dry-run
    python notes-tex/common/zotero_publish.py 024-perturb-seq-costing
    python notes-tex/common/zotero_publish.py 024-perturb-seq-costing --list
    python notes-tex/common/zotero_publish.py notes-tex/wet-lab/024-perturb-seq-costing

    # the manuscript: a repo-relative directory, a named PDF, and the tex that
    # actually declares the title
    python notes-tex/common/zotero_publish.py paper/nature-biotech \\
        --pdf editing-nature-biotech --tex sections/frontmatter.tex

``--tex`` is explicit rather than discovered. Searching the directory for the one
file containing ``\\title`` finds two in paper/nature-biotech, because the stock
``sn-article.tex`` sample carries a placeholder title, and a rule that silently
picks one of two is worse than a flag that has to be written down.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import os.path as osp
import re
import shutil
import subprocess
import sys
import tempfile

from dotenv import load_dotenv
from pydantic import BaseModel
from pyzotero import zotero
from pyzotero.zotero import Zupload

# The document trees live beside the topic tree, under the same `torchcell` root.
ROOT_COLLECTION = "torchcell"

# A bare name with no slash is a notes-tex document, found on disk under
# notes-tex/<group>/<name>. The key IS the repo-relative directory, so
# `024-perturb-seq-costing` and `notes-tex/wet-lab/024-perturb-seq-costing`
# resolve to the same key and the same parent item.
DEFAULT_PARENT_DIR = "notes-tex"
# The shared machinery directory, the one child of notes-tex that is not a group.
COMMON_DIR = "common"
# notes-tex / <group> / <slug>: the depth every notes-tex document has.
NOTES_TEX_DEPTH = 3

# Marker written into the parent item's `extra`, and the key this script matches
# on when deciding whether a parent already exists. Matching on the title would
# break the moment someone edits the title in Zotero.
DOC_KEY_PREFIX = "Doc Key:"

# The creator a notes-tex item carries until the owner declares the document final.
AI_AUTHOR = "volk-ai"
# Written into `extra` by --final-author; a publish that finds it keeps the PDF's
# own authors on the item.
AUTHORSHIP_FINAL = "Authorship: final"
# Doc keys the AI label applies to: notes-tex documents, and the Dendron notes that
# were published into torchcell/notes-tex before the documents moved to notes-tex/.
AI_AUTHOR_DOC_PREFIXES = ("notes-tex/", "notes/")


class BuiltDoc(BaseModel):
    """A built PDF and everything needed to identify it later."""

    doc_dir: str  # repo-relative, e.g. "notes-tex/024-..." or "paper/nature-biotech"
    pdf_stem: str  # "<doc>", "<doc>-clean", "editing-<doc>", "submission", ...
    pdf_path: str
    title: str
    subtitle: str | None
    authors: list[tuple[str, str]]  # (first, last), in document order
    sha256: str
    n_bytes: int
    git_commit: str
    git_branch: str
    built_at: str  # YYYY-MM-DD-HH-MM-SS, local

    @property
    def doc(self) -> str:
        """Leaf directory name, which is also the Zotero collection name."""
        return self.doc_dir.rsplit("/", 1)[-1]

    @property
    def collection_path(self) -> list[str]:
        """Collection names from the root down, derived from the repo path."""
        return self.doc_dir.split("/")

    @property
    def doc_key(self) -> str:
        return self.doc_dir

    @property
    def filename(self) -> str:
        # The PDF stem is part of the name whenever it is not the document's own
        # default build. A draft and a share build, or an editing and a submission
        # build, are different bytes and different sha256, so without it the two
        # sort together and a reviewer cannot tell which one they are commenting
        # on.
        #
        # Two spellings of "the default build" are stripped, and both have to be:
        # notes-tex documents used to build `main.pdf` and now build
        # `<doc>.pdf` (see Makefile.common). Stripping both keeps every
        # already-published filename byte-identical across that rename, so the
        # version history of a collection stays one sequence rather than
        # splitting at the day the document was renamed.
        stem = self.pdf_stem
        for base in (self.doc, "main"):
            if stem == base:
                stem = ""
                break
            if stem.startswith(f"{base}-"):
                # Slicing off only the base keeps the hyphen that followed it.
                stem = stem[len(base):]
                break
            if stem.endswith(f"-{base}"):
                # The manuscript's editing view is `editing-nature-biotech.pdf`: the
                # document name rides in the filename so the PDF can be found by
                # name among the many `editing.pdf` builds in notes-tex. Dropping
                # the suffix here keeps the attachment named
                # `nature-biotech-editing_...`, byte-identical to the names
                # published before the rename, so the version history stays one
                # sequence.
                stem = stem[: -len(base) - 1]
                break
        # A stem that is neither the default build nor prefixed by it survives
        # whole and still needs its own separator. The manuscript is the case
        # that exercises this: its stems are `editing` and `submission`, which
        # match neither `nature-biotech` nor `main`, and without this the name
        # ran together as `nature-biotechediting_...`.
        if stem and not stem.startswith("-"):
            stem = f"-{stem}"
        return f"{self.doc}{stem}_{self.built_at}_{self.sha256[:8]}.pdf"

    @property
    def full_title(self) -> str:
        return f"{self.title}: {self.subtitle}" if self.subtitle else self.title

    def extra_field(self, final: bool = False) -> str:
        lines = [
            f"{DOC_KEY_PREFIX} {self.doc_key}",
            f"Git Commit: {self.git_commit}",
            f"Git Branch: {self.git_branch}",
        ]
        if final:
            lines.append(AUTHORSHIP_FINAL)
        return "\n".join(lines)

    def creators(self, final: bool) -> list[dict[str, str]]:
        """The Zotero creators: `volk-ai` for a notes-tex document not yet final."""
        if ai_authored(self.doc_key) and not final:
            return [ai_creator()]
        return [
            {"creatorType": "author", "firstName": first, "lastName": last}
            for first, last in self.authors
        ]


def ai_authored(doc_key: str) -> bool:
    """Whether a doc key names a notes-tex document, which takes the AI label."""
    return doc_key.startswith(AI_AUTHOR_DOC_PREFIXES)


def ai_creator() -> dict[str, str]:
    """The single-name creator `volk-ai`."""
    return {"creatorType": "author", "name": AI_AUTHOR}


def is_final(extra: str) -> bool:
    """Whether an item's `extra` carries the owner's finalization marker."""
    return AUTHORSHIP_FINAL in extra.splitlines()


def _git(repo: str, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", repo, *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def notes_tex_groups(repo: str) -> dict[str, str]:
    """``{slug: group}`` for every document directory under ``notes-tex/<group>/``.

    Read from the tree, which is the only place the grouping is declared. The
    ``common`` directory is machinery, not a group, and is skipped.
    """
    base = osp.join(repo, DEFAULT_PARENT_DIR)
    out: dict[str, str] = {}
    for group in sorted(os.listdir(base)):
        gdir = osp.join(base, group)
        if group == COMMON_DIR or not osp.isdir(gdir):
            continue
        for slug in sorted(os.listdir(gdir)):
            if osp.isdir(osp.join(gdir, slug)):
                if slug in out:
                    sys.exit(f"{slug} is under both {out[slug]}/ and {group}/; a slug "
                             f"names one document.")
                out[slug] = group
    return out


def resolve_doc_dir(repo: str, doc: str) -> str:
    """The repo-relative document directory for what was typed on the command line.

    A bare name is a notes-tex slug and is looked up under ``notes-tex/*/``. A
    ``notes-tex/...`` path must be the grouped form, ``notes-tex/<group>/<slug>``:
    the flat form is refused rather than resolved, since a flat path is what a
    branch that predates the group layer would pass, and publishing it would file
    the build into a fresh flat collection beside the document's real history.
    Any other path (``paper/nature-biotech``) is taken as written.
    """
    rel = doc.strip("/")
    if "/" not in rel:
        groups = notes_tex_groups(repo)
        if rel not in groups:
            sys.exit(f"no {DEFAULT_PARENT_DIR}/<group>/{rel}/ directory. Documents live "
                     f"one group below {DEFAULT_PARENT_DIR}/; known: "
                     f"{', '.join(sorted(groups)) or 'none'}.")
        return f"{DEFAULT_PARENT_DIR}/{groups[rel]}/{rel}"
    parts = rel.split("/")
    if parts[0] == DEFAULT_PARENT_DIR:
        if len(parts) != NOTES_TEX_DEPTH or parts[1] == COMMON_DIR:
            sys.exit(f"{rel} is not a {DEFAULT_PARENT_DIR}/<group>/<slug> directory. "
                     f"notes-tex documents live one group below {DEFAULT_PARENT_DIR}/ "
                     f"(move the directory under its group, then publish).")
    return rel


def _braced(src: str, open_idx: int) -> str:
    """Contents of the balanced {...} group starting at ``open_idx``.

    A regex cannot do this: the manuscript's title carries a nested macro
    (``\\cb{14/15 words}``), so a non-greedy match stops at the inner brace and a
    greedy one runs to the end of the file.
    """
    depth, out = 0, []
    for i in range(open_idx, len(src)):
        c = src[i]
        if c == "{":
            depth += 1
            if depth == 1:
                continue
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
        out.append(c)
    sys.exit(f"unbalanced {{}} after position {open_idx}")


def _parse_title(tex_path: str) -> tuple[str, str | None, list[tuple[str, str]]]:
    """Pull title / subtitle / author out of the tex that declares them.

    Read from the source rather than passed on the command line: a title typed
    into a flag drifts from the one on the page, and then the Zotero item names a
    document that no longer exists under that name.

    Two dialects are supported, dispatched on what the file actually contains
    rather than tried in turn:

    * ``notes-tex`` documents, which use plain ``\\title{Title\\\\ {\\large Sub}}``
      and ``\\author{Name}``.
    * the ``sn-jnl`` manuscript, which uses ``\\title[short]{long}`` and one
      ``\\author*[affils]{\\fnm{First} \\sur{Last}}`` per author.
    """
    src = open(tex_path, encoding="utf-8").read()

    m = re.search(r"\\title\s*(\[[^\]]*\])?\s*\{", src)
    if not m:
        sys.exit(f"no \\title found in {tex_path}")
    raw = _braced(src, m.end() - 1)

    # Editing-only annotation macros never belong in a bibliographic title.
    raw = re.sub(r"\\cb\{[^}]*\}", "", raw)
    raw = re.sub(r"\\vspace\{[^}]*\}", "", raw)
    raw = re.sub(r"\{\\large\s*", "", raw)
    # Font commands are unwrapped rather than deleted, since a title may set an
    # organism name in italic and the braces are stripped below: without this,
    # `\textit{S. cerevisiae}` reaches Zotero as `\textitS. cerevisiae`.
    raw = re.sub(r"\\(?:textit|textbf|emph|org|gene)\s*\{", "{", raw)
    raw = raw.replace("\\\\", "\x00").replace("}", "").replace("{", "")
    # Collapse whitespace PER LINE. Doing it across the whole string eats the
    # title/subtitle break and silently yields one run-on title.
    parts = [" ".join(p.split()) for p in raw.split("\x00")]
    lines = [p for p in parts if p]
    title = lines[0]
    subtitle = lines[1] if len(lines) > 1 else None

    # Returned as (first, last) pairs rather than one joined string. Joining and
    # re-splitting on whitespace is what the single-author version did, and on a
    # three-author manuscript it yields the first author's given name beside the
    # last author's surname.
    if "\\fnm{" in src:
        authors = [
            (f.strip(), l.strip())
            for f, l in re.findall(r"\\fnm\{([^}]*)\}\s*\\sur\{([^}]*)\}", src)
        ]
    else:
        a = re.search(r"\\author\{([^}]*)\}", src)
        parts = a.group(1).split() if a else []
        authors = [(" ".join(parts[:-1]), parts[-1])] if parts else []
    return title, subtitle, authors


def load_built_doc(repo: str, rel_dir: str, pdf_stem: str, tex_rel: str) -> BuiltDoc:
    """Load a built PDF given a repo-relative directory and a PDF stem.

    ``<doc>.pdf`` carries the status chips and provenance flags and is the right
    thing to review in-group; ``<doc>-clean.pdf`` is what leaves the group. For the
    manuscript the same distinction is ``editing-nature-biotech`` against ``submission``.
    """
    doc_dir = osp.join(repo, rel_dir)
    if not osp.isdir(doc_dir):
        sys.exit(f"{doc_dir} is not a directory.")
    pdf = osp.join(doc_dir, f"{pdf_stem}.pdf")
    tex = osp.join(doc_dir, tex_rel)
    if not osp.exists(pdf):
        sys.exit(f"{pdf} does not exist -- build it first.")
    if not osp.exists(tex):
        sys.exit(f"{tex} does not exist -- pass --tex with the file declaring \\title.")

    raw = open(pdf, "rb").read()
    title, subtitle, authors = _parse_title(tex)
    # --untracked-files=no on purpose. `scratch.*` notes and their rendered
    # PDFs are untracked BY RULE and never committable, so counting untracked
    # files here marked every build from the primary checkout "-dirty" and the
    # flag stopped meaning anything. What the provenance stamp needs to say is
    # "were there uncommitted TRACKED changes in the build inputs", which is
    # this.
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no") != ""
    commit = _git(repo, "rev-parse", "HEAD")[:12] + ("-dirty" if dirty else "")

    return BuiltDoc(
        doc_dir=rel_dir,
        pdf_stem=pdf_stem,
        pdf_path=pdf,
        title=title,
        subtitle=subtitle,
        authors=authors,
        sha256=hashlib.sha256(raw).hexdigest(),
        n_bytes=len(raw),
        git_commit=commit,
        git_branch=_git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        built_at=datetime.datetime.fromtimestamp(osp.getmtime(pdf)).strftime(
            "%Y-%m-%d-%H-%M-%S"
        ),
    )


def refresh_provenance(
    zot: zotero.Zotero, parent: dict, built: BuiltDoc, final: bool = False
) -> None:
    """Point the parent item at the build the top attachment came from.

    The creators are set here too, so an item created before the `volk-ai` label
    existed takes it on its next publish, and `--final-author` takes effect even
    when the bytes are unchanged.

    Both the upload path and the identical-bytes path call this: the stamp is a
    property of the SOURCE, not of the file, so it can go stale even when nothing
    was uploaded.
    """
    item = parent if parent.get("data") else zot.item(parent["key"])
    was = item["data"].get("extra", "")
    final = final or is_final(was)
    creators_were = item["data"].get("creators", [])
    item["data"]["extra"] = built.extra_field(final)
    item["data"]["creators"] = built.creators(final)
    item["data"]["date"] = built.built_at[:10]
    if item["data"]["creators"] != creators_were:
        names = "; ".join(
            c.get("name") or f"{c['firstName']} {c['lastName']}"
            for c in item["data"]["creators"]
        )
        print(f"  author recorded as {names}")
    if item["data"]["extra"] == was and item["data"]["creators"] == creators_were:
        print(f"  parent provenance already current -> {built.git_branch} @ {built.git_commit}")
        return
    zot.update_item(item)
    print(f"  parent provenance updated -> {built.git_branch} @ {built.git_commit}")


def find_collection(zot: zotero.Zotero, name: str, parent: str | None) -> str | None:
    """Find a LIVE collection by name under a given parent (None = top level).

    Trashed collections are skipped, and that is not a detail. `zot.collections()`
    returns collections that are in the Zotero trash, carrying `deleted: True` in
    their data, while the Zotero client hides them. Without this filter the script
    happily files a document into a deleted collection: the API reports success,
    every lookup afterwards resolves, and the document is invisible in the client
    with no error anywhere to explain why.

    That is exactly what happened on 2026.08.25. `torchcell/paper` had been trashed
    at some earlier point, this function found it, `ensure_collection` reused it
    rather than creating a live one, and the manuscript was published into a
    subtree nobody could see. It read as a sync failure for some time, which is the
    expensive part: the symptom points at the client, and the cause is here.
    """
    for c in zot.everything(zot.collections()):
        d = c["data"]
        if d.get("deleted"):
            continue
        if d["name"] == name and (d.get("parentCollection") or None) == parent:
            return c["key"]
    return None


def ensure_collection(
    zot: zotero.Zotero, name: str, parent: str | None, dry: bool
) -> str | None:
    key = find_collection(zot, name, parent)
    if key:
        return key
    if dry:
        print(f"  [dry-run] would create collection {name!r}")
        return None
    payload: dict = {"name": name}
    if parent:
        payload["parentCollection"] = parent
    resp = zot.create_collections([payload])
    key = resp["successful"]["0"]["key"]
    print(f"  created collection {name!r} ({key})")
    return key


def refuse_flat_legacy(zot: zotero.Zotero, root: str, built: BuiltDoc) -> None:
    """Stop if this document's collection still sits flat under ``notes-tex``.

    Before the group layer every document published into
    ``torchcell/notes-tex/<slug>``. ``zotero_regroup.py`` moves those under their
    group and rewrites the Doc Key; a collection that is still flat belongs to a
    document that script has not been told about (typically one that only exists
    in an unlanded worktree). Creating ``notes-tex/<group>/<slug>`` beside it would
    split the version history in two, so this is a refusal, not a fallback.
    """
    path = built.collection_path
    if path[0] != DEFAULT_PARENT_DIR or len(path) != NOTES_TEX_DEPTH:
        return
    index = find_collection(zot, DEFAULT_PARENT_DIR, root)
    if not index:
        return
    flat = find_collection(zot, built.doc, index)
    if flat:
        sys.exit(
            f"{ROOT_COLLECTION}/{DEFAULT_PARENT_DIR}/{built.doc} ({flat}) still sits "
            f"flat under {DEFAULT_PARENT_DIR}, from before the group layer. Move it "
            f"first so its versions stay in one place:\n"
            f"  python notes-tex/common/zotero_regroup.py --assign "
            f"{built.doc}={path[1]} --dry-run"
        )


def find_parent_item(zot: zotero.Zotero, coll: str, doc_key: str) -> dict | None:
    for it in zot.everything(zot.collection_items_top(coll)):
        if f"{DOC_KEY_PREFIX} {doc_key}" in it["data"].get("extra", ""):
            return it
    return None


def existing_hashes(zot: zotero.Zotero, parent_key: str) -> dict[str, str]:
    """sha8 -> attachment filename, read back off the child attachments.

    Taken from the FILENAME rather than by downloading each attachment and
    hashing it. The filename is written by this script and is the only thing that
    survives into the Zotero UI, so if the two ever disagree the filename is what
    a human would go by.

    Every page of children is read (`everything`): pyzotero returns at most 100
    rows per request, so past 100 versions a first-page read would miss an
    existing build and upload it again as new (issue #563).
    """
    out = {}
    for ch in zot.everything(zot.children(parent_key)):
        d = ch["data"]
        fn = d.get("filename") or d.get("title") or ""
        m = re.search(r"_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})_([0-9a-f]{8})\.pdf$", fn)
        if m:
            out[m.group(2)] = fn
    return out


def relabel_ai_author(zot: zotero.Zotero, dry: bool) -> None:
    """Record `volk-ai` on every notes-tex item that is not marked final.

    Walks every live collection under torchcell/notes-tex and takes the items this
    script published, which are the ones carrying a notes-tex doc key in `extra`.
    """
    root = find_collection(zot, ROOT_COLLECTION, None)
    top = find_collection(zot, DEFAULT_PARENT_DIR, root) if root else None
    if not top:
        sys.exit(f"no {ROOT_COLLECTION}/{DEFAULT_PARENT_DIR} collection.")
    live = [c["data"] for c in zot.everything(zot.collections()) if not c["data"].get("deleted")]
    tree, grew = {top}, True
    while grew:
        below = {c["key"] for c in live if c.get("parentCollection") in tree}
        grew = not below <= tree
        tree |= below
    items: dict[str, dict] = {}
    for coll in sorted(tree):
        for it in zot.everything(zot.collection_items_top(coll)):
            items[it["key"]] = it
    changed = kept = final = 0
    for key, it in sorted(items.items()):
        extra = it["data"].get("extra", "")
        keys = [ln[len(DOC_KEY_PREFIX):].strip() for ln in extra.splitlines()
                if ln.startswith(DOC_KEY_PREFIX)]
        if not keys or not ai_authored(keys[0]):
            continue
        if is_final(extra):
            final += 1
            continue
        if it["data"].get("creators") == [ai_creator()]:
            kept += 1
            continue
        changed += 1
        print(f"  {key}  {keys[0]}" + ("  [dry-run]" if dry else ""))
        if not dry:
            it["data"]["creators"] = [ai_creator()]
            zot.update_item(it)
    verb = "would change" if dry else "changed"
    print(f"{verb} {changed}; already {AI_AUTHOR} {kept}; marked final {final}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("doc", nargs="?", help="repo-relative document directory, e.g. "
                                "paper/nature-biotech or notes-tex/<group>/<slug>; "
                                "a bare name is found under notes-tex/*/<name>")
    ap.add_argument("--pdf", default=None, metavar="STEM",
                    help="PDF stem to publish (default: the document directory's "
                         "own name, which is what its Makefile builds). "
                         "e.g. editing-nature-biotech")
    ap.add_argument("--tex", default=None, metavar="PATH",
                    help="document-relative tex declaring \\title (default: "
                         "<STEM>.tex). e.g. sections/frontmatter.tex")
    ap.add_argument("--dry-run", action="store_true", help="preview, upload nothing")
    ap.add_argument("--clean", action="store_true",
                    help="shorthand for --pdf <doc>-clean, the share view")
    ap.add_argument("--list", action="store_true", help="list published versions and exit")
    ap.add_argument("--final-author", action="store_true",
                    help="the owner has declared this notes-tex document final: "
                         f"record the PDF's own authors in place of {AI_AUTHOR}")
    ap.add_argument("--relabel-ai-author", action="store_true",
                    help=f"record {AI_AUTHOR} on every notes-tex item not marked "
                         "final, and exit (takes no document)")
    args = ap.parse_args()
    if bool(args.doc) == args.relabel_ai_author:
        ap.error("pass a document, or --relabel-ai-author alone")

    common_dir = osp.dirname(osp.abspath(__file__))
    repo = _git(common_dir, "rev-parse", "--show-toplevel")
    load_dotenv(osp.join(repo, ".env"))
    load_dotenv()

    user_id, api_key = os.getenv("ZOTERO_USER_ID"), os.getenv("ZOTERO_API_KEY")
    if not (user_id and api_key):
        sys.exit("Set ZOTERO_USER_ID and ZOTERO_API_KEY in repo-root .env.")
    zot = zotero.Zotero(user_id, "user", api_key)

    if args.relabel_ai_author:
        relabel_ai_author(zot, args.dry_run)
        return

    if args.clean and args.pdf:
        sys.exit("--clean and --pdf say the same thing; pass only one.")
    rel_dir = resolve_doc_dir(repo, args.doc)
    # The default stem is the document directory's own name, because that is what
    # Makefile.common builds: notes-tex/database/eqtl-data-model -> eqtl-data-model.pdf.
    # paper/nature-biotech has no such default build and always passes --pdf.
    leaf = rel_dir.rsplit("/", 1)[-1]
    pdf_stem = args.pdf or (f"{leaf}-clean" if args.clean else leaf)
    tex_rel = args.tex or f"{pdf_stem}.tex"

    built = load_built_doc(repo, rel_dir, pdf_stem, tex_rel)
    print(f"{built.full_title}")
    print(f"  {built.pdf_path}")
    print(f"  {built.n_bytes:,} bytes  sha256 {built.sha256}")
    print(f"  built {built.built_at}  from {built.git_branch} @ {built.git_commit}")
    print(f"  -> {built.filename}\n")

    root = find_collection(zot, ROOT_COLLECTION, None)
    if not root:
        sys.exit(f"no top-level {ROOT_COLLECTION!r} collection in the personal library.")
    refuse_flat_legacy(zot, root, built)

    # Walk the repo path down, creating what is missing. `chain` holds every
    # collection below the root so the item can be filed into each index as well
    # as the leaf; `coll` ends up as the leaf.
    chain: list[str] = []
    coll: str | None = root
    for name in built.collection_path:
        coll = ensure_collection(zot, name, coll, args.dry_run)
        if not coll:
            break
        chain.append(coll)
    if coll:
        print(f"  collection {ROOT_COLLECTION}/{'/'.join(built.collection_path)} = {coll}")

    parent = find_parent_item(zot, coll, built.doc_key) if coll else None

    if args.list:
        if not parent:
            print("\nnothing published yet.")
            return
        print(f"\npublished versions of {built.doc}:")
        for sha8, fn in sorted(existing_hashes(zot, parent["key"]).items(), key=lambda x: x[1]):
            here = "  <- current build" if sha8 == built.sha256[:8] else ""
            print(f"  {fn}{here}")
        return

    # --- parent item ---------------------------------------------------------
    # itemType `report`: it is our own document with an author and a date, not a
    # journal article and not a bare file. A standalone attachment would work but
    # gives the collection a list of filenames instead of a titled document with
    # its versions underneath.
    if parent:
        print(f"  parent item exists: {parent['key']}")
        # Backfill for items created before an index level existed, and a cheap
        # self-heal if someone drags the item out of one collection.
        item = parent if parent.get("data") else zot.item(parent["key"])
        cols = set(item["data"].get("collections") or [])
        if not set(chain) <= cols and not args.dry_run:
            item["data"]["collections"] = sorted(cols | set(chain))
            zot.update_item(item)
            print(f"  filed into every index above {built.doc} as well")
    elif args.dry_run:
        print("  [dry-run] would create parent report item")
    else:
        tmpl = zot.item_template("report")
        tmpl["title"] = built.full_title
        tmpl["creators"] = built.creators(args.final_author)
        tmpl["reportType"] = "Internal document"
        tmpl["institution"] = "University of Illinois Urbana-Champaign"
        tmpl["date"] = built.built_at[:10]
        tmpl["extra"] = built.extra_field(args.final_author)
        # The per-document collection AND every index above it.
        tmpl["collections"] = chain
        resp = zot.create_items([tmpl])
        parent = {"key": resp["successful"]["0"]["key"]}
        print(f"  created parent item {parent['key']}")

    if args.dry_run:
        print("\n[dry-run] nothing uploaded.")
        return

    # --- version attachment --------------------------------------------------
    have = existing_hashes(zot, parent["key"])
    if built.sha256[:8] in have:
        print(f"\nalready published as {have[built.sha256[:8]]} -- identical bytes.")
        # Same bytes, but not necessarily the same provenance. Publishing from a
        # dirty tree and then committing leaves the PDF identical while the commit
        # it can be traced to changes, and returning here used to strand the parent
        # on the older stamp for good. Refresh it, then stop.
        refresh_provenance(zot, parent, built, args.final_author)
        return

    # Upload from a temp copy so the versioned name is what lands in Zotero
    # storage rather than the plain build name.
    #
    # NOT pyzotero's attachment_simple: it puts the path it is handed into the
    # item's `filename` field, and the API rejects that outright --
    # "Stored-file filename '...' cannot contain a directory path". Zupload's
    # basedir is the supported way to say "this directory, that bare filename".
    with tempfile.TemporaryDirectory() as td:
        shutil.copy2(built.pdf_path, osp.join(td, built.filename))
        tmpl = {
            "itemType": "attachment",
            "linkMode": "imported_file",
            "title": built.filename,
            "filename": built.filename,
            "contentType": "application/pdf",
            "charset": "",
            "note": "",
            "tags": [],
            "relations": {},
        }
        resp = Zupload(zot, [tmpl], parent["key"], basedir=td).upload()

    if not (resp.get("success") or resp.get("unchanged")):
        sys.exit(f"upload failed: {resp}")
    print(f"\nuploaded {built.filename}")

    refresh_provenance(zot, parent, built, args.final_author)
    print(f"  {len(have) + 1} version(s) now in the collection")


if __name__ == "__main__":
    main()
