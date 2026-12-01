# torchcell/literature/_run_mineru.py
# [[torchcell.literature._run_mineru]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/_run_mineru.py
#
# Standalone MinerU 4.x runner, executed by the ISOLATED mineru conda env (never
# imported into the torchcell env). It takes one or more PDFs (``--pdf PATH IMAGES_DIR``,
# repeatable), loads MinerU's models ONCE through the in-process parser API
# (``mineru.parser.MinerUParser``: no ``mineru server``, no doclib library, no
# telemetry service) and parses every PDF in turn. For each PDF it writes, beside the
# PDF, ``<stem>.md``, ``<stem>_content_list.json`` (MinerU's flat Content List V1, the
# same shape 2.x wrote) and ``<stem>_middle.json`` (MinerU's middle JSON), with the
# figures in ``<pdf dir>/<IMAGES_DIR>/`` (``images`` for paper.pdf, ``images/<stem>``
# for every other PDF, chosen by ocr.py) and the markdown and content-list references
# rewritten to that directory. ``--pdf-out PATH OUT_DIR IMAGES_DIR`` writes the same
# outputs into OUT_DIR instead of beside the PDF (a version-named backfill directory,
# so the existing markdown is never replaced). A run replaces only the files directly
# in its own figures directory, never a sibling PDF's directory or a nested one.
#
# Nothing leaves the machine: telemetry, vLLM usage stats and HuggingFace calls are
# switched off in the environment before MinerU is imported, models load from the
# local model directory only, and a ``sys.addaudithook`` refuses every socket
# connection and DNS lookup to a non-loopback host. ``--fetch-models`` (given no PDF)
# is the one mode allowed to reach HuggingFace: it downloads the tier's weights and
# exits.
#
# For each PDF it prints one ``TORCHCELL_OCR_JOB=<json>`` line on stdout: the PDF,
# ``ok`` or ``failed`` (with the error), and the facts ocr.py records (MinerU and
# engine versions, tier, resolved parse mode, model repos and their revisions, DPI).
# A failed PDF does not stop the batch.
#
# Imports only `mineru` (and its dependency `docvortex`) + stdlib so it stays
# loadable in the minimal mineru env.
#
# Exit codes: 0 every PDF ok | 1 at least one PDF failed | 2 a PDF missing
#             | 2 bad arguments (argparse)
#             | 4 MINERU_HOME or MINERU_MODEL_BASE_DIR unset | 6 a remote VLM or LLM
#             service is configured

import argparse
import inspect
import ipaddress
import json
import os
import re
import shutil
import socket
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Any

#: Line prefix of the per-PDF report ocr.py parses.
JOB_PREFIX = "TORCHCELL_OCR_JOB="

#: Set before MinerU is imported, whatever the caller passed: MinerU's doclib
#: telemetry, vLLM's usage stats and HuggingFace's telemetry all default to ON.
PRIVACY_ENV = {
    "MINERU_TELEMETRY_DISABLED": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
    "DO_NOT_TRACK": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "GRADIO_ANALYTICS_ENABLED": "False",
}

#: Packages whose versions decide the output, recorded with every PDF.
RECORDED_PACKAGES = (
    "mineru",
    "docvortex",
    "mineru_vl_utils",
    "vllm",
    "torch",
    "transformers",
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MinerU 4.x on one or more PDFs.")
    # Each PDF with its figures directory relative to the PDF's directory. Several
    # PDFs share one directory (every si/si*.pdf is in si/), so each needs its own.
    p.add_argument(
        "--pdf", nargs=2, action="append", default=[], metavar=("PDF", "IMAGES_DIR")
    )
    # A PDF whose outputs go into OUT_DIR rather than beside it.
    p.add_argument(
        "--pdf-out",
        nargs=3,
        action="append",
        default=[],
        metavar=("PDF", "OUT_DIR", "IMAGES_DIR"),
    )
    p.add_argument(
        "--tier", required=True, choices=("flash", "basic", "standard", "advanced")
    )
    p.add_argument("--method", default="auto", choices=("auto", "txt", "ocr"))
    # Page rasterization DPI. MinerU renders at docvortex's 200 and exposes no
    # setting for it; >0 patches the default. <=0 keeps it.
    p.add_argument("--dpi", type=int, default=0)
    p.add_argument("--small-backend", default="torch", choices=("torch", "onnx"))
    p.add_argument(
        "--vlm-engine", default="vllm", choices=("vllm", "lmdeploy", "llama-cpp")
    )
    # Download the tier's model weights from HuggingFace and exit; no PDF is parsed.
    # Without it the run is offline: models must already be in $MINERU_MODEL_BASE_DIR.
    p.add_argument("--fetch-models", action="store_true")
    args = p.parse_args()
    if bool(args.pdf or args.pdf_out) == args.fetch_models:
        p.error("give one or more --pdf or --pdf-out, or --fetch-models alone")
    return args


def _is_local_host(host: Any) -> bool:
    """Whether a socket address host is this machine (loopback name or address)."""
    if host is None or host in ("localhost", "", b"localhost"):
        return True
    if isinstance(host, bytes):
        host = host.decode()
    if not isinstance(host, str):
        return False
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


class NetworkRefusedError(PermissionError):
    """MinerU tried to reach a host other than this machine during an offline run."""


def _refusal(event: str, args: tuple[Any, ...]) -> str | None:
    """Why an audit event leaves the machine, or None when it stays local.

    Unix sockets and loopback addresses pass (vLLM talks to its engine process over
    them); a connection or DNS lookup to any other host is refused.
    """
    if event == "socket.connect":
        sock, address = args
        if sock.family == socket.AF_UNIX:
            return None
        if isinstance(address, tuple) and _is_local_host(address[0]):
            return None
        return f"refused connection to {address!r}: MinerU OCR runs offline"
    if event == "socket.getaddrinfo" and not _is_local_host(args[0]):
        return f"refused DNS lookup of {args[0]!r}: OCR is offline"
    return None


def _network_guard(event: str, args: tuple[Any, ...]) -> None:
    """Audit hook raising :class:`NetworkRefusedError` on every :func:`_refusal`.

    Covers this process only: a child interpreter (vLLM's engine core) runs without
    the hook, under the same privacy environment.
    """
    reason = _refusal(event, args)
    if reason is not None:
        raise NetworkRefusedError(reason)


def _set_runtime_env(args: argparse.Namespace) -> None:
    """Pin MinerU's runtime choices in its environment before it is imported.

    ``auto`` would let MinerU switch engines when a package is missing (vLLM to the
    quantized llama.cpp model, torch to onnx), so every choice is explicit.
    """
    os.environ.update(PRIVACY_ENV)
    os.environ["MINERU_MODEL_SMALL_BACKEND"] = args.small_backend
    os.environ["MINERU_MODEL_VLM_ENGINE"] = args.vlm_engine
    os.environ["MINERU_TABLE_DEVICE"] = "cpu"
    # vLLM's FlashInfer sampler JIT-compiles a CUDA kernel on first use (needs
    # ninja + nvcc); the native PyTorch sampler needs neither.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if args.fetch_models:
        os.environ["MINERU_MODEL_SOURCE"] = "huggingface"
        os.environ.pop("HF_HUB_OFFLINE", None)
    else:
        os.environ["MINERU_MODEL_SOURCE"] = "local"
        os.environ["HF_HUB_OFFLINE"] = "1"


def _model_revisions(root: Path) -> list[str]:
    """The HuggingFace commits the files under ``root`` were downloaded at.

    ``huggingface_hub``'s ``local_dir`` download writes one
    ``.cache/huggingface/download/<file>.metadata`` per file whose first line is the
    commit hash.
    """
    cache = root / ".cache" / "huggingface" / "download"
    return sorted(
        {
            p.read_text().splitlines()[0]
            for p in cache.rglob("*.metadata")
            if p.is_file()
        }
    )


def _tier_repos(tier: str) -> list[Any]:
    """MinerU's model repos for ``tier``: the small models, plus the VLM above basic."""
    from mineru.model.registry import small_model_repo, vlm_model_repo

    repos = [small_model_repo()]
    if tier in ("standard", "advanced"):
        repos.append(vlm_model_repo())
    return repos


def _fetch_models(tier: str) -> None:
    """Download every model file the tier needs from HuggingFace."""
    from mineru.model.download import download_model_repo

    for repo in _tier_repos(tier):
        root = download_model_repo(repo, source="huggingface", reuse_ready=True)
        print(f"[mineru] models ready: {repo.name} -> {root}")


def _patch_dpi(dpi: int) -> None:
    """Override the DPI MinerU rasterizes pages at, repo-wide.

    The PDF window renders pages through ``load_images_from_pdf_bytes_range``
    without a DPI, so docvortex's default applies. We replace that function -- in
    its defining module and in every module whose namespace bound it by name -- with
    one that forces ``dpi``. Must run after the MinerU import chain so the importer
    modules already exist. The renderer still caps the long edge of a page image.
    """
    import mineru.backend.analysis.pdf.images as images

    original = images.load_images_from_pdf_bytes_range

    def patched(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["dpi"] = dpi
        return original(*args, **kwargs)

    # Read each module's __dict__ (a None entry has none), never the attribute: a
    # lazy module (transformers) answers an attribute lookup by importing optional
    # heavy dependencies such as torchvision.
    for module in list(sys.modules.values()):
        if (
            getattr(module, "__dict__", {}).get("load_images_from_pdf_bytes_range")
            is original
        ):
            module.load_images_from_pdf_bytes_range = patched  # type: ignore[attr-defined]  # monkey-patch mineru DPI on its module object
    print(f"[mineru] page rasterization DPI -> {dpi}")


def _render_facts(dpi: int) -> dict[str, int]:
    """The rasterization settings in force: default DPI, effective DPI, edge cap."""
    import mineru.backend.analysis.pdf.images as images
    from docvortex.document.pdf.raster import DEFAULT_MAX_RENDER_EDGE

    default = (
        inspect.signature(images.load_images_from_pdf_bytes_range)
        .parameters["dpi"]
        .default
    )
    return {
        "dpi_default": default,
        "dpi": dpi if dpi > 0 else default,
        "max_render_edge_px": DEFAULT_MAX_RENDER_EDGE,
    }


def _versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in RECORDED_PACKAGES}


def _find_first(root: Path, name: str) -> Path | None:
    for path in root.rglob(name):
        return path
    return None


# A figure reference in exactly the forms MinerU writes: the markdown image
# ``![](images/<f>)``, an HTML table cell ``<img src="images/<f>"``, and the
# content list's ``"img_path": "images/<f>"``. Anchored to those prefixes so prose
# such as ``https://example.org/images/logo.png`` is neither rewritten nor checked.
IMAGE_REF = re.compile(
    r'(?P<pre>\]\(|<img src="|"img_path": ")images/(?P<name>[^)"\n]+)'
)


class UnresolvedImageRefError(ValueError):
    """MinerU's output references a figure it did not write."""


def _rewrite_image_refs(text: str, produced: set[str], images_rel: str) -> str:
    """Point every ``images/<file>`` reference at ``<images_rel>/<file>``.

    ``produced`` is the set of figure file names MinerU wrote. A reference to any
    other file raises :class:`UnresolvedImageRefError`, so a markdown never ships
    pointing at a figure that is not beside it.
    """

    def _sub(match: re.Match[str]) -> str:
        name = match.group("name")
        if name not in produced:
            raise UnresolvedImageRefError(f"references images/{name}, not produced")
        return f"{match.group('pre')}{images_rel}/{name}"

    return IMAGE_REF.sub(_sub, text)


_OLD = ".images.old"


def _replace_images_dir(images_src: Path | None, dest: Path, stage_root: Path) -> None:
    """Make the files directly in ``dest`` exactly this run's figures.

    The figures are copied into ``<stage_root>/.images.new`` first; only then are
    the files directly in ``dest`` (this PDF's own figures from an earlier run) moved
    into ``<stage_root>/.images.old`` and the staged files moved into ``dest``. The
    caller removes ``stage_root`` once the markdown is in place; until then a killed
    run leaves the previous figures in ``.images.old`` for
    :func:`_restore_after_kill`. Subdirectories of ``dest`` are never touched: the
    paper's flat ``images/`` can hold another root PDF's ``images/<stem>/`` (Costanzo
    2016's ``SOM.pdf``). A ``dest`` left empty (MinerU wrote no figures) is removed.
    """
    staged = stage_root / ".images.new"
    retired = stage_root / _OLD
    if images_src is not None:
        shutil.copytree(images_src, staged)
    retired.mkdir()
    if dest.is_dir():
        for old in sorted(p for p in dest.iterdir() if p.is_file()):
            old.rename(retired / old.name)
    if images_src is not None:
        dest.mkdir(parents=True, exist_ok=True)
        for new in sorted(staged.iterdir()):
            new.rename(dest / new.name)
    if dest.is_dir() and not any(dest.iterdir()):
        dest.rmdir()


def _restore_after_kill(stage_root: Path, dest: Path) -> None:
    """Move back every figure a killed run left in ``<stage_root>/.images.old``.

    Each parked file goes back into ``dest`` unless a file of that name is already
    there. Nothing is ever deleted, so the files directly in ``dest`` afterwards are
    a superset of the figures any markdown or content list written by an earlier run
    references; files that a killed swap had already moved in stay as orphans until
    the next successful run replaces them. Safe to run again after its own kill.
    """
    retired = stage_root / _OLD
    if not retired.is_dir():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for old in sorted(retired.iterdir()):
        if not (dest / old.name).exists():
            old.rename(dest / old.name)


def _replace_file(staging: Path, text: str, dest: Path) -> None:
    """Write ``text`` to ``staging`` then ``os.replace`` it onto ``dest``.

    ``staging`` lives in the run's scratch on the same filesystem, so ``dest`` is
    either its previous bytes or the new ones, never a truncated file.
    """
    staging.write_text(text, encoding="utf-8")
    os.replace(staging, dest)


def _export(parser: Any, pdf_path: Path, out: Path) -> str:
    """Parse ``pdf_path`` (every page) and write MinerU's outputs into ``out``.

    ``out`` receives ``<stem>.md``, ``<stem>_middle.json``,
    ``<stem>_content_list.json`` and ``images/<file>``. ``ParseResult.save`` writes
    the markdown, the middle JSON with its figures materialized under ``images/``, and
    a structured-content JSON we do not keep; the content list is rendered from the
    saved middle JSON so its ``img_path`` values are those figure files. Returns the
    parse mode MinerU resolved (``txt`` or ``ocr``).
    """
    from mineru.parser import ParseResult
    from mineru.parser.writer import FileBasedDataWriter
    from mineru.render import render_content_list

    stem = pdf_path.stem
    result = parser.parse(pdf_path, page_range="")
    saved = out / ".save"
    result.save(FileBasedDataWriter(str(saved)))
    middle_text = (saved / "middle_json.json").read_text(encoding="utf-8")
    middle = ParseResult.from_json(middle_text).middle_json
    out.mkdir(parents=True, exist_ok=True)
    (saved / "markdown.md").rename(out / f"{stem}.md")
    (saved / "middle_json.json").rename(out / f"{stem}_middle.json")
    (out / f"{stem}_content_list.json").write_text(
        json.dumps(render_content_list(middle), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if (saved / "images").is_dir():
        (saved / "images").rename(out / "images")
    shutil.rmtree(saved)
    return str(json.loads(middle_text)["extensions"]["mineru"]["parse_mode"])


def _install(pdf_path: Path, out_dir: Path, images_rel: str, scratch: Path) -> int:
    """Move one PDF's outputs from ``scratch`` into ``out_dir``. Return 0, 3 or 5."""
    stem = pdf_path.stem
    md_src = _find_first(scratch, f"{stem}.md")
    if md_src is None:
        print(f"ERROR: MinerU produced no {stem}.md under {scratch}", file=sys.stderr)
        return 3

    auto_dir = md_src.parent
    images_src = auto_dir / "images"
    produced = (
        {p.name for p in images_src.iterdir() if p.is_file()}
        if images_src.is_dir()
        else set()
    )
    rewritten: dict[str, str] = {}
    for name in (f"{stem}.md", f"{stem}_content_list.json"):
        src = auto_dir / name
        if src.exists():
            try:
                rewritten[name] = _rewrite_image_refs(
                    src.read_text(encoding="utf-8"), produced, images_rel
                )
            except UnresolvedImageRefError as err:
                shutil.rmtree(scratch)
                print(f"ERROR: {name} {err}", file=sys.stderr)
                return 5

    # Figures first, then the markdown and content list, each replaced
    # atomically. Guaranteed: a failed copy leaves the previous markdown and
    # figures untouched. Not guaranteed between a kill and the next run: the
    # markdown or content list on disk can reference previous figures parked in
    # the scratch's .images.old. The next run moves them back before anything
    # else (_restore_after_kill), so even if that run then fails, every
    # reference on disk resolves.
    _replace_images_dir(
        images_src if images_src.is_dir() else None, out_dir / images_rel, scratch
    )
    for name, text in rewritten.items():
        _replace_file(scratch / f".out.{name}", text, out_dir / name)
    middle = auto_dir / f"{stem}_middle.json"
    if middle.exists():
        os.replace(middle, out_dir / middle.name)

    shutil.rmtree(scratch)
    print(f"OK: {pdf_path.name} -> {out_dir}/{stem}.md")
    return 0


def _ocr_one(
    parser: Any, pdf_path: Path, out_dir: Path, images_rel: str
) -> tuple[int, str]:
    """Parse one PDF into its private scratch and install the outputs in ``out_dir``.

    Returns the install code (0, 3 or 5) and the resolved parse mode. A run killed
    earlier can leave the scratch behind; the figures that run moved aside are put
    back first, then every run starts from a fresh scratch.
    """
    scratch = out_dir / f".mineru_scratch_{pdf_path.stem}"
    if scratch.exists():
        _restore_after_kill(scratch, out_dir / images_rel)
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    parse_mode = _export(parser, pdf_path, scratch / "out")
    return _install(pdf_path, out_dir, images_rel, scratch), parse_mode


_INSTALL_ERRORS = {
    3: "MinerU produced no markdown",
    5: "the markdown references a figure MinerU did not write",
}


def main() -> int:
    args = _parse_args()
    jobs = [
        (Path(pdf).resolve(), Path(pdf).resolve().parent, images_rel)
        for pdf, images_rel in args.pdf
    ] + [
        (Path(pdf).resolve(), Path(out_dir).resolve(), images_rel)
        for pdf, out_dir, images_rel in args.pdf_out
    ]
    for pdf_path, _, _ in jobs:
        if not pdf_path.is_file():
            print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
            return 2
    for name in ("MINERU_HOME", "MINERU_MODEL_BASE_DIR"):
        if not os.environ.get(name):
            print(f"ERROR: set {name} for MinerU", file=sys.stderr)
            return 4

    _set_runtime_env(args)
    if not args.fetch_models:
        sys.addaudithook(_network_guard)

    # MinerU import MUST come after the environment is set.
    from mineru.config import get_config  # noqa: E402
    from mineru.parser import MinerUParser  # noqa: E402
    from mineru.parser.tier import effort_for_tier  # noqa: E402

    config = get_config()
    features = config.llm_aided.features
    if (
        config.model.vlm.server_url
        or features.title_leveling
        or features.cross_page_table_cell_merge
    ):
        print(
            "ERROR: a remote VLM server or LLM-aided feature is configured; "
            "torchcell OCR runs locally only",
            file=sys.stderr,
        )
        return 6
    if args.fetch_models:
        _fetch_models(args.tier)
        return 0
    # Read the default before the patch replaces the function that declares it.
    render = _render_facts(args.dpi)
    if args.dpi > 0:
        _patch_dpi(args.dpi)

    # Figures are kept as images: with image analysis on, the advanced tier asks the
    # VLM to describe figure contents, which is model text, not the paper's.
    parser = MinerUParser(tier=args.tier, parse_mode=args.method, image_analysis=False)
    facts: dict[str, Any] = {
        "versions": _versions(),
        "tier": args.tier,
        "effort": effort_for_tier(args.tier),
        "method": args.method,
        "image_analysis": False,
        "small_backend": args.small_backend,
        "vlm_engine": args.vlm_engine
        if args.tier in ("standard", "advanced")
        else None,
        "table_device": "cpu",
        **render,
    }
    failed = 0
    for pdf_path, out_dir, images_rel in jobs:
        started = time.perf_counter()
        job: dict[str, Any] = {
            "pdf": str(pdf_path),
            "images_dir": images_rel,
            "error": None,
        }
        try:
            code, parse_mode = _ocr_one(parser, pdf_path, out_dir, images_rel)
        except Exception:  # noqa: BLE001  # one PDF's failure is reported; the batch continues
            code, parse_mode = -1, None
            job["error"] = traceback.format_exc()[-4000:]
        if code > 0:
            job["error"] = _INSTALL_ERRORS[code]
        job["status"] = "ok" if code == 0 else "failed"
        job["parse_mode"] = parse_mode
        job["seconds"] = round(time.perf_counter() - started, 1)
        job["models"] = [
            {
                "name": repo.name,
                "repo": repo.repos["huggingface"],
                "revisions": _model_revisions(repo.local_dir()),
            }
            for repo in _tier_repos(args.tier)
        ]
        failed += code != 0
        print(JOB_PREFIX + json.dumps({**job, **facts}), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
