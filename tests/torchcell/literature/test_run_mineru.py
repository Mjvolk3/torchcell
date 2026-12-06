# tests/torchcell/literature/test_run_mineru.py
# [[tests.torchcell.literature.test_run_mineru]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_run_mineru.py
"""The standalone MinerU 4.x runner with MinerU faked: per-PDF figures (issue #579).

Fixture: the MinerU 4.x modules the runner imports (``mineru.config``,
``mineru.parser``, ``mineru.parser.writer``, ``mineru.parser.tier``, ``mineru.render``,
``mineru.backend.analysis.pdf.images`` and ``.window``, ``mineru.model.registry`` and
``.download``) and ``docvortex.document.pdf.raster`` are fake modules in
``sys.modules``. The fake parser's ``parse`` renders its pages through the window
module's ``load_images_from_pdf_bytes_range`` (default DPI 200, as docvortex's) and
records the DPI; its ``ParseResult.save`` writes what MinerU 4.x writes into the
writer's directory: ``markdown.md`` referencing each figure as ``![](images/<file>)``,
``middle_json.json`` (with ``extensions.mineru.parse_mode``), a
``structured_content.json`` the runner discards, and ``images/<file>`` from a scripted
figure list per stem (no ``images/`` for an empty list). The fake
``render_content_list`` turns the saved middle JSON into ``"img_path": "images/<file>"``
items. ``sys.addaudithook`` is replaced by a recorder (a real hook cannot be removed),
package versions are faked, and ``os.environ`` is restored after every test. No model,
GPU or network is touched.

Contract: an SI PDF run with ``--pdf <pdf> images/<stem>`` writes its figures to
``<pdf dir>/images/<stem>/`` and rewrites the markdown and content-list references to
that directory; two SI PDFs sharing ``si/`` both keep their figures, in one batch or
two runs. A re-run of one PDF leaves exactly its new figures in its own directory and
touches no sibling (another PDF's directory, or the flat pre-#579 ``si/images/<file>``).
``paper.pdf`` keeps the flat ``images/``, and its re-run never touches another root
PDF's ``images/<stem>/``. A reference to a figure MinerU did not write fails that PDF
before anything of it is written and leaves no scratch. Each PDF gets one
``TORCHCELL_OCR_JOB`` line; a failed PDF does not stop the batch.

The markdown and content list are replaced atomically and only after the figures are
in place, so a failed copy leaves the previous markdown and figures untouched. A kill
later can leave the markdown referencing figures parked in the scratch's
``.images.old``; the next run first moves them back (never deleting anything) and then
starts from a fresh scratch. The kill tests kill the REAL runner at every counted
filesystem operation, once and twice in a row; the kill is a ``BaseException``, as a
real kill cannot be caught by the runner's per-PDF error handling.

2026.11.30 (MinerU 4.2.3 port): the runner drives ``MinerUParser`` in-process (no
``do_parse``), takes several PDFs, sets the privacy environment and the network guard
before importing MinerU, refuses a configured remote VLM, and fetches models only with
``--fetch-models``.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from torchcell.literature import _run_mineru as runner

VERSIONS = {name: f"{i}.0" for i, name in enumerate(runner.RECORDED_PACKAGES)}


class _FakeMinerU:
    """Scripted MinerU 4.x: ``figures[stem]`` is the list of figure files to write."""

    def __init__(self, figures: dict[str, list[str]], extra_refs: list[str]) -> None:
        self.figures = figures
        self.extra_refs = extra_refs
        self.dpis: list[int] = []
        self.parsers: list[dict[str, Any]] = []
        self.parsed: list[tuple[str, str]] = []
        self.fetched: list[tuple[str, str | None]] = []
        self.server_url = ""
        self.title_leveling = False
        self.fail: dict[str, Exception] = {}

    def load_images_from_pdf_bytes_range(
        self, pdf_bytes: bytes = b"", dpi: int = 200, **kwargs: Any
    ) -> list[Any]:
        self.dpis.append(dpi)
        return []

    def parser_class(self) -> type:
        fake = self

        class MinerUParser:
            def __init__(self, **kwargs: Any) -> None:
                fake.parsers.append(kwargs)

            def parse(self, path: Path, page_range: str) -> Any:
                fake.parsed.append((Path(path).name, page_range))
                window = sys.modules["mineru.backend.analysis.pdf.window"]
                window.load_images_from_pdf_bytes_range(pdf_bytes=b"")
                stem = Path(path).stem
                if stem in fake.fail:
                    raise fake.fail[stem]
                return _FakeResult(stem, fake.figures[stem], fake.extra_refs)

        return MinerUParser


class _FakeResult:
    def __init__(self, stem: str, figures: list[str], extra_refs: list[str]) -> None:
        self.stem = stem
        self.figures = figures
        self.refs = figures + extra_refs

    def save(self, writer: Any) -> None:
        writer.write_string(
            "markdown.md",
            f"# {self.stem}\n" + "".join(f"![](images/{n})\n" for n in self.refs),
        )
        middle = {
            "extensions": {"mineru": {"tier": "advanced", "parse_mode": "txt"}},
            "refs": self.refs,
        }
        writer.write_string("middle_json.json", json.dumps(middle))
        writer.write_string("structured_content.json", "{}")
        for name in self.figures:
            writer.write(f"images/{name}", f"{self.stem}:{name}".encode())


class _Writer:
    def __init__(self, parent_dir: str) -> None:
        self.parent = Path(parent_dir)

    def write(self, path: str, data: bytes) -> None:
        target = self.parent / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def write_string(self, path: str, data: str) -> None:
        target = self.parent / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data)


class _Repo:
    def __init__(self, name: str, local: Path) -> None:
        self.name = name
        self.repos = {"huggingface": f"opendatalab/{name}"}
        self.local = local

    def local_dir(self) -> Path:
        return self.local


def _install(
    monkeypatch: pytest.MonkeyPatch,
    figures: dict[str, list[str]],
    extra_refs: list[str] | None = None,
    models_root: Path | None = None,
) -> _FakeMinerU:
    fake = _FakeMinerU(figures, extra_refs or [])
    root = models_root or Path("/nonexistent-models")
    small = _Repo("MinerU-4_models_torch", root / "MinerU-4_models_torch")
    vlm = _Repo("MinerU2.5-Pro-2605-1.2B", root / "MinerU2.5-Pro-2605-1.2B")
    names = (
        "mineru",
        "mineru.config",
        "mineru.parser",
        "mineru.parser.writer",
        "mineru.parser.tier",
        "mineru.render",
        "mineru.backend",
        "mineru.backend.analysis",
        "mineru.backend.analysis.pdf",
        "mineru.backend.analysis.pdf.images",
        "mineru.backend.analysis.pdf.window",
        "mineru.model",
        "mineru.model.registry",
        "mineru.model.download",
        "docvortex",
        "docvortex.document",
        "docvortex.document.pdf",
        "docvortex.document.pdf.raster",
    )
    modules: dict[str, ModuleType] = {name: ModuleType(name) for name in names}
    loader = fake.load_images_from_pdf_bytes_range
    modules[
        "mineru.backend.analysis.pdf.images"
    ].load_images_from_pdf_bytes_range = loader  # type: ignore[attr-defined]
    modules[
        "mineru.backend.analysis.pdf.window"
    ].load_images_from_pdf_bytes_range = loader  # type: ignore[attr-defined]
    modules["docvortex.document.pdf.raster"].DEFAULT_MAX_RENDER_EDGE = 3500  # type: ignore[attr-defined]
    modules["mineru.config"].get_config = lambda: SimpleNamespace(  # type: ignore[attr-defined]
        model=SimpleNamespace(vlm=SimpleNamespace(server_url=fake.server_url)),
        llm_aided=SimpleNamespace(
            features=SimpleNamespace(
                title_leveling=fake.title_leveling, cross_page_table_cell_merge=False
            )
        ),
    )
    parser = modules["mineru.parser"]
    parser.MinerUParser = fake.parser_class()  # type: ignore[attr-defined]
    parser.ParseResult = SimpleNamespace(  # type: ignore[attr-defined]
        from_json=lambda text: SimpleNamespace(middle_json=json.loads(text))
    )
    modules["mineru.parser.writer"].FileBasedDataWriter = _Writer  # type: ignore[attr-defined]
    modules["mineru.parser.tier"].effort_for_tier = {  # type: ignore[attr-defined]
        "basic": "medium",
        "standard": "high",
        "advanced": "xhigh",
    }.__getitem__
    modules["mineru.render"].render_content_list = lambda middle: [  # type: ignore[attr-defined]
        {"type": "image", "img_path": f"images/{n}"} for n in middle["refs"]
    ]
    modules["mineru.model.registry"].small_model_repo = lambda: small  # type: ignore[attr-defined]
    modules["mineru.model.registry"].vlm_model_repo = lambda: vlm  # type: ignore[attr-defined]

    def download_model_repo(repo: _Repo, *, source: str, reuse_ready: bool) -> Path:
        fake.fetched.append((repo.name, os.environ.get("HF_HUB_OFFLINE")))
        return repo.local

    modules["mineru.model.download"].download_model_repo = download_model_repo  # type: ignore[attr-defined]
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(modules[parent], child, module)
    monkeypatch.setattr(runner, "_versions", lambda: dict(VERSIONS))
    return fake


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[list[Any]]:
    """MinerU directories set, ``os.environ`` restored, audit hooks recorded."""
    saved = dict(os.environ)
    os.environ["MINERU_HOME"] = str(tmp_path / "mineru-home")
    os.environ["MINERU_MODEL_BASE_DIR"] = str(tmp_path / "models")
    hooks: list[Any] = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    yield hooks
    os.environ.clear()
    os.environ.update(saved)


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *pdfs: tuple[Path, str],
    extra: tuple[str, ...] = (),
) -> int:
    argv = ["_run_mineru.py"]
    for pdf, images in pdfs:
        argv += ["--pdf", str(pdf), images]
    monkeypatch.setattr(sys, "argv", [*argv, "--tier", "advanced", *extra])
    return runner.main()


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def _pdf(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"%PDF-1.4\n")
    return path


def _jobs(out: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len(runner.JOB_PREFIX) :])
        for line in out.splitlines()
        if line.startswith(runner.JOB_PREFIX)
    ]


def test_two_si_pdfs_in_one_batch_both_keep_their_figures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """si1 (two figures) and si2 (one figure) in one batch into the same ``si/``: one
    parser built (tier advanced, method auto, image analysis off), every page of both
    parsed, every figure on disk under its own directory, each markdown and content
    list pointing at it, the middle JSON copied unchanged, the structured-content JSON
    not kept, and no scratch directory left.
    """
    fake = _install(monkeypatch, {"si1": ["a1.jpg", "b1.png"], "si2": ["c2.jpg"]})
    si = tmp_path / "ck" / "si"
    si1, si2 = _pdf(si, "si1.pdf"), _pdf(si, "si2.pdf")

    assert _run(monkeypatch, (si1, "images/si1"), (si2, "images/si2")) == 0

    assert fake.parsers == [
        {"tier": "advanced", "parse_mode": "auto", "image_analysis": False}
    ]
    assert fake.parsed == [("si1.pdf", ""), ("si2.pdf", "")]
    assert _tree(si) == [
        "images/si1/a1.jpg",
        "images/si1/b1.png",
        "images/si2/c2.jpg",
        "si1.md",
        "si1.pdf",
        "si1_content_list.json",
        "si1_middle.json",
        "si2.md",
        "si2.pdf",
        "si2_content_list.json",
        "si2_middle.json",
    ]
    assert (si / "si1.md").read_text() == (
        "# si1\n![](images/si1/a1.jpg)\n![](images/si1/b1.png)\n"
    )
    assert (si / "si2.md").read_text() == "# si2\n![](images/si2/c2.jpg)\n"
    assert json.loads((si / "si1_content_list.json").read_text()) == [
        {"type": "image", "img_path": "images/si1/a1.jpg"},
        {"type": "image", "img_path": "images/si1/b1.png"},
    ]
    assert json.loads((si / "si2_middle.json").read_text())["refs"] == ["c2.jpg"]
    assert (si / "images" / "si1" / "a1.jpg").read_bytes() == b"si1:a1.jpg"
    assert fake.dpis == [200, 200]
    out = capsys.readouterr().out.splitlines()
    assert [line for line in out if not line.startswith(runner.JOB_PREFIX)] == [
        f"OK: si1.pdf -> {si}/si1.md",
        f"OK: si2.pdf -> {si}/si2.md",
    ]


def test_pdf_out_writes_into_its_directory_and_nothing_beside_the_pdf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--pdf-out si/si1.pdf ocr/v/si images/si1``: the markdown, content list,
    middle JSON and figures land under ``ocr/v/si/`` (the directory is created), the
    references point at ``images/si1/``, the existing ``si1.md`` beside the PDF keeps
    its bytes, no scratch is left, and the job line names the PDF.
    """
    _install(monkeypatch, {"si1": ["a1.jpg"]})
    key = tmp_path / "ck"
    si1 = _pdf(key / "si", "si1.pdf")
    (key / "si" / "si1.md").write_text("old ocr")
    out = key / "ocr" / "v" / "si"
    argv = ["_run_mineru.py", "--pdf-out", str(si1), str(out), "images/si1"]
    monkeypatch.setattr(sys, "argv", [*argv, "--tier", "standard"])

    assert runner.main() == 0

    assert _tree(key / "si") == ["si1.md", "si1.pdf"]
    assert (key / "si" / "si1.md").read_text() == "old ocr"
    assert _tree(out) == [
        "images/si1/a1.jpg",
        "si1.md",
        "si1_content_list.json",
        "si1_middle.json",
    ]
    assert (out / "si1.md").read_text() == "# si1\n![](images/si1/a1.jpg)\n"
    assert json.loads((out / "si1_content_list.json").read_text()) == [
        {"type": "image", "img_path": "images/si1/a1.jpg"}
    ]
    captured = capsys.readouterr().out
    (job,) = _jobs(captured)
    assert (job["pdf"], job["images_dir"], job["status"]) == (
        str(si1),
        "images/si1",
        "ok",
    )
    assert f"OK: si1.pdf -> {out}/si1.md" in captured.splitlines()


def test_each_pdf_reports_one_job_line_with_the_facts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The job line of an ok PDF at ``--dpi 350``: status, resolved parse mode, the
    tier's two model repos with the commits read from HuggingFace's download metadata
    (first line of each ``.metadata`` file), versions, tier and effort, the pinned
    engines, and the DPI facts (default 200, effective 350, edge cap 3500).
    """
    models = tmp_path / "models"
    fake = _install(monkeypatch, {"paper": []}, models_root=models)
    meta = models / "MinerU2.5-Pro-2605-1.2B" / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "model.safetensors.metadata").write_text("08aa\nabcdef\n1.0\n")
    (meta / "config.json.metadata").write_text("08aa\n0123\n1.0\n")
    paper = _pdf(tmp_path / "ck", "paper.pdf")

    assert _run(monkeypatch, (paper, "images"), extra=("--dpi", "350")) == 0

    (job,) = _jobs(capsys.readouterr().out)
    seconds = job.pop("seconds")
    assert isinstance(seconds, float)
    assert job == {
        "pdf": str(paper),
        "images_dir": "images",
        "error": None,
        "status": "ok",
        "parse_mode": "txt",
        "models": [
            {
                "name": "MinerU-4_models_torch",
                "repo": "opendatalab/MinerU-4_models_torch",
                "revisions": [],
            },
            {
                "name": "MinerU2.5-Pro-2605-1.2B",
                "repo": "opendatalab/MinerU2.5-Pro-2605-1.2B",
                "revisions": ["08aa"],
            },
        ],
        "versions": VERSIONS,
        "tier": "advanced",
        "effort": "xhigh",
        "method": "auto",
        "image_analysis": False,
        "small_backend": "torch",
        "vlm_engine": "vllm",
        "table_device": "cpu",
        "dpi_default": 200,
        "dpi": 350,
        "max_render_edge_px": 3500,
    }
    assert fake.dpis == [350]


def test_the_environment_is_pinned_and_the_guard_installed_before_mineru(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _env: list[Any]
) -> None:
    """Whatever the caller exported (telemetry on, an online model source), the run
    has telemetry, usage stats and HF telemetry off, models from the local directory
    only with HF offline, the torch backend and vLLM engine pinned, tables on CPU, and
    exactly one audit hook, the network guard.
    """
    _install(monkeypatch, {"paper": []})
    os.environ["MINERU_TELEMETRY_DISABLED"] = "0"
    os.environ["MINERU_MODEL_SOURCE"] = "huggingface"
    paper = _pdf(tmp_path / "ck", "paper.pdf")

    assert _run(monkeypatch, (paper, "images")) == 0

    assert {k: os.environ[k] for k in runner.PRIVACY_ENV} == runner.PRIVACY_ENV
    assert {
        k: os.environ[k]
        for k in (
            "MINERU_MODEL_SOURCE",
            "HF_HUB_OFFLINE",
            "MINERU_MODEL_SMALL_BACKEND",
            "MINERU_MODEL_VLM_ENGINE",
            "MINERU_TABLE_DEVICE",
            "VLLM_USE_FLASHINFER_SAMPLER",
        )
    } == {
        "MINERU_MODEL_SOURCE": "local",
        "HF_HUB_OFFLINE": "1",
        "MINERU_MODEL_SMALL_BACKEND": "torch",
        "MINERU_MODEL_VLM_ENGINE": "vllm",
        "MINERU_TABLE_DEVICE": "cpu",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    assert _env == [runner._network_guard]


def test_fetch_models_downloads_the_tier_online_and_parses_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _env: list[Any]
) -> None:
    """``--fetch-models`` with no PDF: the small and VLM repos are downloaded with HF
    online (``HF_HUB_OFFLINE`` unset, source huggingface), no guard is installed, no
    parser is built. A basic tier downloads only the small models.
    """
    fake = _install(monkeypatch, {})
    os.environ["HF_HUB_OFFLINE"] = "1"
    monkeypatch.setattr(
        sys, "argv", ["_run_mineru.py", "--tier", "standard", "--fetch-models"]
    )
    assert runner.main() == 0
    assert fake.fetched == [
        ("MinerU-4_models_torch", None),
        ("MinerU2.5-Pro-2605-1.2B", None),
    ]
    assert os.environ["MINERU_MODEL_SOURCE"] == "huggingface"
    assert _env == []
    assert fake.parsers == []

    fake.fetched.clear()
    monkeypatch.setattr(
        sys, "argv", ["_run_mineru.py", "--tier", "basic", "--fetch-models"]
    )
    assert runner.main() == 0
    assert fake.fetched == [("MinerU-4_models_torch", None)]


@pytest.mark.parametrize(
    "argv",
    [
        ["--tier", "advanced"],
        ["--tier", "advanced", "--fetch-models", "--pdf", "x.pdf", "images"],
        ["--tier", "advanced", "--fetch-models", "--pdf-out", "x.pdf", "o", "images"],
    ],
)
def test_pdfs_and_fetch_models_are_exclusive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["_run_mineru.py", *argv])
    with pytest.raises(SystemExit) as exited:
        runner.main()
    assert exited.value.code == 2
    assert (
        "give one or more --pdf or --pdf-out, or --fetch-models alone"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("remote", ["server_url", "title_leveling"])
def test_a_configured_remote_service_is_exit_6_before_parsing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    remote: str,
) -> None:
    """A VLM server URL or an LLM-aided feature (which calls a remote LLM) in MinerU's
    config refuses the run: exit 6, the exact stderr line, nothing parsed.
    """
    fake = _install(monkeypatch, {"paper": []})
    if remote == "server_url":
        fake.server_url = "https://mineru.net/"
    else:
        fake.title_leveling = True
    paper = _pdf(tmp_path / "ck", "paper.pdf")
    assert _run(monkeypatch, (paper, "images")) == 6
    assert capsys.readouterr().err == (
        "ERROR: a remote VLM server or LLM-aided feature is configured; "
        "torchcell OCR runs locally only\n"
    )
    assert fake.parsed == []


class _Sock:
    def __init__(self, family: int) -> None:
        self.family = family


_LOCAL_TRAFFIC: list[tuple[str, tuple[Any, ...]]] = [
    ("socket.connect", (_Sock(socket.AF_UNIX), "/tmp/vllm.sock")),
    ("socket.connect", (_Sock(socket.AF_INET), ("127.0.0.1", 5555))),
    ("socket.connect", (_Sock(socket.AF_INET6), ("::1", 5555, 0, 0))),
    ("socket.connect", (_Sock(socket.AF_INET), ("localhost", 80))),
    ("socket.getaddrinfo", ("localhost", 80, 0, 0, 0)),
    ("socket.getaddrinfo", (None, 80, 0, 0, 0)),
    ("socket.getaddrinfo", ("127.0.0.2", 80, 0, 0, 0)),
    ("open", ("/etc/hosts", "r", 0)),
]


def test_the_network_guard_lets_local_traffic_through() -> None:
    """Unix sockets, loopback addresses and names, a ``None`` host and events other
    than connect and DNS lookups all pass: no refusal reason for any of them.
    """
    assert [runner._refusal(event, args) for event, args in _LOCAL_TRAFFIC] == [
        None
    ] * len(_LOCAL_TRAFFIC)


@pytest.mark.parametrize(
    ("event", "args", "message"),
    [
        (
            "socket.connect",
            (_Sock(socket.AF_INET), ("52.84.150.39", 443)),
            "refused connection to ('52.84.150.39', 443): MinerU OCR runs offline",
        ),
        (
            "socket.connect",
            (_Sock(socket.AF_INET), ("mineru.net", 443)),
            "refused connection to ('mineru.net', 443): MinerU OCR runs offline",
        ),
        (
            "socket.getaddrinfo",
            ("huggingface.co", 443, 0, 0, 0),
            "refused DNS lookup of 'huggingface.co': OCR is offline",
        ),
    ],
)
def test_the_network_guard_refuses_every_other_host(
    event: str, args: tuple[Any, ...], message: str
) -> None:
    with pytest.raises(runner.NetworkRefusedError) as refused:
        runner._network_guard(event, args)
    assert str(refused.value) == message


def test_a_failed_pdf_is_reported_and_the_batch_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """si1's parse raises: its job line says failed with the traceback, nothing of it
    is written, si2 is still OCR'd, and the exit code is 1.
    """
    fake = _install(monkeypatch, {"si1": ["a.jpg"], "si2": ["b.jpg"]})
    fake.fail["si1"] = RuntimeError("CUDA out of memory")
    si = tmp_path / "ck" / "si"
    si1, si2 = _pdf(si, "si1.pdf"), _pdf(si, "si2.pdf")

    assert _run(monkeypatch, (si1, "images/si1"), (si2, "images/si2")) == 1

    first, second = _jobs(capsys.readouterr().out)
    assert (first["status"], first["parse_mode"]) == ("failed", None)
    assert first["error"].rstrip().endswith("RuntimeError: CUDA out of memory")
    assert (second["status"], second["error"]) == ("ok", None)
    assert sorted(p.name for p in si.iterdir() if p.suffix == ".md") == ["si2.md"]


def test_a_rerun_replaces_only_its_own_figures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """si1 is re-run and now yields ``z1.jpg`` only: ``images/si1`` holds exactly that
    file, si2's directory and the flat pre-#579 ``images/legacy.jpg`` are byte for byte
    untouched. A further re-run in which MinerU writes no ``images/`` removes
    ``images/si1`` and still touches neither sibling.
    """
    figures = {"si1": ["a1.jpg", "b1.png"], "si2": ["c2.jpg"]}
    _install(monkeypatch, figures)
    si = tmp_path / "ck" / "si"
    si1, si2 = _pdf(si, "si1.pdf"), _pdf(si, "si2.pdf")
    (si / "images").mkdir(parents=True)
    (si / "images" / "legacy.jpg").write_bytes(b"legacy")
    assert _run(monkeypatch, (si1, "images/si1")) == 0
    assert _run(monkeypatch, (si2, "images/si2")) == 0

    figures["si1"] = ["z1.jpg"]
    assert _run(monkeypatch, (si1, "images/si1")) == 0
    assert _tree(si / "images") == ["legacy.jpg", "si1/z1.jpg", "si2/c2.jpg"]
    assert (si / "si1.md").read_text() == "# si1\n![](images/si1/z1.jpg)\n"
    assert (si / "images" / "si2" / "c2.jpg").read_bytes() == b"si2:c2.jpg"
    assert (si / "images" / "legacy.jpg").read_bytes() == b"legacy"

    figures["si1"] = []
    assert _run(monkeypatch, (si1, "images/si1")) == 0
    assert _tree(si / "images") == ["legacy.jpg", "si2/c2.jpg"]
    assert not (si / "images" / "si1").exists()
    assert (si / "si1.md").read_text() == "# si1\n"
    assert sorted(p.name for p in si.iterdir() if p.name.startswith(".")) == []


def test_the_paper_keeps_the_flat_images_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``paper.pdf`` with ``images``: figures directly under ``images/`` and the
    references exactly as MinerU wrote them. A re-run replaces the old figure.
    """
    figures = {"paper": ["p1.jpg"]}
    _install(monkeypatch, figures)
    root = tmp_path / "ck"
    paper = _pdf(root, "paper.pdf")
    assert _run(monkeypatch, (paper, "images")) == 0
    figures["paper"] = ["p2.jpg"]
    assert _run(monkeypatch, (paper, "images")) == 0

    assert _tree(root) == [
        "images/p2.jpg",
        "paper.md",
        "paper.pdf",
        "paper_content_list.json",
        "paper_middle.json",
    ]
    assert (root / "paper.md").read_text() == "# paper\n![](images/p2.jpg)\n"
    assert json.loads((root / "paper_content_list.json").read_text()) == [
        {"type": "image", "img_path": "images/p2.jpg"}
    ]


def test_a_reference_to_an_unwritten_figure_fails_the_pdf_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The markdown references ``ghost.jpg``, which MinerU did not write: the exact
    stderr line, a failed job naming the reason, exit 1; the PDF's directory gains no
    markdown, JSON, figure or scratch directory.
    """
    _install(monkeypatch, {"si1": ["a1.jpg"]}, extra_refs=["ghost.jpg"])
    si = tmp_path / "ck" / "si"
    si1 = _pdf(si, "si1.pdf")
    assert _run(monkeypatch, (si1, "images/si1")) == 1
    captured = capsys.readouterr()
    assert captured.err == "ERROR: si1.md references images/ghost.jpg, not produced\n"
    ((job),) = _jobs(captured.out)
    assert (job["status"], job["error"]) == (
        "failed",
        "the markdown references a figure MinerU did not write",
    )
    assert sorted(p.name for p in si.iterdir()) == ["si1.pdf"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("![](images/a.jpg)", "![](x/y/a.jpg)"),
        ('<td><img src="images/b.jpeg"/></td>', '<td><img src="x/y/b.jpeg"/></td>'),
        ('{"img_path": "images/a.jpg"}', '{"img_path": "x/y/a.jpg"}'),
        ("![](images/A B.PNG)", "![](x/y/A B.PNG)"),
        (
            "see https://example.org/images/logo.png and images/a.jpg",
            "see https://example.org/images/logo.png and images/a.jpg",
        ),
        ("prose images/figures stay", "prose images/figures stay"),
    ],
)
def test_rewrite_image_refs_touches_only_mineru_reference_forms(
    text: str, expected: str
) -> None:
    """Only MinerU's markdown image, HTML ``<img src=`` and content-list
    ``"img_path"`` forms are references, whatever the name's case, spaces or
    extension; a prose URL or bare ``images/...`` passes through unchecked.
    """
    produced = {"a.jpg", "b.jpeg", "A B.PNG"}
    assert runner._rewrite_image_refs(text, produced, "x/y") == expected


def test_rewrite_image_refs_refuses_an_unknown_figure() -> None:
    rewrite: Callable[[str, set[str], str], str] = runner._rewrite_image_refs
    with pytest.raises(runner.UnresolvedImageRefError) as refused:
        rewrite("![](images/a.jpg)", {"b.jpg"}, "images/si1")
    assert str(refused.value) == "references images/a.jpg, not produced"


def test_dpi_patch_reads_module_dicts_and_never_triggers_lazy_attributes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``_patch_dpi`` finds the modules that imported
    ``load_images_from_pdf_bytes_range`` by name through their ``__dict__``: a lazy
    module in ``sys.modules`` whose ``__getattr__`` would import heavy optional
    dependencies (transformers does this, reaching torchvision; CI failure on PR #585)
    is never asked for the attribute, and a ``None`` entry (an import blocked in
    ``sys.modules``) is skipped. Every importer that bound the function by name is
    patched to force the DPI, even when the caller passes one.
    """
    fake = _install(monkeypatch, {})

    class _Lazy(ModuleType):
        def __getattr__(self, name: str) -> Any:
            raise ModuleNotFoundError("No module named 'torchvision'")

    monkeypatch.setitem(sys.modules, "lazy_heavy", _Lazy("lazy_heavy"))
    monkeypatch.setitem(sys.modules, "blocked_import", None)
    images = sys.modules["mineru.backend.analysis.pdf.images"]
    original = images.load_images_from_pdf_bytes_range

    runner._patch_dpi(350)

    assert capsys.readouterr().out == "[mineru] page rasterization DPI -> 350\n"
    window = sys.modules["mineru.backend.analysis.pdf.window"]
    patched = vars(window)["load_images_from_pdf_bytes_range"]
    assert patched is not original
    assert images.load_images_from_pdf_bytes_range is patched
    patched(pdf_bytes=b"", dpi=100)
    assert fake.dpis == [350]


def test_a_rerun_after_a_failed_copy_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second run of si1 dies in the figure copy (``OSError``): the PDF is
    reported failed, ``si1.md`` still references the old figure, which is still in
    place. The third run succeeds with exactly the new figures and matching
    references, and no scratch is left.
    """
    figures = {"si1": ["old.jpg"]}
    _install(monkeypatch, figures)
    si = tmp_path / "ck" / "si"
    si1 = _pdf(si, "si1.pdf")
    assert _run(monkeypatch, (si1, "images/si1")) == 0

    figures["si1"] = ["new1.jpg", "new2.jpg"]

    def broken_copytree(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr("shutil.copytree", broken_copytree)
        assert _run(monkeypatch, (si1, "images/si1")) == 1
    ((job),) = _jobs(capsys.readouterr().out)
    assert job["error"].rstrip().endswith("OSError: disk full")
    assert (si / "si1.md").read_text() == "# si1\n![](images/si1/old.jpg)\n"
    assert _tree(si / "images") == ["si1/old.jpg"]

    assert _run(monkeypatch, (si1, "images/si1")) == 0
    assert _tree(si / "images") == ["si1/new1.jpg", "si1/new2.jpg"]
    assert (si / "si1.md").read_text() == (
        "# si1\n![](images/si1/new1.jpg)\n![](images/si1/new2.jpg)\n"
    )
    assert sorted(p.name for p in si.iterdir()) == [
        "images",
        "si1.md",
        "si1.pdf",
        "si1_content_list.json",
        "si1_middle.json",
    ]


def test_a_rerun_after_a_kill_between_the_moves_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The state a kill between the two moves leaves: the old figure moved into the
    scratch's ``.images.old``, the new one staged in ``.images.new``, nothing in
    ``images/si1``. The next run discards that scratch and ends with exactly its
    figures, references and no scratch.
    """
    figures = {"si1": ["old.jpg"]}
    _install(monkeypatch, figures)
    si = tmp_path / "ck" / "si"
    si1 = _pdf(si, "si1.pdf")
    assert _run(monkeypatch, (si1, "images/si1")) == 0
    scratch = si / ".mineru_scratch_si1"
    (scratch / ".images.old").mkdir(parents=True)
    (scratch / ".images.new").mkdir()
    (si / "images" / "si1" / "old.jpg").rename(scratch / ".images.old" / "old.jpg")
    (scratch / ".images.new" / "half.jpg").write_bytes(b"half")

    figures["si1"] = ["new.jpg"]
    assert _run(monkeypatch, (si1, "images/si1")) == 0
    assert _tree(si / "images") == ["si1/new.jpg"]
    assert (si / "si1.md").read_text() == "# si1\n![](images/si1/new.jpg)\n"
    assert not scratch.exists()


def test_a_paper_rerun_keeps_another_root_pdfs_figures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Costanzo 2016 shape: ``SOM.pdf`` at the key root writes ``images/SOM/``
    inside the paper's flat ``images/``. A ``paper.pdf`` run then a re-run replace
    only the paper's flat files; ``images/SOM/`` is byte for byte untouched.
    """
    figures = {"SOM": ["s1.jpg"], "paper": ["p1.jpg"]}
    _install(monkeypatch, figures)
    root = tmp_path / "ck"
    som, paper = _pdf(root, "SOM.pdf"), _pdf(root, "paper.pdf")
    assert _run(monkeypatch, (paper, "images"), (som, "images/SOM")) == 0
    figures["paper"] = ["p2.jpg"]
    assert _run(monkeypatch, (paper, "images")) == 0

    assert _tree(root / "images") == ["SOM/s1.jpg", "p2.jpg"]
    assert (root / "images" / "SOM" / "s1.jpg").read_bytes() == b"SOM:s1.jpg"
    assert (root / "SOM.md").read_text() == "# SOM\n![](images/SOM/s1.jpg)\n"
    assert (root / "paper.md").read_text() == "# paper\n![](images/p2.jpg)\n"

    figures["paper"] = []
    assert _run(monkeypatch, (paper, "images")) == 0
    assert _tree(root / "images") == ["SOM/s1.jpg"]


class _Killed(BaseException):
    """Raised by :class:`_Killer` in place of a filesystem operation (uncatchable)."""


class _Killer:
    """Counts the runner's filesystem operations and kills the ``at``-th one.

    Counted: ``Path.rename``, ``Path.write_text``, ``os.replace``,
    ``shutil.copytree`` and ``shutil.rmtree``, only while ``active``. A killed
    ``write_text`` first writes the first half of its text, as a kill inside the
    write would leave the file. ``fired`` says whether the kill happened.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.active = False
        self.count = 0
        self.at = 0
        self.fired = False
        originals: dict[str, Callable[..., Any]] = {
            "rename": Path.rename,
            "write_text": Path.write_text,
            "replace": os.replace,
            "copytree": shutil.copytree,
            "rmtree": shutil.rmtree,
        }

        def wrap(name: str) -> Callable[..., Any]:
            original = originals[name]

            def counted(*args: Any, **kwargs: Any) -> Any:
                if self.active:
                    self.count += 1
                    if self.count == self.at:
                        self.fired = True
                        if name == "write_text":
                            original(args[0], args[1][: len(args[1]) // 2], **kwargs)
                        raise _Killed(f"{name} #{self.count}")
                return original(*args, **kwargs)

            return counted

        monkeypatch.setattr(Path, "rename", wrap("rename"))
        monkeypatch.setattr(Path, "write_text", wrap("write_text"))
        monkeypatch.setattr(os, "replace", wrap("replace"))
        monkeypatch.setattr(shutil, "copytree", wrap("copytree"))
        monkeypatch.setattr(shutil, "rmtree", wrap("rmtree"))

    def run(
        self, monkeypatch: pytest.MonkeyPatch, pdf: Path, at: int, images: str
    ) -> int | None:
        """One runner call killed at operation ``at`` (0: never); None if killed."""
        self.count, self.at, self.fired, self.active = 0, at, False, True
        try:
            return _run(monkeypatch, (pdf, images))
        except _Killed:
            return None
        finally:
            self.active = False


def _unresolved(si: Path) -> list[str]:
    """Every figure reference in ``si1.md`` and its content list with no file."""
    missing = []
    for name in ("si1.md", "si1_content_list.json"):
        for match in runner.IMAGE_REF.finditer((si / name).read_text()):
            if not (si / "images" / match.group("name")).is_file():
                missing.append(f"{name}: {match.group('name')}")
    return missing


def _kill_sequence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kills: list[int]
) -> tuple[Path, list[bool]]:
    """Run 1 writes figures a, b, c. Each later run writes d, e and is killed at
    the given operation; a final run references a figure MinerU did not write and
    fails. Returns the ``si`` directory and whether each kill fired.
    """
    figures = {"si1": ["a.jpg", "b.jpg", "c.jpg"]}
    fake = _install(monkeypatch, figures)
    killer = _Killer(monkeypatch)
    si = tmp_path / "ck" / "si"
    si1 = _pdf(si, "si1.pdf")
    assert killer.run(monkeypatch, si1, 0, "images/si1") == 0
    figures["si1"] = ["d.jpg", "e.jpg"]
    fired = []
    for at in kills:
        killer.run(monkeypatch, si1, at, "images/si1")
        fired.append(killer.fired)
    fake.extra_refs = ["ghost.jpg"]
    assert killer.run(monkeypatch, si1, 0, "images/si1") == 1
    return si, fired


def test_any_single_kill_then_a_failing_rerun_leaves_every_reference_resolvable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real runner is killed at each of its counted operations in turn (the
    MinerU writes and the export renames, the figure copy, every move out of and into
    ``images/si1``, the markdown and content-list replacement, the scratch removal),
    then a run fails. After every such sequence each reference in the markdown and
    content list on disk resolves, and no scratch remains. The loop stops at the first
    count that no longer fires, which must be past 12 operations.
    """
    at = 1
    while True:
        with monkeypatch.context() as patch:
            si, (fired,) = _kill_sequence(patch, tmp_path / f"k{at}", [at])
        if not fired:
            break
        assert _unresolved(si) == [], f"kill at {at}"
        assert not (si / ".mineru_scratch_si1").exists()
        at += 1
    assert at > 12


def test_any_double_kill_then_a_failing_rerun_leaves_every_reference_resolvable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two consecutive killed runs (every pair of kill points, the second run's
    kills include the move-back of the first run's parked figures and the scratch
    removal), then a run that fails: every reference on disk resolves. This is
    the sequence where a recovery that deleted files lost the only copy of a, b, c.
    """
    pairs = 0
    first = 1
    while True:
        second = 1
        while True:
            with monkeypatch.context() as patch:
                si, fired = _kill_sequence(
                    patch, tmp_path / f"k{first}-{second}", [first, second]
                )
            if not fired[1]:
                break
            assert _unresolved(si) == [], f"kills at {first}, {second}"
            pairs += 1
            second += 1
        if not fired[0]:
            break
        first += 1
    assert pairs > 150


def test_a_kill_during_install_then_during_recovery_keeps_the_old_figures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reviewer's sequence: run 2 is killed after moving a, b, c aside and
    ``d.jpg`` in; run 3 is killed while moving the parked figures back (after
    ``a.jpg``); run 4 fails. ``images/si1`` holds a, b, c (and the orphan d), and
    the old markdown, which references a, b, c, resolves.
    """
    figures = {"si1": ["a.jpg", "b.jpg", "c.jpg"]}
    fake = _install(monkeypatch, figures)
    si = tmp_path / "ck" / "si"
    si1 = _pdf(si, "si1.pdf")
    assert _run(monkeypatch, (si1, "images/si1")) == 0
    figures["si1"] = ["d.jpg", "e.jpg"]
    original = Path.rename
    seen: list[tuple[str, str]] = []

    def killing_rename(self: Path, target: Any) -> Any:
        seen.append((self.parent.name, Path(target).parent.name))
        if seen[-1] == (".images.new", "si1") and Path(target).name == "e.jpg":
            raise _Killed("installing")
        if seen[-1] == (".images.old", "si1") and Path(target).name == "b.jpg":
            raise _Killed("restoring")
        return original(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", killing_rename)
        with pytest.raises(_Killed, match="installing"):
            _run(monkeypatch, (si1, "images/si1"))
        assert _tree(si / "images") == ["si1/d.jpg"]
        with pytest.raises(_Killed, match="restoring"):
            _run(monkeypatch, (si1, "images/si1"))
    assert _tree(si / "images") == ["si1/a.jpg", "si1/d.jpg"]
    fake.extra_refs = ["ghost.jpg"]
    assert _run(monkeypatch, (si1, "images/si1")) == 1
    assert _tree(si / "images") == ["si1/a.jpg", "si1/b.jpg", "si1/c.jpg", "si1/d.jpg"]
    assert (si / "si1.md").read_text() == (
        "# si1\n![](images/si1/a.jpg)\n![](images/si1/b.jpg)\n![](images/si1/c.jpg)\n"
    )
    assert _unresolved(si) == []


# --------------------------------------------------------------------------- #
# Early exits (2, 4) and a MinerU tree with no markdown.
# --------------------------------------------------------------------------- #
def test_find_first_returns_none_when_absent(tmp_path: Path) -> None:
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.md").write_text("x")
    assert runner._find_first(tmp_path, "x.md") == tmp_path / "a" / "b" / "x.md"
    assert runner._find_first(tmp_path, "y.md") is None


def test_a_missing_pdf_is_exit_2_before_anything_is_made(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second PDF of a batch is absent: exit 2 naming it, the first is not parsed."""
    fake = _install(monkeypatch, {"a": []})
    a = _pdf(tmp_path / "out", "a.pdf")
    pdf = tmp_path / "out" / "nope.pdf"
    assert _run(monkeypatch, (a, "images/a"), (pdf, "images/nope")) == 2
    assert capsys.readouterr().err == f"ERROR: PDF not found: {pdf.resolve()}\n"
    assert fake.parsed == []


@pytest.mark.parametrize("name", ["MINERU_HOME", "MINERU_MODEL_BASE_DIR"])
def test_an_unset_mineru_directory_is_exit_4_before_mineru_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    fake = _install(monkeypatch, {"si1": ["a.jpg"]})
    del os.environ[name]
    si1 = _pdf(tmp_path / "si", "si1.pdf")
    assert _run(monkeypatch, (si1, "images/si1")) == 4
    captured = capsys.readouterr()
    assert captured.err == f"ERROR: set {name} for MinerU\n"
    assert captured.out == ""
    assert fake.parsers == []
    assert _tree(tmp_path / "si") == ["si1.pdf"]


def test_no_markdown_fails_the_pdf_and_leaves_the_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``_install`` finds no markdown in the scratch: the PDF fails with the reason and
    the stderr line naming the scratch, which stays (the next run's
    ``_restore_after_kill`` + rmtree clears it).
    """
    _install(monkeypatch, {"si1": []})
    monkeypatch.setattr(runner, "_export", lambda parser, pdf, out: "txt")
    si = tmp_path / "si"
    si1 = _pdf(si, "si1.pdf")
    assert _run(monkeypatch, (si1, "images/si1")) == 1
    scratch = si.resolve() / ".mineru_scratch_si1"
    captured = capsys.readouterr()
    assert captured.err == f"ERROR: MinerU produced no si1.md under {scratch}\n"
    ((job),) = _jobs(captured.out)
    assert job["error"] == "MinerU produced no markdown"
    assert sorted(p.name for p in si.iterdir()) == [".mineru_scratch_si1", "si1.pdf"]


def test_markdown_only_output_writes_just_the_markdown_and_its_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A document with no figures: no images directory is created, the markdown,
    content list and middle JSON are written, and the scratch is removed.
    """
    _install(monkeypatch, {"paper": []})
    paper = _pdf(tmp_path / "ck", "paper.pdf")
    assert _run(monkeypatch, (paper, "images")) == 0
    assert _tree(tmp_path / "ck") == [
        "paper.md",
        "paper.pdf",
        "paper_content_list.json",
        "paper_middle.json",
    ]
    assert (tmp_path / "ck" / "paper.md").read_text() == "# paper\n"


def test_is_local_host_on_odd_inputs() -> None:
    """Bytes are decoded, a scoped IPv6 loopback passes, a non-string is not local."""
    assert runner._is_local_host(b"127.0.0.1")
    assert runner._is_local_host("::1%lo")
    assert not runner._is_local_host(12345)
    assert not runner._is_local_host("10.0.0.1")
