# tests/torchcell/metabolism/test_ecoli_gem
# [[tests.torchcell.metabolism.test_ecoli_gem]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/metabolism/test_ecoli_gem
"""The iML1515 loader fetches at the pin, deposits once, and refuses other bytes."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cobra
import httpx
import pytest

from torchcell.metabolism import ecoli_gem
from torchcell.metabolism.ecoli_gem import load_ecoli_gem


def _toy_bytes(tmp_path: Path) -> bytes:
    model = cobra.Model("toy")
    a = cobra.Metabolite("a_c", compartment="c")
    b = cobra.Metabolite("b_c", compartment="c")
    r1 = cobra.Reaction("R1", lower_bound=-1000.0, upper_bound=1000.0)
    r1.add_metabolites({a: -1.0, b: 1.0})
    r1.gene_reaction_rule = "b0001 or (b0002 and s0001)"
    biomass = cobra.Reaction("BIOMASS", lower_bound=0.0, upper_bound=1000.0)
    biomass.add_metabolites({b: -1.0})
    model.add_reactions([r1, biomass])
    model.objective = "BIOMASS"
    path = tmp_path / "toy.json"
    cobra.io.save_json_model(model, str(path))
    return path.read_bytes()


def _client(payload: bytes, calls: list[str]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _pin(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    monkeypatch.setattr(ecoli_gem, "ECOLI_GEM_NBYTES", len(payload))
    monkeypatch.setattr(
        ecoli_gem, "ECOLI_GEM_SHA256", hashlib.sha256(payload).hexdigest()
    )


def test_first_load_fetches_from_bigg_and_deposits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing model is fetched from the BiGG URL and written with its manifest."""
    payload = _toy_bytes(tmp_path)
    _pin(monkeypatch, payload)
    calls: list[str] = []
    gem = load_ecoli_gem(gem_root=str(tmp_path / "gems"), http=_client(payload, calls))
    assert calls == ["https://bigg.ucsd.edu/static/models/iML1515.json"]
    manifest = gem.manifest()
    assert manifest.model_id == "iML1515"
    assert manifest.files[0].sha256 == hashlib.sha256(payload).hexdigest()
    assert manifest.gene_namespace == "ecoli_k12_mg1655_locus_tag"
    assert sorted(gem.gene_set) == ["b0001", "b0002", "s0001"]
    assert not (tmp_path / "gems" / "_staging" / "iML1515.json").exists()


def test_second_load_reads_the_mirror_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once deposited, the model is read from the mirror."""
    payload = _toy_bytes(tmp_path)
    _pin(monkeypatch, payload)
    root = str(tmp_path / "gems")
    load_ecoli_gem(gem_root=root, http=_client(payload, []))
    calls: list[str] = []
    gem = load_ecoli_gem(gem_root=root, http=_client(payload, calls))
    assert calls == []
    assert len(gem.model.reactions) == 2


def test_source_bytes_that_differ_from_the_pin_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes other than the pinned ones are never deposited."""
    payload = _toy_bytes(tmp_path)
    _pin(monkeypatch, payload)
    with pytest.raises(RuntimeError, match="no data-lake copy"):
        load_ecoli_gem(
            gem_root=str(tmp_path / "gems"), http=_client(payload + b" ", [])
        )
    assert not (tmp_path / "gems" / "iML1515" / "manifest.json").exists()


def test_a_mirror_recorded_under_another_hash_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deposit whose recorded sha256 is not the pin raises on load."""
    payload = _toy_bytes(tmp_path)
    _pin(monkeypatch, payload)
    root = str(tmp_path / "gems")
    load_ecoli_gem(gem_root=root, http=_client(payload, []))
    monkeypatch.setattr(ecoli_gem, "ECOLI_GEM_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="the source pins"):
        load_ecoli_gem(gem_root=root)


def test_the_real_pin_is_a_sha256_and_a_size() -> None:
    """The shipped pin has the shape of a sha256 and the size BiGG served."""
    pin: Any = ecoli_gem
    assert len(pin.ECOLI_GEM_SHA256) == 64
    assert int(pin.ECOLI_GEM_SHA256, 16) >= 0
    assert pin.ECOLI_GEM_NBYTES == 3062491
