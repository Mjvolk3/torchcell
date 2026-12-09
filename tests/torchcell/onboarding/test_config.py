# tests/torchcell/onboarding/test_config.py
# [[tests.torchcell.onboarding.test_config]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_config.py
"""Pipeline config: defaults, partial overrides, rejected typos."""

from pathlib import Path

import pytest

from torchcell.onboarding.config import DEFAULT_MODELS, PipelineConfig, load_config
from torchcell.onboarding.state import StageName


def test_defaults_give_every_model_stage_a_model_and_a_turn_limit() -> None:
    config = load_config(None)
    model_stages = [s for s in StageName if s is not StageName.mirror]
    assert list(config.models) == model_stages
    assert list(config.max_turns) == model_stages
    assert (config.model_for(StageName.host), config.max_turns[StageName.host]) == (
        "claude-sonnet-5-5",
        60,
    )
    assert config.lean(StageName.host) is False
    assert config.limits.concurrency == 2
    assert config.limits.launch_interval_s == 30.0
    assert config.credential == "api_key"
    assert (config.min_free_gb, config.max_store_gb) == (15.0, 100.0)
    assert config.lean_stages == [
        StageName.loader,
        StageName.schema,
        StageName.register,
        StageName.build,
        StageName.review,
        StageName.pr,
        StageName.ci,
    ]


def test_a_file_overrides_only_the_keys_it_names(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text(
        '{"limits": {"concurrency": 5}, "models": {"loader": "m"}, "max_turns": {"pr": 9}}'
    )
    config = load_config(path)
    assert config.limits.concurrency == 5
    assert config.limits.rate_limit_retries == 4
    assert config.models[StageName.loader] == "m"
    assert config.models[StageName.gate] == DEFAULT_MODELS[StageName.gate]
    assert config.max_turns[StageName.pr] == 9
    assert config.max_turns[StageName.loader] == 300


def test_an_unknown_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        PipelineConfig.model_validate({"limits": {"concurency": 3}})


def test_the_store_size_threshold_must_be_positive() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        PipelineConfig.model_validate({"max_store_gb": 0})
