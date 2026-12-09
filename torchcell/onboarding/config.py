# torchcell/onboarding/config.py
# [[torchcell.onboarding.config]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/config.py
# Test file: tests/torchcell/onboarding/test_config.py
"""Tunable settings of the onboarding pipeline, in one typed record.

Everything a run might want to vary lives here so two runs can be compared by
their config: the credential, the model each stage uses, turn limits, and the
pacing that keeps a batch under the account's rate limits. A JSON file passed
with ``--config`` overrides any subset of the defaults.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from torchcell.onboarding.accounts import AccountBudget
from torchcell.onboarding.state import StageName

Credential = Literal["api_key", "subscription"]

#: The model of the schema grounding review, pinned. Owner, 2026-12-07: "The growth
#: process of the ontology is extremely sensitive, and we should use the best model for
#: such a task." A config that names another model for the stage is refused
#: (``PipelineConfig.schema_model_is_pinned``), so the review is never downgraded by a
#: config file; changing the model is an edit to this line.
SCHEMA_GROUNDING_MODEL = "claude-fable-5-2"

# Starting tiers, not measured optima: reading and bookkeeping stages on the
# mid tier, the loader on the strongest model, the review on a different model
# from the one that wrote the loader. The schema stage is not a tier: see
# SCHEMA_GROUNDING_MODEL.
DEFAULT_MODELS: dict[StageName, str] = {
    StageName.gate: "claude-sonnet-5-5",
    StageName.host: "claude-sonnet-5-5",
    StageName.raw: "claude-sonnet-5-5",
    StageName.loader: "claude-fable-5-2",
    StageName.schema: SCHEMA_GROUNDING_MODEL,
    StageName.register: "claude-fable-5-2",
    StageName.build: "claude-sonnet-5-5",
    StageName.review: "claude-opus-5-5",
    StageName.pr: "claude-sonnet-5-5",
    StageName.ci: "claude-sonnet-5-5",
}
DEFAULT_MAX_TURNS: dict[StageName, int] = {
    StageName.gate: 80,
    StageName.host: 60,
    StageName.raw: 80,
    StageName.loader: 300,
    StageName.schema: 80,
    StageName.register: 200,
    StageName.build: 120,
    StageName.review: 120,
    StageName.pr: 100,
    StageName.ci: 150,
}


# Coding stages run lean; gate, host and raw keep the full session because they
# need web search to locate public data and the source a strain's paper cites.
DEFAULT_LEAN_STAGES: tuple[StageName, ...] = (
    StageName.loader,
    StageName.schema,
    StageName.register,
    StageName.build,
    StageName.review,
    StageName.pr,
    StageName.ci,
)


class Limits(BaseModel):
    """Pacing and retry settings that keep a batch under the rate limits."""

    model_config = ConfigDict(extra="forbid")

    concurrency: int = Field(
        default=2, ge=1, description="Candidates advanced at once."
    )
    launch_interval_s: float = Field(
        default=30.0, ge=0, description="Minimum seconds between two session launches."
    )
    rate_limit_retries: int = Field(
        default=4, ge=0, description="Relaunches of a session that hit a rate limit."
    )
    rate_limit_backoff_s: float = Field(
        default=120.0, ge=0, description="Wait before the first relaunch."
    )
    backoff_factor: float = Field(
        default=2.0, ge=1, description="Multiplier on the wait after each relaunch."
    )
    max_attempts: int = Field(
        default=3, ge=1, description="Sessions per stage before it is marked failed."
    )
    max_send_backs: int = Field(
        default=1,
        ge=0,
        description="Times the schema grounding review may send a candidate back to "
        "its loader session to replace a schema addition; after that a review that "
        "still replaces one blocks the candidate.",
    )


class OcrConfig(BaseModel):
    """When and how the pipeline may run MinerU OCR itself."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True, description="Let the mirror stage capture papers."
    )
    mineru_python: str | None = Field(
        default=None,
        description="Interpreter of the MinerU environment; None uses the "
        "literature subsystem's default ($TORCHCELL_MINERU_PYTHON or its built-in).",
    )
    gpu_wait_minutes: int = Field(
        default=120,
        ge=1,
        description="How long the paper capture's slurm step may queue for a GPU "
        "(srun --immediate) before the mirror stage is left pending for the next "
        "cycle. A busy GPU is a wait, never a block.",
    )


class PipelineConfig(BaseModel):
    """One run's settings; recorded in the ledger with every stage event."""

    model_config = ConfigDict(extra="forbid")

    credential: Credential = "api_key"
    account: str | None = Field(
        default=None,
        description="Whose saved credential to use: MJVOLK reads "
        "CLAUDE_CODE_OAUTH_TOKEN_MJVOLK (or ANTHROPIC_API_KEY_MJVOLK). None "
        "reads the standard variable.",
    )
    accounts: list[AccountBudget] = Field(
        default_factory=list,
        description="Subscription accounts to rotate over, in the order they are "
        "spent, each with its usage cap. Replaces 'account' when given.",
    )
    limits: Limits = Field(default_factory=Limits)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    models: dict[StageName, str] = Field(default_factory=lambda: dict(DEFAULT_MODELS))
    max_turns: dict[StageName, int] = Field(
        default_factory=lambda: dict(DEFAULT_MAX_TURNS)
    )
    min_free_gb: float = Field(
        default=15.0,
        ge=0,
        description="No session starts while $DATA_ROOT has less free space than "
        "this; raw downloads and stores land there beside running training jobs.",
    )
    min_root_free_gb: float = Field(
        default=5.0,
        ge=0,
        description="No session starts while the root disk has less free space "
        "than this: slurm writes job scripts there, so a full root fails every "
        "sbatch on the machine.",
    )
    min_worktree_free_gb: float = Field(
        default=10.0,
        ge=0,
        description="No session starts, and no candidate worktree is created, while "
        "the filesystem holding the candidate worktrees (<repo>.worktrees, on /home "
        "on GilaHyper) has less free space than this: each worktree is a full "
        "checkout that its sessions build and test in.",
    )
    max_store_gb: float = Field(
        default=100.0,
        gt=0,
        description="A dataset class whose estimated dev store exceeds this many GB "
        "is not built: the build stage blocks with needs-owner-decision and the "
        "estimate, before any session or slurm job starts.",
    )
    lean_stages: list[StageName] = Field(
        default_factory=lambda: list(DEFAULT_LEAN_STAGES),
        description="Stages run with --bare (small fixed prompt, no web search).",
    )

    @model_validator(mode="after")
    def rotation_is_subscription_only(self) -> "PipelineConfig":
        """Usage caps exist only for subscription plans."""
        if self.accounts and self.credential != "subscription":
            raise ValueError("'accounts' needs credential 'subscription'")
        return self

    @model_validator(mode="after")
    def schema_model_is_pinned(self) -> "PipelineConfig":
        """The schema grounding review runs on SCHEMA_GROUNDING_MODEL, nothing else."""
        named = self.models.get(StageName.schema, SCHEMA_GROUNDING_MODEL)
        if named != SCHEMA_GROUNDING_MODEL:
            raise ValueError(
                f"models.schema is pinned to {SCHEMA_GROUNDING_MODEL}, got {named}: "
                "the schema grounding review is not run on another model"
            )
        return self

    def model_for(self, stage: StageName) -> str:
        """The model a stage's session runs on; the schema stage's is the pinned one."""
        if stage is StageName.schema:
            return SCHEMA_GROUNDING_MODEL
        return self.models[stage]

    def lean(self, stage: StageName) -> bool:
        """Whether the stage runs with --bare, which only an API key can use."""
        return self.credential == "api_key" and stage in self.lean_stages


def load_config(path: Path | None) -> PipelineConfig:
    """The defaults, with the JSON file's keys laid over them when one is given."""
    if path is None:
        return PipelineConfig()
    given = PipelineConfig.model_validate_json(path.read_text())
    return given.model_copy(
        update={
            "models": {**DEFAULT_MODELS, **given.models},
            "max_turns": {**DEFAULT_MAX_TURNS, **given.max_turns},
        }
    )
