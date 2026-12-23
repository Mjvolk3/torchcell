# experiments/048-pputida-isoprenol-cgt/scripts/queue_dbtl_grid.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.queue_dbtl_grid]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/queue_dbtl_grid
"""Deal the 2026-12-22 forward-round grid across independent slurm chains.

Three blocks, in the order the report needs them
([[experiments.048-pputida-isoprenol-cgt.campaigns.2026-12-22-dbtl-encoder-label-grid]]):

**A, encoder.** One-hot, GenSLM, and GenSLM beside a free learned row per gene,
each with and without the graph prior, over the six forward rounds. This is the
block that answers whether a GENERAL gene encoding can stand where gene identity
stands now, which an identity encoding cannot, since it has no row for a gene the
model never saw perturbed.

**B, label.** Titer alone, titer with the proteome as a co-head, and the proteome
as a per-gene INPUT, every one of them training CRPS on both labels. The input arm
is not a design-time predictor and its rows are labeled so in the roll-up.

**C, readout and size.** The pooled readout against the flux readout, which is the
only way the metabolic module enters a prediction on this branch, over a ladder that
scales the transformer and the metabolic module TOGETHER, with the pooled readout
repeated at the top width so a gain is read against a trunk of the same size.

Each entry becomes one job; the entries are dealt round robin over LANES serial
chains, so exactly LANES run at once. An entry whose report already exists is
skipped, which makes a re-run after a dead lane safe. THE SKIP TEST READS THE
REPORT AND NOT THE QUEUE, so a second call before the first deal finishes submits
the same work twice; check ``squeue -u $USER`` first.

    python experiments/048-pputida-isoprenol-cgt/scripts/queue_dbtl_grid.py plan
    python experiments/048-pputida-isoprenol-cgt/scripts/queue_dbtl_grid.py submit \
        --lanes 4 --blocks A B C
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import subprocess
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
SUBDIR = "dbtl_grid"
RESULTS = osp.join(EXPERIMENT, "results", SUBDIR)
LAUNCHER = "experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm"
REPO = osp.dirname(osp.dirname(EXPERIMENT.rstrip("/")))

#: The six forward rounds, in campaign order. The report's headline plot is
#: R-squared against this axis, so every block covers all six.
ROUNDS = [f"dbtl_r{k}_temporal" for k in range(1, 7)]

#: The capacity the sweep chose on validation, held fixed across the grid so an
#: encoder or a label arm is never confounded with a bigger model.
HIDDEN = 96
LAYERS = 2
#: Graph regularization maps one STRING channel to one attention head, so the head
#: count is the channel count whenever the prior is on.
GRAPH_REG_HEADS = 6
PLAIN_HEADS = 4
GRAPH_REG_ON = "1e-05"
GRAPH_REG_OFF = "0"
#: Blocks B and D, the two readout halves Figure 2 plots, run three seeds so
#: every point of that figure carries a three-seed range.
LABEL_SEEDS = (42, 43, 44)
LOSS = "crps"
QUANTILE_ATOMS = 32


@dataclass(frozen=True)
class Cell:
    """One queued run: a split, a seed, a tag, and the environment that makes it."""

    block: str
    split: str
    seed: int
    tag: str
    env: dict[str, str] = field(default_factory=dict)
    extra: str = ""

    @property
    def report(self) -> str:
        """The result file this cell writes, which is also the skip test."""
        return osp.join(RESULTS, f"train_{self.split}_{self.tag}_seed{self.seed}.json")


def encoder_block() -> list[Cell]:
    """Block A: three gene encodings against the graph prior, on all six rounds."""
    encodings = [
        # name in the tag, --embeddings, --learnable-embedding
        ("onehot", "one_hot", 0),
        ("genslm", "genslm", 0),
        ("genslm_id64", "genslm", 64),
    ]
    cells = []
    for name, embeddings, learnable in encodings:
        for prior, lam, heads in (
            ("greg", GRAPH_REG_ON, GRAPH_REG_HEADS),
            ("nogreg", GRAPH_REG_OFF, PLAIN_HEADS),
        ):
            for seed in (42, 43):
                for split in ROUNDS:
                    cells.append(
                        Cell(
                            block="A",
                            split=split,
                            seed=seed,
                            tag=f"{name}-{prior}",
                            env={
                                "EMBEDDINGS": embeddings,
                                "LEARNABLE_EMBEDDING": str(learnable),
                                "GRAPH_REG": lam,
                                "HEADS": str(heads),
                            },
                        )
                    )
    return cells


def label_block() -> list[Cell]:
    """Block B: where the proteome goes, with both labels trained under CRPS."""
    arms = [
        ("titer", "", {}),
        ("cohead", "--proteome-cohead", {"PROTEOME_LOSS": "crps"}),
        ("protinput", "--proteome-input", {}),
    ]
    cells = []
    for name, extra, env in arms:
        for seed in LABEL_SEEDS:
            for split in ROUNDS:
                cells.append(
                    Cell(
                        block="B",
                        split=split,
                        seed=seed,
                        tag=f"label_{name}",
                        extra=extra,
                        env={
                            "EMBEDDINGS": "one_hot",
                            "GRAPH_REG": GRAPH_REG_ON,
                            "HEADS": str(GRAPH_REG_HEADS),
                            **env,
                        },
                    )
                )
    return cells


def readout_block() -> list[Cell]:
    """Block C: the pooled readout against the flux readout, on a joint size ladder."""
    # The flux layer's hidden width is the TRANSFORMER's width by construction: it
    # reads gene representations at its availability gate, so a layer built at any
    # other width raises on the first batch (measured 2026-12-22). Scaling the
    # metabolic side and the trunk together therefore means moving HIDDEN, which
    # scales both, with the per-reaction embedding beside it. That is what the ladder
    # below does, and it is the only joint size axis this model has.
    cells = []
    for name, flux, env in [
        ("pooled", "", {}),
        ("flux_s", "--flux", {"HIDDEN": "96", "FLUX_REACTION_EMBED": "16"}),
        ("flux_m", "--flux", {"HIDDEN": "192", "FLUX_REACTION_EMBED": "32"}),
        ("flux_l", "--flux", {"HIDDEN": "288", "FLUX_REACTION_EMBED": "48"}),
        # The pooled readout at the largest width, so a gain at flux_l is read
        # against a trunk of the same size rather than against the small pooled cell.
        ("pooled_l", "", {"HIDDEN": "288"}),
    ]:
        for split in ROUNDS:
            cells.append(
                Cell(
                    block="C",
                    split=split,
                    seed=42,
                    tag=f"readout_{name}",
                    env={
                        "EMBEDDINGS": "one_hot",
                        "GRAPH_REG": GRAPH_REG_ON,
                        "HEADS": str(GRAPH_REG_HEADS),
                        "FLUX": flux,
                        **env,
                    },
                )
            )
    return cells


def flux_label_block() -> list[Cell]:
    """Block D: the three label arms with titer read out of the metabolic module.

    Owner, 2026-12-22: titer is read from the metabolic module, so the whole
    description of metabolism is available to the readout. Blocks A and B read
    titer from the pooled head; this block repeats block B's three label arms with
    ``--flux`` at the small joint size (block C's ``flux_s``), and it is the
    configuration later blocks build on.
    """
    arms = [
        ("titer", "", {}),
        ("cohead", "--proteome-cohead", {"PROTEOME_LOSS": "crps"}),
        ("protinput", "--proteome-input", {}),
    ]
    cells = []
    for name, extra, env in arms:
        for seed in LABEL_SEEDS:
            for split in ROUNDS:
                cells.append(
                    Cell(
                        block="D",
                        split=split,
                        seed=seed,
                        tag=f"flux_{name}",
                        extra=extra,
                        env={
                            "EMBEDDINGS": "one_hot",
                            "GRAPH_REG": GRAPH_REG_ON,
                            "HEADS": str(GRAPH_REG_HEADS),
                            "FLUX": "--flux",
                            "FLUX_REACTION_EMBED": "16",
                            **env,
                        },
                    )
                )
    return cells


BLOCKS = {
    "A": encoder_block,
    "B": label_block,
    "C": readout_block,
    "D": flux_label_block,
}


def export_list(cell: Cell) -> str:
    """The job's ``--export`` value: the launcher's variables, comma separated."""
    pairs = {
        "TASK_SPLIT": cell.split,
        "SEED": str(cell.seed),
        "TAG": cell.tag,
        "LOSS": LOSS,
        "QUANTILE_ATOMS": str(QUANTILE_ATOMS),
        "HIDDEN": str(HIDDEN),
        "LAYERS": str(LAYERS),
        "RESULTS_SUBDIR": SUBDIR,
        **cell.env,
    }
    if cell.extra:
        pairs["EXTRA"] = cell.extra
    return "ALL," + ",".join(f"{k}={v}" for k, v in pairs.items())


def deal(cells: list[Cell], lanes: int, submit: bool) -> None:
    """Submit each lane as one serial dependency chain, or print the plan."""
    pending = [c for c in cells if not osp.exists(c.report)]
    print(f"{len(cells)} cells, {len(cells) - len(pending)} already reported")
    tails: list[str | None] = [None] * lanes
    for index, cell in enumerate(pending):
        lane = index % lanes
        command = ["sbatch", "--parsable"]
        if tails[lane] is not None:
            command.append(f"--dependency=afterany:{tails[lane]}")
        command += [f"--export={export_list(cell)}", LAUNCHER]
        if not submit:
            print(f"lane {lane}  {cell.block}  {cell.split}  {cell.tag}  s{cell.seed}")
            continue
        job = subprocess.run(
            command, cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        tails[lane] = job
        print(
            f"{job}  lane {lane}  {cell.block}  {cell.split}  {cell.tag} s{cell.seed}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "submit"))
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--blocks", nargs="+", default=["A", "B", "C"])
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help=(
            "keep only these seeds. The skip test is the report file, so a cell "
            "already queued and not yet run is dealt again without this."
        ),
    )
    args = parser.parse_args()
    cells: list[Cell] = []
    for name in args.blocks:
        cells += BLOCKS[name]()
    if args.seeds:
        cells = [c for c in cells if c.seed in set(args.seeds)]
    os.makedirs(RESULTS, exist_ok=True)
    deal(cells, args.lanes, args.action == "submit")


if __name__ == "__main__":
    main()
