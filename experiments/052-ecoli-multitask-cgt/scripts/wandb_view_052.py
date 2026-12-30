# experiments/052-ecoli-multitask-cgt/scripts/wandb_view_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.wandb_view_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/wandb_view_052
"""Saved W&B views for an experiment 052 round, loss curves first.

The 043 pattern (``experiments/043-expression-proteome-morphology/scripts/wandb_view_043.py``)
for the 052 multitask trainer: one saved view for the round and one per arm, in the fixed
section order

1. **Loss** -- ``train/loss`` and ``val/loss`` on ONE panel, then the target pair
   ``train/target/loss`` with ``val/target/loss``, then the per-block pair of every block
   a run of the view logged. Grouped by arm in the round view (mean with the min/max
   band), one line per run in an arm view.
2. **Target validation** -- the three metabolites' MSE, Pearson and Spearman, and the
   dead-share readout of objective 2.
3. **Per-block validation** -- each block's Pearson, Spearman and, for essentiality,
   AUROC and average precision.
4. **Train side** -- learning rate, gradient norm, graph regularization, seconds.
5. **Bookkeeping** -- every key the four sections above did not take, so a key added to
   the trainer shows up on its own panel instead of disappearing.

Runs are filtered on ``Config('round')`` (the trainer's ``--tag``) and an arm view also on
``Config('arm_label')`` (its W&B group, ``<tag>_<arm>``), both of which the trainer writes
into the run config, so nothing has to be renamed afterwards. A panel is built only for a
key that a run of that view actually logged, so the view is correct from the first run and
grows with the round; rerun it after every sync. View ids are recorded in
``results/wandb_view_ids.json`` and the views are overwritten in place afterwards, so the
links in a note stay valid.

    python experiments/052-ecoli-multitask-cgt/scripts/wandb_view_052.py --round r01
"""

from __future__ import annotations

import argparse
import json
import os.path as osp
import re
import sys

import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)

from multitask_store_052 import RESULTS, slug_of  # noqa: E402

from generate_052_cql import BLOCKS  # noqa: E402  isort:skip

ENTITY = "zhao-group"
PROJECT = "torchcell_052-ecoli-multitask-cgt"
VIEW_REGISTRY = osp.join(RESULTS, "wandb_view_ids.json")
#: Every run is shown; W&B's default is ten per panel.
MAX_RUNS_SHOWN = 1000
#: A three-epoch running average: the arms run 60 epochs, so a longer window would flatten
#: the early drop the loss panels are read for.
SMOOTHING_TYPE = "average"
SMOOTHING_WEIGHT = 3
EPOCH = "epoch"
#: Block slugs in the query's order, plus the target, which every arm trains.
BLOCK_ORDER: tuple[str, ...] = ("target", *(slug_of(d) for d, _, _, _ in BLOCKS))
#: The three target metabolites, in the order the design reports them.
TARGETS: tuple[str, ...] = ("pnto", "succ", "tyr")


def logged_keys(api: wandb.Api, round_tag: str) -> dict[str, set[str]]:
    """Keys each arm's runs logged, read from the run HISTORY, not from the summary.

    The summary holds a key that was written once at the end, which is not a curve; a
    panel is wanted only for a key that appears on an epoch row.
    """
    out: dict[str, set[str]] = {}
    for run in api.runs(f"{ENTITY}/{PROJECT}", filters={"config.round": round_tag}):
        arm = str(run.config.get("arm_label", f"{round_tag}_unknown"))
        keys: set[str] = set()
        for row in run.scan_history(page_size=500):
            keys.update(key for key, value in row.items() if value is not None)
        out.setdefault(arm, set()).update(keys)
    return out


def sections(present: set[str]) -> list[tuple[str, list[list[str]]]]:
    """The five sections as (name, list of panels), each panel a list of y keys."""
    used: set[str] = set()

    def take(keys: list[str]) -> list[str]:
        kept = [key for key in keys if key in present]
        used.update(kept)
        return kept

    loss: list[list[str]] = []
    for panel in [["train/loss", "val/loss"]] + [
        [f"train/{slug}/loss", f"val/{slug}/loss"] for slug in BLOCK_ORDER
    ]:
        kept = take(panel)
        if kept:
            loss.append(kept)

    target: list[list[str]] = []
    for metric in ("mse", "pearson", "spearman"):
        kept = take([f"val/target/{name}/{metric}" for name in TARGETS])
        if kept:
            target.append(kept)
    for panel in (
        ["val/target/pearson", "val/target/spearman"],
        ["val/dead/share_top50", "val/dead/base_rate"],
    ):
        kept = take(panel)
        if kept:
            target.append(kept)

    per_block: list[list[str]] = []
    for slug in BLOCK_ORDER:
        for metric in ("pearson", "spearman", "auroc", "average_precision"):
            kept = take([f"val/{slug}/{metric}"])
            if kept:
                per_block.append(kept)

    train: list[list[str]] = []
    for panel in (
        ["train/lr"],
        ["train/grad_norm"],
        ["train/graph_reg_loss"],
        ["seconds", "seconds/train", "seconds/val"],
        ["seconds_per_step"],
    ):
        kept = take(panel)
        if kept:
            train.append(kept)

    book = [[key] for key in sorted(present - used - {EPOCH})]
    named = [
        ("1 Loss, train and validation on one axis", loss),
        ("2 Target validation", target),
        ("3 Per-block validation", per_block),
        ("4 Train side", train),
        ("5 Bookkeeping", book),
    ]
    return [(name, panels) for name, panels in named if panels]


def registry() -> dict[str, dict[str, str]]:
    """The recorded view ids."""
    if not osp.exists(VIEW_REGISTRY):
        return {}
    return dict(json.load(open(VIEW_REGISTRY)))


def save_view(
    slot: str,
    name: str,
    panels: list[tuple[str, list[list[str]]]],
    filters: list,
    grouped: bool,
) -> str:
    """Create and register, or overwrite in place, one saved view.

    ``grouped``: one line per arm, the mean with the min/max band over that arm's runs
    (the round view); otherwise one line per run (an arm view).
    """
    built = [
        ws.Section(
            name=section,
            is_open=True,
            layout_settings=ws.SectionLayoutSettings(columns=3, rows=2),
            panel_settings=ws.SectionPanelSettings(
                smoothing_type=SMOOTHING_TYPE, smoothing_weight=SMOOTHING_WEIGHT
            ),
            panels=[
                wr.LinePlot(
                    title=" and ".join(keys),
                    x=EPOCH,
                    y=keys,
                    title_x="epoch",
                    smoothing_type=SMOOTHING_TYPE,
                    smoothing_factor=SMOOTHING_WEIGHT,
                    max_runs_to_show=MAX_RUNS_SHOWN,
                    layout=wr.Layout(w=8, h=6),
                    **(
                        {
                            "groupby": wr.Config("arm_label"),
                            "groupby_aggfunc": "mean",
                            "groupby_rangefunc": "minmax",
                        }
                        if grouped
                        else {"legend_template": "${run:displayName} ${metricName}"}
                    ),
                )
                for keys in group
            ],
        )
        for section, group in panels
    ]
    settings = ws.WorkspaceSettings(
        smoothing_type=SMOOTHING_TYPE,
        smoothing_weight=SMOOTHING_WEIGHT,
        max_runs=MAX_RUNS_SHOWN,
        sort_panels_alphabetically=False,
    )
    runset_settings = ws.RunsetSettings(
        filters=filters,
        groupby=[ws.Config("arm_label")],
        order=[ws.Ordering(ws.Metric("Name"), ascending=True)],
    )
    recorded = registry()
    view_id = recorded.get(slot, {}).get("id")
    if view_id is None:
        view = ws.Workspace(
            entity=ENTITY,
            project=PROJECT,
            name=name,
            sections=built,
            settings=settings,
            runset_settings=runset_settings,
        )
        view.save_as_new_view()
        found = re.search(r"[?&]nw=([\w-]+)", view.url)
        if found is None:
            raise ValueError(f"no view id in {view.url}")
        recorded[slot] = {"id": found.group(1), "url": view.url, "name": name}
        with open(VIEW_REGISTRY, "w") as handle:
            json.dump(recorded, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return view.url
    view = ws.Workspace.from_url(f"https://wandb.ai/{ENTITY}/{PROJECT}?nw={view_id}")
    view.name = name
    view.sections = built
    view.settings = settings
    view.runset_settings = runset_settings
    view.save()
    return view.url


def main() -> None:
    """Write the round view and one view per arm of the round."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True, help="the trainer's --tag")
    args = parser.parse_args()

    api = wandb.Api()
    keys = logged_keys(api, args.round)
    if not keys:
        raise ValueError(
            f"no run of {PROJECT} carries config.round == {args.round!r}; run the "
            "trainer with --wandb --tag first"
        )
    every = set().union(*keys.values())
    urls: list[tuple[str, str, bool]] = [
        (
            f"{args.round} (all arms)",
            save_view(
                args.round,
                f"052 {args.round}: all arms",
                sections(every),
                [ws.Config("round") == args.round],
                grouped=True,
            ),
            False,
        )
    ]
    for arm in sorted(keys):
        urls.append(
            (
                arm,
                save_view(
                    f"{args.round}/{arm}",
                    f"052 {args.round}: {arm}",
                    sections(keys[arm]),
                    [ws.Config("round") == args.round, ws.Config("arm_label") == arm],
                    grouped=False,
                ),
                True,
            )
        )
    for label, url, is_arm in urls:
        print(label)
        print(url)
        if is_arm:
            print(f"https://wandb.ai/{ENTITY}/{PROJECT}/groups/{label}/workspace")
    print(f"view ids -> {VIEW_REGISTRY}")


if __name__ == "__main__":
    main()
