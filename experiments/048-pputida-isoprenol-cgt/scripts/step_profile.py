# experiments/048-pputida-isoprenol-cgt/scripts/step_profile.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.step_profile]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/step_profile
r"""Measure where one training step of the 048 CGT goes, and what a card holds.

Three questions, all measured rather than projected:

1. **Where does a step go?** Wall time per step, split across the transformer
   trunk, the per-record perturbation transform, the graph-regularization term,
   the readout heads, the loss, the backward pass and the optimizer. The split is
   taken by wrapping the exact callables that implement each phase and calling
   ``torch.cuda.synchronize()`` at both ends, so a phase's number is GPU work
   completed, not kernels queued. That serialization costs something, so the
   uninstrumented step time is measured in the same run and reported beside the
   sum of the phases; read the split as a share and the uninstrumented number as
   the pace.

2. **What does a model hold?** Peak allocated and peak reserved GPU memory per
   configuration, plus the process footprint ``nvidia-smi`` reports, which is the
   number that decides how many processes share a card because it includes the
   CUDA context the allocator does not see.

3. **Does throughput scale when several share a card?** Answered by launching
   actual concurrent processes with ``--concurrency-worker`` and comparing their
   measured records per second against one process alone. Nothing here is
   extrapolated from the single-process number.

The sibling branch ``feat/030-token-affine`` found that most of a step computed
per-record rows no readout used, and added a rows-only fast path. That path is NOT
on this branch, and the 048 titer head is built with ``use_gene_pool=True``, which
pools over ALL gene rows, so the fast path is blocked here by construction. This
profile is what replaces it: the honest statement of where the step goes.

Run::

    PYTHONPATH=<worktree root> CUDA_VISIBLE_DEVICES=1 python \\
        experiments/048-pputida-isoprenol-cgt/scripts/step_profile.py

One rung only, for a quick check::

    ... step_profile.py --only small --steps 10 --no-concurrency
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from pputida_cgt_data import (  # noqa: E402
    build_datamodule,
    build_dataset,
    campaign_table,
)
from train_isoprenol_cgt import (  # noqa: E402
    RESULTS,
    build_model,
    crps_loss,
    graph_regularization,
    task_splits,
    titer_targets,
)

#: The configurations profiled, in width order. ``heads`` is pinned to 6 wherever
#: graph regularization runs, because the regularizer maps one STRING channel to
#: one attention head and this cell graph has exactly 6 gene-gene channels.
#:
#: That pin is why the third rung is 264 wide rather than the 256 asked for. The
#: width has to divide by BOTH head counts of this backbone: the 6 trunk heads the
#: regularizer requires, and the 8 cross-attention heads
#: ``EquivariantPerturbationTransform`` is built with by default, which no flag of
#: this experiment changes. 256 fails the first (``hidden_dim 256 must be
#: divisible by num_heads 6``) and 252 fails the second (``embed_dim must be
#: divisible by num_heads``), so the admissible widths near 256 are multiples of
#: 24, and 264 is the nearest. A rung whose with-regularizer and
#: without-regularizer arms used different head counts would not be a pair, so
#: changing ``heads`` for one arm was not an option.
CONFIGURATIONS: dict[str, dict[str, int]] = {
    "small": {"hidden": 96, "layers": 2, "heads": 6},
    "medium": {"hidden": 192, "layers": 4, "heads": 6},
    "large": {"hidden": 264, "layers": 6, "heads": 6},
}


class PhaseTimer:
    """Accumulate GPU-synchronized wall time per named phase.

    Wraps a bound callable in place, so the phase measured is the one the forward
    pass actually calls rather than a reimplementation of it. ``torch.cuda``
    synchronizes at both ends of every wrapped call, which is what makes the
    numbers additive; the cost of that is reported as the gap between the sum of
    the phases and the uninstrumented step.
    """

    def __init__(self) -> None:
        """Start with an empty ledger and no patches."""
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self._patched: list[tuple[Any, str, Callable[..., Any]]] = []

    def add(self, name: str, seconds: float) -> None:
        """Record one observation of ``name``."""
        self.totals[name] = self.totals.get(name, 0.0) + seconds
        self.counts[name] = self.counts.get(name, 0) + 1

    def wrap(self, owner: Any, attribute: str, name: str) -> None:
        """Replace ``owner.attribute`` with a timed version, recorded as ``name``."""
        original = getattr(owner, attribute)

        def timed(*args: Any, **kwargs: Any) -> Any:
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = original(*args, **kwargs)
            torch.cuda.synchronize()
            self.add(name, time.perf_counter() - started)
            return result

        setattr(owner, attribute, timed)
        self._patched.append((owner, attribute, original))

    def unwrap(self) -> None:
        """Restore every patched callable."""
        for owner, attribute, original in reversed(self._patched):
            setattr(owner, attribute, original)
        self._patched = []

    def reset(self) -> None:
        """Clear the ledger, keeping the patches in place."""
        self.totals = {}
        self.counts = {}

    def timed_block(self, name: str) -> Any:
        """A context manager timing an arbitrary block, recorded as ``name``."""
        timer = self

        class _Block:
            def __enter__(self) -> None:
                torch.cuda.synchronize()
                self.started = time.perf_counter()

            def __exit__(self, *exc: Any) -> None:
                torch.cuda.synchronize()
                timer.add(name, time.perf_counter() - self.started)

        return _Block()


def instrument(model: nn.Module, timer: PhaseTimer) -> None:
    """Wrap the callables that implement each forward phase.

    * ``trunk`` is the sum over the transformer blocks' own forwards.
    * ``perturbation_transform`` is the per-record Python loop in
      ``EquivariantPerturbationTransform.forward``.
    * ``graph_regularization`` is the KL term, which the parent computes inside the
      block loop but AFTER each block returns, so it is not inside ``trunk``.
    * ``readout`` is the inherited perturbation head plus the titer head.
    """
    for layer in cast(nn.ModuleList, model.transformer_layers):
        timer.wrap(layer, "forward", "trunk")
    timer.wrap(model.perturbation_transform, "forward", "perturbation_transform")
    timer.wrap(model, "compute_graph_regularization_loss", "graph_regularization")
    timer.wrap(model.perturbation_head, "forward", "readout")
    timer.wrap(model.titer_head, "forward", "readout")


def compute_apps(card_uuid: str) -> list[tuple[int, float]]:
    """Every process on this card, as ``(pid, MiB)``, from ``nvidia-smi``."""
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    found: list[tuple[int, float]] = []
    for line in query.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[1].removeprefix("GPU-") == card_uuid:
            found.append((int(parts[0]), float(parts[2])))
    return found


def process_memory_mib(card_uuid: str) -> float:
    """GPU memory this process holds, as ``nvidia-smi`` reports it.

    The allocator's reserved figure leaves out the CUDA context, the kernels and
    cuBLAS/cuDNN workspaces, which together run to hundreds of MiB per process and
    are exactly what a second process on the same card has to pay again. This is
    therefore the number the concurrency answer is based on.
    """
    mine = os.getpid()
    for pid, used in compute_apps(card_uuid):
        if pid == mine:
            return used
    raise RuntimeError(
        f"nvidia-smi lists no compute app for pid {mine} on GPU {card_uuid}; the "
        "process footprint could not be read"
    )


def card_state(card_uuid: str) -> dict[str, Any]:
    """Who else is on the card, and what its clock and temperature are.

    Recorded with every row because this machine's cards are shared: the 048
    round's own slurm jobs land on them while a profile runs, and a neighbor both
    steals SM time and pushes the card into a thermal or power cap. A step time
    measured beside a neighbor is a real number about a shared card, not a wrong
    one, but it is NOT the same quantity as a step time measured alone, so the
    condition is carried in the row rather than left to be assumed.
    """
    mine = os.getpid()
    others = [(pid, used) for pid, used in compute_apps(card_uuid) if pid != mine]
    query = subprocess.run(
        [
            "nvidia-smi",
            # nvidia-smi matches a UUID only with its "GPU-" prefix, which
            # torch's device property drops.
            f"--id=GPU-{card_uuid}",
            "--query-gpu=clocks.sm,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    clock, temperature, utilization = [
        part.strip() for part in query.stdout.strip().split(",")
    ]
    return {
        "other_processes": len(others),
        "other_process_mib": sum(used for _, used in others),
        "other_pids": [pid for pid, _ in others],
        "sm_clock_mhz": float(clock),
        "temperature_c": float(temperature),
        "card_utilization_percent": float(utilization),
    }


def profile_configuration(
    dataset: Any,
    module: Any,
    cell_graph: Any,
    device: torch.device,
    config: dict[str, int],
    graph_reg: bool,
    steps: int,
    warmup: int,
    loss_name: str,
    quantile_atoms: int,
    seed: int,
) -> dict[str, Any]:
    """Time one configuration and return its row of the table."""
    torch.manual_seed(seed)
    graph_reg_config = None
    graph_reg_lambda = 0.0
    if graph_reg:
        graph_reg_lambda = 0.1
        graph_reg_config = graph_regularization(
            dataset,
            layer=1,
            lam=graph_reg_lambda,
            n_layers=config["layers"],
            n_heads=config["heads"],
        )
    param_dim = quantile_atoms if loss_name == "crps" else 1
    model = build_model(
        dataset,
        config["hidden"],
        config["layers"],
        config["heads"],
        0.1,
        device,
        graph_reg_config=graph_reg_config,
        graph_reg_lambda=graph_reg_lambda,
        param_dim=param_dim,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()

    batches = []
    for batch in module.train_dataloader():
        batches.append(batch.to(device))
        if len(batches) >= warmup + steps:
            break
    if len(batches) < warmup + steps:
        raise ValueError(
            f"the training loader yielded {len(batches)} batches and the profile "
            f"needs {warmup + steps}; lower --steps"
        )

    def one_step(batch: Any, timer: PhaseTimer | None) -> int:
        raw, _ = titer_targets(batch)
        target = (raw - float(raw.mean())) / 1.0
        if timer is None:
            _, reps = model(cell_graph, batch)
            prediction = reps["head_outputs"]["titer"]
            objective = (
                crps_loss(prediction, target)
                if loss_name == "crps"
                else loss_fn(prediction, target)
            )
            loss = objective + reps["graph_reg_loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            return int(batch.num_graphs)
        with timer.timed_block("forward_total"):
            _, reps = model(cell_graph, batch)
        prediction = reps["head_outputs"]["titer"]
        with timer.timed_block("loss"):
            objective = (
                crps_loss(prediction, target)
                if loss_name == "crps"
                else loss_fn(prediction, target)
            )
            loss = objective + reps["graph_reg_loss"]
        optimizer.zero_grad()
        with timer.timed_block("backward"):
            loss.backward()
        with timer.timed_block("optimizer"):
            optimizer.step()
        return int(batch.num_graphs)

    # Warmup: allocator growth, autotuning and the first-call overheads land here.
    for batch in batches[:warmup]:
        one_step(batch, None)
    torch.cuda.synchronize()

    # Pass 1, uninstrumented: the pace, with no synchronization inside the step.
    card_uuid = str(torch.cuda.get_device_properties(device).uuid)
    torch.cuda.reset_peak_memory_stats(device)
    records = 0
    state_before = card_state(card_uuid)
    started = time.perf_counter()
    for batch in batches[warmup : warmup + steps]:
        records += one_step(batch, None)
    torch.cuda.synchronize()
    plain_seconds = time.perf_counter() - started
    state_after = card_state(card_uuid)
    peak_allocated = torch.cuda.max_memory_allocated(device) / 2**20
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**20
    footprint = process_memory_mib(card_uuid)

    # Pass 2, instrumented: the split, synchronized at every phase boundary.
    timer = PhaseTimer()
    instrument(model, timer)
    timer.reset()
    started = time.perf_counter()
    for batch in batches[warmup : warmup + steps]:
        one_step(batch, timer)
    torch.cuda.synchronize()
    instrumented_seconds = time.perf_counter() - started
    timer.unwrap()

    phases = {
        name: 1000.0 * total / steps for name, total in sorted(timer.totals.items())
    }
    accounted = sum(
        phases.get(name, 0.0)
        for name in (
            "trunk",
            "perturbation_transform",
            "graph_regularization",
            "readout",
        )
    )
    phases["forward_other"] = phases["forward_total"] - accounted
    row = {
        "hidden": config["hidden"],
        "layers": config["layers"],
        "heads": config["heads"],
        "graph_regularization": graph_reg,
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "steps_timed": steps,
        "warmup_steps": warmup,
        "records": records,
        "ms_per_step_uninstrumented": 1000.0 * plain_seconds / steps,
        "ms_per_step_instrumented": 1000.0 * instrumented_seconds / steps,
        "records_per_second": records / plain_seconds,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "process_footprint_mib": footprint,
        "card_state_before": state_before,
        "card_state_after": state_after,
        "alone_on_card": state_before["other_processes"] == 0
        and state_after["other_processes"] == 0,
        "phase_ms": phases,
    }
    torch.cuda.empty_cache()
    return row


def concurrency_trial(
    processes: int, config_name: str, steps: int, warmup: int, seed: int
) -> dict[str, Any]:
    """Launch ``processes`` copies of this script as workers and time them.

    Each worker runs the same configuration on the same card and prints its own
    records per second; the trial reports the sum. The comparison against one
    process is MEASURED here, not inferred from the single-process row.
    """
    command = [
        sys.executable,
        osp.abspath(__file__),
        "--concurrency-worker",
        "--only",
        config_name,
        "--steps",
        str(steps),
        "--warmup",
        str(warmup),
        "--seed",
        str(seed),
    ]
    started = time.perf_counter()
    running = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        for _ in range(processes)
    ]
    outputs = [worker.communicate()[0].decode() for worker in running]
    elapsed = time.perf_counter() - started
    rates: list[float] = []
    footprints: list[float] = []
    neighbors: list[int] = []
    for output in outputs:
        line = [row for row in output.splitlines() if row.startswith("WORKER ")]
        if len(line) != 1:
            raise RuntimeError(
                f"a concurrency worker printed {len(line)} result lines; its "
                f"output was: {output[-2000:]!r}"
            )
        payload = json.loads(line[0][len("WORKER ") :])
        rates.append(payload["records_per_second"])
        footprints.append(payload["process_footprint_mib"])
        neighbors.append(
            max(
                payload["card_state_before"]["other_processes"],
                payload["card_state_after"]["other_processes"],
            )
        )
    return {
        "processes": processes,
        "wall_seconds_including_startup": elapsed,
        "per_process_records_per_second": rates,
        "aggregate_records_per_second": sum(rates),
        "per_process_footprint_mib": footprints,
        "aggregate_footprint_mib": sum(footprints),
        # Each worker sees the OTHER workers of its own trial as neighbors, so the
        # expected count is processes - 1; anything above that is a job from
        # elsewhere on the machine sharing the card during the trial.
        "per_process_neighbors": neighbors,
        "expected_neighbors": processes - 1,
    }


def main() -> None:
    """Profile every configuration, measure concurrency, write the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-split", default="dbtl_r6_temporal")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=("mse", "crps"), default="mse")
    parser.add_argument("--quantile-atoms", type=int, default=32)
    parser.add_argument(
        "--only",
        default=None,
        choices=tuple(CONFIGURATIONS),
        help="profile one configuration instead of all three",
    )
    parser.add_argument("--no-concurrency", action="store_true")
    parser.add_argument(
        "--concurrency-worker",
        action="store_true",
        help=(
            "run as one worker of a concurrency trial: profile the named "
            "configuration with graph regularization off and print one WORKER "
            "<json> line, nothing else"
        ),
    )
    parser.add_argument(
        "--concurrency-processes",
        default="1,2,3",
        help="comma-separated process counts to measure on one card",
    )
    args = parser.parse_args()

    device = torch.device("cuda")
    dataset = build_dataset(
        embedding_names=("one_hot",), use_metabolism=True, with_proteome=False
    )
    table = campaign_table(dataset)
    splits = task_splits(table, args.task_split)
    splits.pop("refit", None)
    module = build_datamodule(
        dataset,
        splits,
        batch_size=args.batch_size,
        num_workers=0,
        seed=args.seed,
        cache_tag=f"{args.task_split}_profile",
    )
    cell_graph = dataset.cell_graph.to(device)

    names = [args.only] if args.only is not None else list(CONFIGURATIONS)

    if args.concurrency_worker:
        row = profile_configuration(
            dataset,
            module,
            cell_graph,
            device,
            CONFIGURATIONS[names[0]],
            graph_reg=False,
            steps=args.steps,
            warmup=args.warmup,
            loss_name=args.loss,
            quantile_atoms=args.quantile_atoms,
            seed=args.seed,
        )
        print(
            "WORKER "
            + json.dumps(
                {
                    "records_per_second": row["records_per_second"],
                    "ms_per_step_uninstrumented": row["ms_per_step_uninstrumented"],
                    "process_footprint_mib": row["process_footprint_mib"],
                    "card_state_before": row["card_state_before"],
                    "card_state_after": row["card_state_after"],
                }
            )
        )
        return

    rows: list[dict[str, Any]] = []
    for name in names:
        for graph_reg in (False, True):
            # An out-of-memory is a RESULT here, not an error to recover from: the
            # question this file answers is what fits on one card, and a
            # configuration that does not fit has to appear in the table as one
            # that does not fit. Nothing else is caught, and the row carries no
            # timing, so a reader cannot mistake it for a measured pace.
            try:
                row = profile_configuration(
                    dataset,
                    module,
                    cell_graph,
                    device,
                    CONFIGURATIONS[name],
                    graph_reg=graph_reg,
                    steps=args.steps,
                    warmup=args.warmup,
                    loss_name=args.loss,
                    quantile_atoms=args.quantile_atoms,
                    seed=args.seed,
                )
            except torch.cuda.OutOfMemoryError as exhausted:
                # The card state goes in the row too: on a shared machine an OOM
                # can mean the configuration does not fit a 48 GB card, or that a
                # neighbor held most of it at that moment, and the two are
                # different findings.
                state = card_state(str(torch.cuda.get_device_properties(device).uuid))
                torch.cuda.empty_cache()
                rows.append(
                    {
                        "configuration": name,
                        **CONFIGURATIONS[name],
                        "graph_regularization": graph_reg,
                        "out_of_memory": True,
                        "card_state_at_oom": state,
                        "message": str(exhausted).splitlines()[0],
                    }
                )
                print(
                    f"{name:<7} hidden {CONFIGURATIONS[name]['hidden']:>3} layers "
                    f"{CONFIGURATIONS[name]['layers']} graph_reg "
                    f"{str(graph_reg):<5} OUT OF MEMORY on one card"
                )
                continue
            row["configuration"] = name
            rows.append(row)
            neighbors = max(
                row["card_state_before"]["other_processes"],
                row["card_state_after"]["other_processes"],
            )
            print(
                f"{name:<7} hidden {row['hidden']:>3} layers {row['layers']} "
                f"graph_reg {str(graph_reg):<5} "
                f"{row['ms_per_step_uninstrumented']:>7.1f} ms/step  "
                f"{row['records_per_second']:>6.1f} rec/s  peak "
                f"{row['peak_reserved_mib']:>7.0f} MiB reserved, "
                f"{row['process_footprint_mib']:>7.0f} MiB process, "
                f"{neighbors} neighbors, "
                f"{row['card_state_after']['sm_clock_mhz']:.0f} MHz"
            )
            for phase, value in sorted(
                row["phase_ms"].items(), key=lambda item: -item[1]
            ):
                print(f"    {phase:<24}{value:>8.2f} ms")

    concurrency: list[dict[str, Any]] = []
    if not args.no_concurrency:
        trial_config = names[0] if args.only is not None else "small"
        for count in [int(c) for c in args.concurrency_processes.split(",") if c]:
            trial = concurrency_trial(
                count, trial_config, args.steps, args.warmup, args.seed
            )
            trial["configuration"] = trial_config
            concurrency.append(trial)
            print(
                f"concurrency {count}: aggregate "
                f"{trial['aggregate_records_per_second']:.1f} rec/s, per process "
                f"{[round(r, 1) for r in trial['per_process_records_per_second']]}, "
                f"footprint {trial['aggregate_footprint_mib']:.0f} MiB"
            )

    card = torch.cuda.get_device_properties(device)
    report = {
        "device": card.name,
        "device_total_mib": card.total_memory / 2**20,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "task_split": args.task_split,
        "batch_size": args.batch_size,
        "loss": args.loss,
        "steps_timed": args.steps,
        "warmup_steps": args.warmup,
        "timing_method": (
            "two passes over the same batches: one uninstrumented for the pace, "
            "one with torch.cuda.synchronize() at every phase boundary for the "
            "split. Read ms_per_step_uninstrumented as the pace and phase_ms as "
            "the shares; their difference is the synchronization cost"
        ),
        "card_sharing_note": (
            "GilaHyper's cards are shared: this round's own slurm jobs land on "
            "them while a profile runs. Every row carries card_state_before and "
            "card_state_after (neighbor count, neighbor memory, SM clock, "
            "temperature) and alone_on_card, so a step time measured beside a "
            "neighbor is readable as such. Peak memory is per process and is not "
            "affected by a neighbor; step time is"
        ),
        "memory_note": (
            "peak_reserved_mib is the allocator's high-water mark; "
            "process_footprint_mib is what nvidia-smi attributes to the process "
            "and includes the CUDA context, so it is the figure a card's capacity "
            "is divided by"
        ),
        "rows": rows,
        "concurrency": concurrency,
    }
    out = osp.join(RESULTS, "step_profile.json")
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
