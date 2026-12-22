# experiments/048-pputida-isoprenol-cgt/scripts/crps_reference_check.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.crps_reference_check]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/crps_reference_check
r"""Check the trainer's CRPS against a brute-force reference, on random tensors.

The trainer scores a K-atom predictive distribution with the PINBALL form: the
mean quantile loss over the midpoint levels ``q_k = (k - 1/2) / K``, applied to
the k-th smallest atom, times 2. The ENERGY form of the same score, which is the
definition with no quadrature in it, is

.. math::
    \mathrm{CRPS}(F, y) = \mathbb{E}|X - y| - \tfrac{1}{2}\mathbb{E}|X - X'|

for ``X, X'`` drawn independently from ``F``. For the equal-weight empirical
distribution on K atoms that is exactly
``mean_k |x_k - y| - (1 / (2 K^2)) * sum_i sum_j |x_i - x_j|``, computed here with
an explicit double loop in float64 rather than vectorized, so the reference shares
no code with the implementation under test.

The two agree EXACTLY (to floating point), not approximately: the midpoint grid is
what makes the pinball sum the score itself rather than a quadrature of it. A
visible gap would mean the level grid or the sort is wrong, which is the failure
mode this file exists to catch, because a wrong level grid still trains and still
produces a plausible loss curve.

Also checked here, because each is a property an interval report depends on:

* the median read off the atoms is the mean of the two central order statistics at
  even K and the middle one at odd K,
* a permutation of the atoms leaves the CRPS unchanged, which is what the sort is
  for,
* the gradient reaches every atom,
* the score moves the right way under a shift and a rescaling of the predictive
  distribution,
* coverage of the central interval on a well-specified Gaussian predictive
  distribution lands at the nominal level.

Run::

    PYTHONPATH=<worktree root> python \
        experiments/048-pputida-isoprenol-cgt/scripts/crps_reference_check.py
"""

from __future__ import annotations

import os.path as osp
import sys

import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from train_isoprenol_cgt import (  # noqa: E402
    NOMINAL_COVERAGE,
    crps_loss,
    distribution_metrics,
    head_point,
)


def reference_crps(atoms: torch.Tensor, label: float) -> float:
    """CRPS of the equal-weight empirical distribution, by explicit double loop.

    ``mean|X - y| - 0.5 * mean|X - X'|``, with both expectations written out over
    every atom and every ordered pair of atoms. Deliberately the slow form: it
    shares no indexing, no sort and no level grid with the implementation it
    checks.
    """
    values = [float(x) for x in atoms]
    n_atoms = len(values)
    first = sum(abs(x - label) for x in values) / n_atoms
    second = 0.0
    for x in values:
        for other in values:
            second += abs(x - other)
    second /= n_atoms * n_atoms
    return first - 0.5 * second


def check_agreement() -> float:
    """Return the largest absolute pinball-versus-energy gap over random cases."""
    torch.manual_seed(0)
    worst = 0.0
    cases = []
    for n_atoms in (1, 2, 3, 4, 5, 8, 16, 32, 64):
        for scale in (0.01, 1.0, 50.0):
            atoms = torch.randn(7, 1, n_atoms, dtype=torch.float64) * scale
            labels = torch.randn(7, 1, dtype=torch.float64) * scale
            implementation = [
                float(crps_loss(atoms[i : i + 1], labels[i : i + 1])) for i in range(7)
            ]
            reference = [
                reference_crps(atoms[i, 0], float(labels[i, 0])) for i in range(7)
            ]
            gaps = [abs(a - b) for a, b in zip(implementation, reference)]
            worst = max(worst, max(gaps))
            cases.append((n_atoms, scale, max(gaps)))
    print("worst gap per (K, scale):")
    for n_atoms, scale, gap in cases:
        print(f"  K {n_atoms:>3}  scale {scale:>6}  gap {gap:.3e}")
    # The batch mean must also equal the mean of the per-record references.
    atoms = torch.randn(64, 1, 32, dtype=torch.float64) * 3.0
    labels = torch.randn(64, 1, dtype=torch.float64) * 3.0
    batch_mean = float(crps_loss(atoms, labels))
    reference_mean = (
        sum(reference_crps(atoms[i, 0], float(labels[i, 0])) for i in range(64)) / 64
    )
    batch_gap = abs(batch_mean - reference_mean)
    print(
        f"\nbatch of 64, K 32: implementation {batch_mean:.12f}, reference "
        f"{reference_mean:.12f}, gap {batch_gap:.3e}"
    )
    worst = max(worst, batch_gap)
    return worst


def check_median() -> None:
    """The point read off the head is the median, both parities of K."""
    even = torch.tensor([[[3.0, 1.0, 4.0, 2.0]]])
    odd = torch.tensor([[[3.0, 1.0, 4.0, 2.0, 10.0]]])
    even_point = float(head_point(even))
    odd_point = float(head_point(odd))
    if even_point != 2.5:
        raise ValueError(f"even-K median is {even_point}, expected 2.5")
    if odd_point != 3.0:
        raise ValueError(f"odd-K median is {odd_point}, expected 3.0")
    point = torch.randn(5, 1)
    if not torch.equal(head_point(point), point):
        raise ValueError("a point head's output was altered by head_point")
    print(f"median: even-K {even_point}, odd-K {odd_point}, point head untouched")


def check_permutation_invariance() -> None:
    """Shuffling the atoms of a record leaves the score unchanged."""
    torch.manual_seed(1)
    atoms = torch.randn(4, 1, 16, dtype=torch.float64)
    labels = torch.randn(4, 1, dtype=torch.float64)
    shuffled = atoms[:, :, torch.randperm(16)]
    before = float(crps_loss(atoms, labels))
    after = float(crps_loss(shuffled, labels))
    print(f"permutation: {before:.12f} vs {after:.12f}, gap {abs(before - after):.3e}")
    if abs(before - after) > 1e-12:
        raise ValueError("the CRPS changed under a permutation of the atoms")


def check_gradient() -> None:
    """Every atom receives a gradient."""
    atoms = torch.randn(3, 1, 8, requires_grad=True)
    labels = torch.randn(3, 1)
    crps_loss(atoms, labels).backward()
    grad = atoms.grad
    if grad is None:
        raise ValueError("no gradient reached the atoms")
    zero_rows = int((grad.abs().sum(dim=2) == 0).sum())
    print(
        f"gradient: {int((grad != 0).sum())} of {grad.numel()} atom entries have a "
        f"nonzero gradient, {zero_rows} records with none"
    )
    if zero_rows != 0:
        raise ValueError("a record's atoms received no gradient at all")


def gaussian_quantile(levels: torch.Tensor) -> torch.Tensor:
    """The standard-normal quantile function, from ``erfinv``.

    ``Phi^{-1}(p) = sqrt(2) * erfinv(2p - 1)``, written out rather than taken from
    ``torch.distributions`` so the reference side of this file stays elementary.
    """
    return torch.sqrt(torch.tensor(2.0, dtype=levels.dtype)) * torch.erfinv(
        2.0 * levels - 1.0
    )


def check_propriety() -> None:
    """The score moves the right way as a distribution is shifted and rescaled.

    The label is fixed at 0 and the candidates are the K midpoint quantiles of a
    Gaussian, so the comparison is between whole distributions rather than between
    point predictions. Against a SINGLE label a sharper centered distribution
    always scores better, which is why propriety is a statement in expectation over
    labels; the coverage check below is the one that exercises it, by drawing the
    labels from the distribution the atoms describe.
    """
    n_atoms = 64
    levels = (torch.arange(n_atoms, dtype=torch.float64) + 0.5) / n_atoms
    base = gaussian_quantile(levels)
    label = torch.zeros(1, 1, dtype=torch.float64)
    scores = {
        "centered, sd 1": float(crps_loss(base.view(1, 1, -1), label)),
        "shifted +1, sd 1": float(crps_loss((base + 1.0).view(1, 1, -1), label)),
        "shifted -2, sd 1": float(crps_loss((base - 2.0).view(1, 1, -1), label)),
        "centered, sd 4": float(crps_loss((base * 4.0).view(1, 1, -1), label)),
        "centered, sd 0.2": float(crps_loss((base * 0.2).view(1, 1, -1), label)),
    }
    for name, value in scores.items():
        print(f"  {name:<20} CRPS {value:.6f}")
    if scores["centered, sd 1"] >= scores["shifted +1, sd 1"]:
        raise ValueError("a shifted distribution did not score worse")
    if scores["centered, sd 1"] >= scores["shifted -2, sd 1"]:
        raise ValueError("a distribution shifted further did not score worse")
    if scores["centered, sd 4"] <= scores["centered, sd 0.2"]:
        raise ValueError(
            "a wide centered distribution scored better than a narrow one against "
            "a single label, which is the wrong direction for a point label"
        )


def check_coverage() -> None:
    """Coverage of the central interval on a well-specified predictive model.

    Labels are drawn from the SAME Gaussian the atoms are the quantiles of, so the
    empirical share inside the central 80 percent should land near 0.80 up to the
    sampling error of 20,000 draws (about 0.003).
    """
    torch.manual_seed(2)
    n_records = 20000
    n_atoms = 32
    levels = (torch.arange(n_atoms, dtype=torch.float64) + 0.5) / n_atoms
    base = gaussian_quantile(levels)
    atoms = base.view(1, -1).expand(n_records, -1).contiguous()
    labels = torch.randn(n_records, dtype=torch.float64)
    metrics = distribution_metrics(atoms, labels, std=1.0)
    print(
        f"well-specified Gaussian, K {n_atoms}, {n_records} labels: coverage "
        f"{metrics['coverage']:.4f} against nominal {NOMINAL_COVERAGE:.2f}, "
        f"spread {metrics['spread']:.4f}, CRPS {metrics['crps']:.4f}"
    )
    if abs(metrics["coverage"] - NOMINAL_COVERAGE) > 0.01:
        raise ValueError(
            f"coverage {metrics['coverage']:.4f} is further from nominal than the "
            "sampling error of this check allows, so the interval bounds are wrong"
        )
    # Shrinking the atoms toward the median must shrink the coverage, which is the
    # failure the 030 campaign saw and the reason coverage is reported at all.
    narrow = distribution_metrics(atoms * 0.4, labels, std=1.0)
    print(
        f"the same atoms at 0.4x spread: coverage {narrow['coverage']:.4f}, "
        f"spread {narrow['spread']:.4f}, CRPS {narrow['crps']:.4f}"
    )
    if narrow["coverage"] >= metrics["coverage"]:
        raise ValueError("narrowing the distribution did not lower the coverage")


def main() -> None:
    """Run every check and print the worst disagreement found."""
    print("=== pinball form against the energy form ===")
    worst = check_agreement()
    print("\n=== median read off the head ===")
    check_median()
    print("\n=== permutation invariance ===")
    check_permutation_invariance()
    print("\n=== gradient ===")
    check_gradient()
    print("\n=== propriety ===")
    check_propriety()
    print("\n=== interval coverage ===")
    check_coverage()
    print(f"\nworst absolute gap, pinball versus energy form: {worst:.3e}")
    if worst > 1e-12:
        raise ValueError(
            f"the pinball form disagrees with the energy form by {worst:.3e}, which "
            "is above floating-point agreement in float64"
        )
    print("every check passed")


if __name__ == "__main__":
    main()
